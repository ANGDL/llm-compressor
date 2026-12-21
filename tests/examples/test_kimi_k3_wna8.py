from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from datasets import Dataset
from llmcompressor.datasets import calibration

MODULE_PATH = (
    Path(__file__).parents[2] / "examples" / "streaming_oneshot" / "kimi_k3_wNa8.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location("kimi_k3_wna8", MODULE_PATH)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
KIMI_K3_WNA8 = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(KIMI_K3_WNA8)


def _tiny_text_config(num_experts=2):
    return SimpleNamespace(
        text_config=SimpleNamespace(
            first_k_dense_replace=1,
            moe_layer_freq=1,
            num_experts=num_experts,
            num_hidden_layers=2,
        )
    )


def _write_expert_index(model_dir, *, include_all_packed=True):
    weight_map = {}
    for expert in range(2):
        for projection in ("w1", "w2", "w3"):
            prefix = (
                "language_model.model.layers.1.block_sparse_moe.experts."
                f"{expert}.{projection}"
            )
            weight_map[f"{prefix}.weight_scale"] = "model.safetensors"
            if include_all_packed or (expert, projection) != (1, "w3"):
                weight_map[f"{prefix}.weight_packed"] = "model.safetensors"
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )


def test_calibration_datasets_use_independent_splits(monkeypatch):
    calls = []

    def fake_load_dataset(dataset_id, *, split):
        calls.append((dataset_id, split))
        return Dataset.from_dict({"text": [dataset_id]})

    monkeypatch.setattr(calibration, "load_dataset", fake_load_dataset)

    multimodal_dataset, text_examples = KIMI_K3_WNA8.load_calibration_datasets(
        sources="vision-dataset",
        split="test",
        text_sources="text-dataset",
        text_split="train_sft",
        samples=32,
        text_samples=128,
    )

    assert calls == [
        ("vision-dataset", "test[:32]"),
        ("text-dataset", "train_sft[:128]"),
    ]
    assert multimodal_dataset[0]["messages"][0]["content"] == [
        {"type": "text", "text": "vision-dataset"}
    ]
    assert text_examples[0]["messages"][0]["content"] == [
        {"type": "text", "text": "text-dataset"}
    ]


def test_k3_multimodal_message_uses_image_field():
    image = object()

    messages = KIMI_K3_WNA8.build_calibration_messages(
        {"image": image, "caption": ["A caption"]}
    )

    image_part = messages[0]["content"][0]
    assert image_part == {"type": "image", "image": image}
    assert "image_url" not in image_part


@pytest.mark.parametrize(
    "module_name",
    [
        "language_model.model.layers.1.self_attention_res_proj",
        "language_model.model.layers.1.mlp_res_proj",
        (
            "language_model.model.layers.1.block_sparse_moe."
            "routed_expert_down_proj"
        ),
        (
            "language_model.model.layers.1.block_sparse_moe."
            "routed_expert_up_proj"
        ),
        "language_model.model.output_attn_res_proj",
    ],
)
def test_k3_residual_and_latent_expert_projections_stay_unquantized(module_name):
    assert not KIMI_K3_WNA8._OTHER_LINEAR_RE.fullmatch(module_name)


def test_kda_num_heads_comes_from_text_config():
    config = SimpleNamespace(
        text_config=SimpleNamespace(linear_attn_config={"num_heads": 96})
    )

    assert KIMI_K3_WNA8._kda_num_heads(config) == 96


@pytest.mark.parametrize(
    ("requested", "device", "available", "expected"),
    [
        ("auto", "cuda:0", True, "flash_attention_2"),
        ("auto", "cuda:0", False, None),
        ("auto", "cpu", True, "eager"),
        ("eager", "cuda:0", False, "eager"),
        ("flash_attention_2", "cpu", True, None),
    ],
)
def test_text_attention_selection(monkeypatch, requested, device, available, expected):
    monkeypatch.setattr(KIMI_K3_WNA8, "is_flash_attn_2_available", lambda: available)
    if expected is None:
        with pytest.raises(ValueError, match="--text-attention eager"):
            KIMI_K3_WNA8._resolve_text_attention(requested, torch.device(device))
    else:
        assert (
            KIMI_K3_WNA8._resolve_text_attention(requested, torch.device(device))
            == expected
        )


def test_text_attention_is_set_before_model_construction(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {"text_config": {}, "vision_config": {"_attn_implementation": "eager"}}
        ),
        encoding="utf-8",
    )
    config = KIMI_K3_WNA8._register_k3_model(
        tmp_path, text_attention="flash_attention_2"
    )

    def build_model(config):
        assert config.text_config._attn_implementation == "flash_attention_2"
        assert config.vision_config._attn_implementation == "eager"
        config.text_config._attn_implementation = "eager"
        return SimpleNamespace(
            language_model=SimpleNamespace(
                model=SimpleNamespace(config=config.text_config)
            )
        )

    monkeypatch.setattr(KIMI_K3_WNA8, "KimiK3ForConditionalGeneration", build_model)
    with pytest.raises(
        RuntimeError, match="changed from 'flash_attention_2' to 'eager'"
    ):
        KIMI_K3_WNA8._build_k3_streaming_model(config)


@pytest.mark.parametrize("scale_dtype", [None, torch.float32])
def test_int_scheme_sets_only_weight_scale_dtype(scale_dtype):
    scheme = KIMI_K3_WNA8._int_scheme(4, ["Linear"], scale_dtype)

    assert scheme.weights.scale_dtype is scale_dtype
    assert scheme.input_activations.scale_dtype is None


def test_expert_targets_validate_exact_index_but_emit_structural_regex(tmp_path):
    _write_expert_index(tmp_path)

    pattern, targets = KIMI_K3_WNA8._expert_targets_from_index(
        tmp_path, _tiny_text_config()
    )

    assert pattern == KIMI_K3_WNA8._EXPERT_TARGET_PATTERN
    assert len(pattern) < 150
    compiled = re.compile(pattern.removeprefix("re:"))
    assert len(targets) == 6
    assert all(compiled.fullmatch(target) for target in targets)


def test_expert_targets_reject_scale_without_packed_weight(tmp_path):
    _write_expert_index(tmp_path, include_all_packed=False)

    with pytest.raises(ValueError, match="weight_scale/weight_packed targets differ"):
        KIMI_K3_WNA8._expert_targets_from_index(
            tmp_path, _tiny_text_config()
        )


def test_expert_targets_reject_config_index_mismatch(tmp_path):
    _write_expert_index(tmp_path)

    with pytest.raises(ValueError, match="expert indices disagree"):
        KIMI_K3_WNA8._expert_targets_from_index(
            tmp_path, _tiny_text_config(num_experts=3)
        )


@pytest.mark.parametrize("samples", [0, 3])
def test_text_dataset_can_be_disabled(monkeypatch, samples):
    calls = []

    def fake_load_dataset(dataset_id, *, split):
        calls.append((dataset_id, split))
        return Dataset.from_dict({"text": [dataset_id]})

    monkeypatch.setattr(calibration, "load_dataset", fake_load_dataset)
    text_dataset_id = None if samples else "text-dataset"

    _, text_examples = KIMI_K3_WNA8.load_calibration_datasets(
        sources="vision-dataset",
        split="test",
        text_sources=text_dataset_id,
        text_split="train_sft",
        samples=2,
        text_samples=samples if text_dataset_id else 0,
    )

    assert calls == [("vision-dataset", "test[:2]")]
    assert text_examples == []
