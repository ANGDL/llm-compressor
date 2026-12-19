from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.utils import is_flash_attn_2_available

from datasets import Dataset
from llmcompressor.modeling.kimi_k3 import KimiK3Config, KimiK3ForConditionalGeneration
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.streaming import KimiK3WeightMaterializer, streaming_oneshot
from tools.create_tiny_kimi_k3 import (
    _pack_mxfp4,
    _tiny_config,
    create_tiny_checkpoint,
    kda_import_stubs,
)

MODULE_PATH = (
    Path(__file__).parents[3] / "examples" / "streaming_oneshot" / "kimi_k3_wNa8.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location("kimi_k3_wna8_e2e", MODULE_PATH)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
KIMI_K3_WNA8 = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(KIMI_K3_WNA8)


def _load_output_tensor(output: Path, weight_map: dict[str, str], name: str):
    with safe_open(output / weight_map[name], framework="pt", device="cpu") as file:
        return file.get_tensor(name)


@pytest.fixture(scope="module")
def tiny_native_kimi_checkpoint(tmp_path_factory):
    checkpoint = tmp_path_factory.mktemp("kimi-k3-native")
    config_path = checkpoint / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "model_type": "kimi_k3",
                "text_config": {
                    "hidden_act": "situ",
                    "activation_situ_beta": 1.0,
                    "activation_situ_linear_beta": 1.0,
                    "latent_moe_use_norm": True,
                    "mla_use_nope": True,
                },
                "vision_config": {},
            }
        )
    )
    config_path.write_text(json.dumps(_tiny_config(checkpoint)))
    config = KIMI_K3_WNA8._register_k3_model(checkpoint)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = KimiK3ForConditionalGeneration(config).eval().bfloat16()

    raw_projection = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}
    tensors = {}
    for name, tensor in model.state_dict().items():
        if ".block_sparse_moe.experts." in name and name.endswith(".weight"):
            parent, _, projection = name.removesuffix(".weight").rpartition(".")
            prefix = f"{parent}.{raw_projection[projection]}"
            packed, scale = _pack_mxfp4(tensor)
            tensors[f"{prefix}.weight_packed"] = packed
            tensors[f"{prefix}.weight_scale"] = scale
        else:
            tensors[name] = tensor.contiguous()
    save_file(tensors, checkpoint / "model.safetensors")
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "model.safetensors")})
    )
    return checkpoint


def _run_kimi_k3_wna8_cli(
    tmp_path, monkeypatch, checkpoint, *, gptq, parallel, device="cpu"
):
    class Processor:
        def __call__(self, **kwargs):
            return {
                "input_ids": [[1, 3, 4, 2]],
                "attention_mask": [[1, 1, 1, 1]],
                "pixel_values": torch.linspace(-1, 1, 4 * 3 * 14 * 14)
                .reshape(4, 3, 14, 14)
                .tolist(),
                "grid_thws": [[1, 2, 2]],
            }

        def save_pretrained(self, output):
            assert (output / "FINALIZED").is_file()

    output = tmp_path / "output"
    argv = [
        str(MODULE_PATH),
        "--model-id",
        str(checkpoint),
        "--dataset-id",
        "fixture",
        "--output-dir",
        str(output),
        "--use-float32-scale-dtype",
    ]
    if gptq:
        argv.append("--use-gptq-quantization")
    if parallel:
        device_type = torch.device(device).type
        argv.extend(
            [
                "--expert-parallel-devices",
                f"{device_type}:0",
                f"{device_type}:1",
                "--expert-parallel-token-budget",
                "64",
            ]
        )
    else:
        argv.extend(["--device", device])

    if parallel and device == "cpu":

        def resolve_devices(devices, primary):
            assert devices == ["cpu:0", "cpu:1"]
            assert primary == torch.device("cpu:0")
            return tuple(map(torch.device, devices))

        monkeypatch.setattr(
            "llmcompressor.streaming.pretrained.resolve_expert_parallel_devices",
            resolve_devices,
        )
        monkeypatch.setattr(
            "llmcompressor.streaming.pipeline.DeviceMemoryBudget.usable_bytes",
            lambda self, device: 2**28,
        )

    monkeypatch.setitem(CONFIG_MAPPING._extra_content, "kimi_k3", KimiK3Config)
    monkeypatch.setattr("sys.argv", argv)

    def run_streaming(**kwargs):
        (modifier,) = kwargs["recipe"]
        assert type(modifier) is (GPTQModifier if gptq else QuantizationModifier)
        expected_attention = "eager" if device == "cpu" else "flash_attention_2"
        text_config = kwargs["model_config"].text_config
        assert text_config._attn_implementation == expected_attention
        return streaming_oneshot(**kwargs)

    monkeypatch.setattr(KIMI_K3_WNA8, "streaming_oneshot", run_streaming)
    monkeypatch.setattr(
        KIMI_K3_WNA8.AutoProcessor,
        "from_pretrained",
        lambda *args, **kwargs: Processor(),
    )
    monkeypatch.setattr(
        KIMI_K3_WNA8,
        "load_calibration_datasets",
        lambda *args: (Dataset.from_dict({"text": ["Calibration prompt"]}), []),
    )
    KIMI_K3_WNA8.main()

    config = json.loads((output / "config.json").read_text())
    groups = config["quantization_config"]["config_groups"]
    assert groups["routed_experts_w4a8"]["targets"] == [
        KIMI_K3_WNA8._EXPERT_TARGET_PATTERN
    ]
    weight_map = json.loads((output / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    _, experts = KIMI_K3_WNA8._expert_targets_from_index(
        checkpoint, KimiK3Config.from_pretrained(checkpoint)
    )
    _, others = KIMI_K3_WNA8._other_targets_from_index(checkpoint, experts)
    for name in experts | others:
        weight_name = f"{name}.weight"
        weight = _load_output_tensor(output, weight_map, weight_name)
        scale = _load_output_tensor(output, weight_map, f"{name}.weight_scale")
        assert weight.dtype == torch.int8
        assert scale.dtype == torch.float32
        if name in experts:
            assert weight.shape == (16, 8)
    if parallel:
        expert_shards = {weight_map[f"{name}.weight"] for name in experts}
        assert any("-r0-" in shard for shard in expert_shards)
        assert any("-r1-" in shard for shard in expert_shards)


@pytest.mark.parametrize("gptq", [False, True], ids=["rtn", "gptq"])
@pytest.mark.parametrize("parallel", [False, True], ids=["single", "ep"])
def test_kimi_k3_wna8_cli_exports_native_expert_names(
    tmp_path, monkeypatch, tiny_native_kimi_checkpoint, gptq, parallel
):
    _run_kimi_k3_wna8_cli(
        tmp_path, monkeypatch, tiny_native_kimi_checkpoint, gptq=gptq, parallel=parallel
    )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_flash_attn_2_available()),
    reason="requires CUDA and FlashAttention 2",
)
@pytest.mark.parametrize("parallel", [False, True], ids=["single", "ep"])
def test_kimi_k3_cuda_streaming_traces_and_runs_text_fa2(
    tmp_path, monkeypatch, tiny_native_kimi_checkpoint, parallel
):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from llmcompressor.modeling.kimi_k3.modeling_kimi_linear import KimiMLAAttention

    if parallel and torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices for expert parallelism")
    flash_attention = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]
    masks = []

    def checked_flash_attention(module, query, key, value, attention_mask, **kwargs):
        assert isinstance(module, KimiMLAAttention)
        assert attention_mask is None or attention_mask.ndim == 2
        masks.append(attention_mask)
        return flash_attention(module, query, key, value, attention_mask, **kwargs)

    monkeypatch.setitem(
        ALL_ATTENTION_FUNCTIONS, "flash_attention_2", checked_flash_attention
    )
    _run_kimi_k3_wna8_cli(
        tmp_path,
        monkeypatch,
        tiny_native_kimi_checkpoint,
        gptq=True,
        parallel=parallel,
        device="cuda:0",
    )
    assert masks


@pytest.mark.integration
def test_tiny_kimi_k3_streaming_wna8_end_to_end(tmp_path):
    source_value = os.environ.get("KIMI_K3_SOURCE")
    if source_value is None:
        pytest.skip("set KIMI_K3_SOURCE to a checkpoint-native Kimi K3 directory")
    source = Path(source_value)
    checkpoint = tmp_path / "tiny"

    with kda_import_stubs():
        create_tiny_checkpoint(source, checkpoint)
        config = KIMI_K3_WNA8._register_k3_model(checkpoint)
        expert_pattern, expert_targets = KIMI_K3_WNA8._expert_targets_from_index(
            checkpoint, config
        )
        other_pattern, other_targets = KIMI_K3_WNA8._other_targets_from_index(
            checkpoint, expert_targets
        )
        ignores = [
            r"re:^vision_tower(?:\.|$)",
            r"re:^mm_projector(?:\.|$)",
            r"re:.*\.embed_tokens$",
            r"re:.*\.lm_head$",
        ]
        recipe = [
            QuantizationModifier(
                config_groups={
                    "routed_experts_w4a8": KIMI_K3_WNA8._int_scheme(
                        4, [expert_pattern]
                    ),
                    "other_linear_w8a8": KIMI_K3_WNA8._int_scheme(8, [other_pattern]),
                },
                ignore=ignores,
            ),
        ]
        image_patches = torch.linspace(
            -1.0,
            1.0,
            steps=4 * 3 * 14 * 14,
            dtype=torch.float32,
        ).reshape(4, 3, 14, 14)
        dataset = DataLoader(
            [
                {
                    "input_ids": torch.tensor([[1, 3, 4, 2]]),
                    "attention_mask": torch.ones((1, 4), dtype=torch.long),
                    "pixel_values": image_patches,
                    "grid_thws": torch.tensor([[1, 2, 2]], dtype=torch.long),
                }
            ],
            batch_size=1,
            collate_fn=lambda batch: batch[0],
        )
        output = streaming_oneshot(
            model=checkpoint,
            model_config=config,
            dataset=dataset,
            dataset_fingerprint="k" * 64,
            recipe=recipe,
            output_dir=tmp_path / "output",
            work_dir=tmp_path / "work",
            num_calibration_samples=1,
            max_seq_length=4,
            batch_size=1,
            shuffle_calibration_samples=False,
            moe_calibrate_all_experts=False,
            materializer=KimiK3WeightMaterializer(
                kda_num_heads=KIMI_K3_WNA8._kda_num_heads(config)
            ),
            target_dtype=torch.float32,
            checkpoint_progress=False,
            pack_to_int8=True,
            overwrite_output=True,
        )

    assert (output / "FINALIZED").is_file()
    assert not (tmp_path / "work").exists()
    output_config = json.loads((output / "config.json").read_text())
    weight_map = json.loads((output / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    groups = output_config["quantization_config"]["config_groups"]
    assert groups["routed_experts_w4a8"]["targets"] == [
        KIMI_K3_WNA8._EXPERT_TARGET_PATTERN
    ]
    for name, bits in (("routed_experts_w4a8", 4), ("other_linear_w8a8", 8)):
        scheme = groups[name]
        assert scheme["weights"]["num_bits"] == bits
        assert scheme["weights"]["strategy"] == "channel"
        assert scheme["weights"]["symmetric"] is True
        assert scheme["input_activations"]["strategy"] == "token"
        assert scheme["input_activations"]["symmetric"] is True
        assert scheme["input_activations"]["dynamic"] is True

    expert_name = sorted(expert_targets)[0] + ".weight"
    expert_weight = _load_output_tensor(output, weight_map, expert_name)
    assert expert_weight.dtype == torch.int8
    assert expert_weight.shape[-1] == 8
    assert expert_name.removesuffix(".weight") + ".weight_scale" in weight_map

    shared_name = (
        "language_model.model.layers.1.block_sparse_moe.shared_experts.gate_proj.weight"
    )
    assert shared_name.removesuffix(".weight") in other_targets
    assert _load_output_tensor(output, weight_map, shared_name).dtype == torch.int8

    tail_name = "language_model.model.output_attn_res_proj.weight"
    assert _load_output_tensor(output, weight_map, tail_name).dtype == torch.float32
    assert tail_name.removesuffix(".weight") + ".weight_scale" not in weight_map

    with kda_import_stubs():
        loaded = AutoModelForCausalLM.from_pretrained(
            output, local_files_only=True, dtype=torch.float32
        ).eval()
    assert loaded.can_generate()
    assert callable(loaded.generate)


def test_kimi_ep_finalize_only_recovers_actual_windows(
    tmp_path, monkeypatch, tiny_native_kimi_checkpoint
):
    import llmcompressor.streaming.pretrained as frontend

    original = KIMI_K3_WNA8.streaming_oneshot

    def run(**kwargs):
        def fail(**_kwargs):
            raise RuntimeError("stop before publication")

        with monkeypatch.context() as patch:
            patch.setattr(frontend, "finalize_streaming_checkpoint", fail)
            with pytest.raises(RuntimeError, match="stop before publication"):
                original(**kwargs)

        def unexpected(**_kwargs):
            pytest.fail("finalize_only must not execute the pipeline")

        monkeypatch.setattr(frontend, "run_subgraph_streaming_pipeline", unexpected)
        return original(**{**kwargs, "finalize_only": True})

    monkeypatch.setattr(
        "tests.llmcompressor.streaming.test_kimi_k3_e2e.streaming_oneshot", run
    )
    _run_kimi_k3_wna8_cli(
        tmp_path, monkeypatch, tiny_native_kimi_checkpoint, gptq=False, parallel=True
    )
