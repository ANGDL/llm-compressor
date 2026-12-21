import importlib.util
import runpy
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from llmcompressor.datasets import build_calibration_messages
from llmcompressor.modeling.qwen4 import (
    Qwen4FusedExpertMaterializer,
    create_qwen4_model,
)
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier

SCRIPT = (
    Path(__file__).parents[2] / "examples/streaming_oneshot/qwen38_flash_next_wna8.py"
)


def load_preprocess():
    spec = importlib.util.spec_from_file_location("qwen38_example", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return vars(module)


class RecordingProcessor:
    def __init__(self):
        self.messages = None
        self.inputs = None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return "formatted prompt"

    def __call__(self, **kwargs):
        self.inputs = kwargs
        return {
            "input_ids": [[1, 2]],
            "attention_mask": [[1, 1]],
            "pixel_values": [[[1.0, 2.0]]],
        }


def test_legacy_w8a8_cli_uses_current_entry_point(monkeypatch):
    legacy = SCRIPT.with_name("qwen38_flash_next_w8a8.py")
    monkeypatch.syspath_prepend(str(legacy.parent))
    import qwen38_flash_next_wna8

    main = Mock()
    monkeypatch.setattr(qwen38_flash_next_wna8, "main", main)
    runpy.run_path(str(legacy), run_name="__main__")
    main.assert_called_once_with()


def test_qwen38_preprocess_uses_unified_multimodal_messages(monkeypatch):
    namespace = load_preprocess()
    processor = RecordingProcessor()
    image = Image.new("RGB", (3, 2), "red")
    vision_utils = types.ModuleType("qwen_vl_utils")
    vision_utils.process_vision_info = lambda messages: ([image], None)
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", vision_utils)

    output = namespace["_preprocess_calibration"](
        {"image": image, "caption": ["caption"]},
        0,
        processor=processor,
        text_examples=[{"text": "extra context"}],
        max_sequence_length=512,
    )

    assert output["input_ids"] == [[1, 2]]
    assert processor.messages == build_calibration_messages(
        {"image": image, "caption": ["caption"]},
        {"text": "extra context"},
        image_format="image",
    )
    assert processor.inputs == {
        "text": ["formatted prompt"],
        "images": [image],
        "videos": None,
        "padding": False,
        "max_length": 512,
        "truncation": True,
    }


def test_qwen38_collator_keeps_single_sample_shapes():
    namespace = load_preprocess()
    collated = namespace["_data_collator"](
        [
            {
                "input_ids": [1, 2],
                "attention_mask": [1, 1],
                "pixel_values": [[[1.0, 2.0]]],
            }
        ]
    )

    assert tuple(collated["input_ids"].shape) == (1, 2)
    assert tuple(collated["attention_mask"].shape) == (1, 2)
    assert collated["pixel_values"].dtype == torch.bfloat16
    assert tuple(collated["pixel_values"].shape) == (1, 2)


@pytest.mark.parametrize(
    "flags,cpu_ple,quantize_ple,w4a8,modifier_type",
    [
        ([], False, False, False, QuantizationModifier),
        (
            ["--quantize-ple", "--ple-embedding-device", "cpu"],
            True,
            True,
            False,
            QuantizationModifier,
        ),
        (
            ["--same-as-klx", "--w4a8", "--ple-embedding-device", "cpu"],
            True,
            True,
            True,
            QuantizationModifier,
        ),
        (
            [
                "--same-as-klx",
                "--no-quantize-ple",
                "--w4a8",
                "--use-gptq-quantization",
                "--ple-embedding-device",
                "cpu",
            ],
            False,
            False,
            True,
            GPTQModifier,
        ),
    ],
)
def test_qwen38_main_wires_modeling_adapters(
    tmp_path, monkeypatch, flags, cpu_ple, quantize_ple, w4a8, modifier_type
):
    namespace = load_preprocess()
    source = tmp_path / "source"
    output = tmp_path / "output"
    config = types.SimpleNamespace(model_type="qwen4_moe")
    processor = Mock()
    dataset = Mock(column_names=["text"])
    dataset.map.return_value = [{"input_ids": [1, 2], "attention_mask": [1, 1]}]
    monkeypatch.setattr(
        namespace["AutoConfig"], "from_pretrained", Mock(return_value=config)
    )
    monkeypatch.setattr(
        namespace["AutoTokenizer"], "from_pretrained", Mock(return_value=processor)
    )
    monkeypatch.setitem(
        namespace,
        "load_calibration_datasets",
        Mock(return_value=(dataset, [])),
    )
    streaming = Mock(return_value=output)
    monkeypatch.setitem(namespace, "streaming_oneshot", streaming)
    finish = {}
    for name in (
        "restore_tokenizer_files",
        "quantize_ple_embeddings",
        "verify_ple_quantized",
        "update_ple_embedding_dtype",
        "update_w4a8_runtime_config",
        "verify_mtp_preserved",
    ):
        finish[name] = Mock()
        monkeypatch.setitem(namespace, name, finish[name])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--model-id",
            str(source),
            "--output-dir",
            str(output),
            "--text-dataset-id",
            "local.jsonl",
            "--expert-parallel-devices",
            "cuda:0",
            "cuda:1",
            "--expert-parallel-token-budget",
            "64",
            *flags,
        ],
    )

    namespace["main"]()

    kwargs = streaming.call_args.kwargs
    assert kwargs["model_config"] is config
    factory = kwargs["model_factory"]
    assert factory.func is create_qwen4_model
    assert factory.keywords == {"checkpoint": source, "cpu_ple_embeddings": cpu_ple}
    assert isinstance(kwargs["materializer"], Qwen4FusedExpertMaterializer)
    assert kwargs["materializer"]._skip_ple_embeddings == cpu_ple
    assert isinstance(kwargs["recipe"][0], modifier_type)
    assert kwargs["expert_parallel_devices"] == ["cuda:0", "cuda:1"]
    assert kwargs["expert_parallel_token_budget"] == 64
    assert kwargs["async_save"] is True
    assert kwargs["pack_to_int8"] == w4a8
    assert next(iter(kwargs["dataset"]))["input_ids"].tolist() == [[1, 2]]
    finish["update_ple_embedding_dtype"].assert_called_once_with(output, quantize_ple)
    finish["update_w4a8_runtime_config"].assert_called_once_with(output, w4a8)
    finish["restore_tokenizer_files"].assert_called_once_with(source, output)
    finish["verify_mtp_preserved"].assert_called_once_with(source, output)
    assert finish["quantize_ple_embeddings"].call_count == int(quantize_ple)
    assert finish["verify_ple_quantized"].call_count == int(quantize_ple)
