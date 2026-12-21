import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from compressed_tensors.utils import match_named_modules
from datasets import Dataset

from llmcompressor.streaming.execution import freeze_calibration_inputs

SCRIPT = Path(__file__).parents[2] / "examples/streaming_oneshot/qwen3_omni_w8a8.py"
spec = importlib.util.spec_from_file_location("qwen3_omni_w8a8", SCRIPT)
omni = importlib.util.module_from_spec(spec)
spec.loader.exec_module(omni)


class Processor:
    tokenizer = SimpleNamespace(pad_token_id=None, eos_token_id=9)

    def __init__(self):
        self.chats = []
        self.calls = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and not add_generation_prompt
        self.chats.append(messages)
        return "rendered prompt"

    def __call__(self, *, text, images, return_tensors, **kwargs):
        assert return_tensors == "pt"
        self.calls.append((text, images, kwargs))
        ids = torch.arange(len(text)).unsqueeze(0)
        inputs = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "mm_token_type_ids": torch.zeros_like(ids),
        }
        if images:
            inputs["pixel_values"] = torch.ones(len(images) * 4, 8)
            inputs["image_grid_thw"] = torch.tensor([[1, 2, 2]] * len(images))
        return inputs


def test_mixed_cli_freezes_paired_images_and_text(tmp_path, monkeypatch):
    vision = Dataset.from_dict(
        {"image": ["a", "b"], "caption": [["first", "caption"], ["second"]]}
    )
    text = Dataset.from_dict(
        {
            "messages": [
                [
                    {"role": "system", "content": "instructions"},
                    {"role": "user", "content": "extra text"},
                ]
            ]
        }
    )
    load = Mock(side_effect=[vision, text])
    processor = Processor()
    processor.save_pretrained = Mock()
    quantize = Mock(return_value=tmp_path)
    monkeypatch.setattr(omni, "load_calibration_source", load)
    monkeypatch.setattr(omni.AutoProcessor, "from_pretrained", lambda _: processor)
    monkeypatch.setattr(omni, "streaming_oneshot", quantize)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--model-id",
            "model",
            "--output-dir",
            str(tmp_path),
            "--dataset-id",
            "flickr",
            "text.jsonl",
            "--dataset-split",
            "test",
            "train",
            "--num-calibration-samples",
            "2",
        ],
    )
    omni.main()
    assert [call.args for call in load.call_args_list] == [
        ("flickr", "test", 2),
        ("text.jsonl", "train", 2),
    ]
    kwargs = quantize.call_args.kwargs
    modifier = kwargs["recipe"][0]
    model = torch.nn.Module()
    model.mlp = torch.nn.Module()
    model.mlp.gate = torch.nn.Linear(2, 2)
    model.mlp.gate_proj = torch.nn.Linear(2, 2)
    targets = match_named_modules(model, modifier.resolved_targets, modifier.ignore)
    assert [name for name, _ in targets] == ["mlp.gate_proj"]
    assert kwargs["num_calibration_samples"] == 2
    assert len(kwargs["dataset_fingerprint"]) == 64
    frozen = freeze_calibration_inputs(kwargs["dataset"], tmp_path / "inputs")
    assert len(frozen) == 2
    for batch in frozen:
        assert set(batch) == {
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_grid_thw",
        }
        assert batch["pixel_values"].shape == (4, 8)
        assert batch["image_grid_thw"].shape == (1, 3)
        assert batch["input_ids"].ndim == 2
    assert {call[1][0] for call in processor.calls} == {"a", "b"}
    assert {chat[2]["content"] for chat in processor.chats} == {
        "first caption",
        "second",
    }
    for chat in processor.chats:
        assert [turn["role"] for turn in chat] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
        assert chat[1]["content"][0] == {"type": "image"}
        assert chat[-1]["content"][0]["text"] == "extra text"


def test_mixed_rows_cycle_images_and_preserve_multiple_images(tmp_path):
    processor = Processor()
    part = Dataset.from_dict(
        {
            "images": [["a"], None, ["b", "c"], [], None],
            "text": ["one", "extra 1", "two", "extra 2", "extra 3"],
        }
    )
    loader, _ = omni.calibration_loader(
        [part], processor, samples=5, batch_size=1, max_length=64
    )
    frozen = freeze_calibration_inputs(loader, tmp_path / "inputs")
    assert [batch["image_grid_thw"].shape[0] for batch in frozen] == [1, 2, 1]
    assert [call[1] for call in processor.calls] == [["a"], ["b", "c"], ["a"]]
    assert [chat[-1]["content"][0]["text"] for chat in processor.chats] == [
        "extra 1",
        "extra 2",
        "extra 3",
    ]
    assert processor.chats[1][0]["content"].count({"type": "image"}) == 2


def test_text_only_padding_and_sample_limit(tmp_path):
    processor = Processor()
    parts = [
        Dataset.from_dict({"text": ["abc", "def", "ghi"]}),
        Dataset.from_dict({"text": ["x"]}),
    ]
    loader, _ = omni.calibration_loader(
        parts, processor, samples=3, batch_size=2, max_length=64
    )
    first, last = freeze_calibration_inputs(loader, tmp_path / "inputs")
    assert set(first) == {"input_ids", "attention_mask"}
    assert first["input_ids"].tolist() == [[0, 1, 2], [0, 9, 9]]
    assert first["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert last["input_ids"].shape == (1, 3)
    assert [call[0] for call in processor.calls] == ["abc", "x", "def"]


def test_image_only_preserves_messages_and_rejects_larger_batches():
    processor = Processor()
    messages = [{"role": "user", "content": [{"type": "image"}]}]
    part = Dataset.from_dict({"image": ["a"], "messages": [messages]})
    loader, _ = omni.calibration_loader(
        [part], processor, samples=2, batch_size=1, max_length=64
    )
    assert len(list(loader)) == 1
    assert processor.chats == [messages]
    with pytest.raises(ValueError, match="--batch-size 1"):
        omni.calibration_loader(
            [part], processor, samples=2, batch_size=2, max_length=64
        )
