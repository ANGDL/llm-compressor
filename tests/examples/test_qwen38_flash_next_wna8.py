import ast
import sys
import types
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from llmcompressor.datasets import build_calibration_messages

SCRIPT = (
    Path(__file__).parents[2]
    / "examples/streaming_oneshot/qwen38_flash_next_wna8.py"
)


def load_preprocess():
    tree = ast.parse(SCRIPT.read_text())
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_preprocess_calibration", "_data_collator"}
    ]
    namespace: dict[str, Any] = {
        "Any": Any,
        "torch": torch,
        "build_calibration_messages": build_calibration_messages,
    }
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(SCRIPT), "exec"),
        namespace,
    )
    return namespace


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
