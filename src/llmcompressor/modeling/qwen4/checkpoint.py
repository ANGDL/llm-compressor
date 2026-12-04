"""Preserve and describe Qwen4 tensors in quantized checkpoints."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .quantization import QWEN4_W4A8_W8_PATTERNS

QWEN4_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "chat_template.jinja",
    "chat_template.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
)

_PLE_EMBEDDING_WEIGHT = re.compile(
    r"^(?P<prefix>model\.language_model\.layers\.\d+\.ple\."
    r"ple_embedding\.ngram_embedding\.shard_\d+)\.weight$"
)
_PLE_LINEAR_WEIGHT = re.compile(
    r"^model\.language_model\.layers\.\d+\.ple\.(?:key_proj|value_proj)\.weight$"
)


def _quantize_data_free_int8_embedding(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if weight.ndim != 2:
        raise ValueError(
            f"PLE embedding weights must be 2D, got shape {tuple(weight.shape)}"
        )
    weight_float = weight.float()
    scale = weight_float.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    quantized = torch.round(weight_float / scale).clamp(-128, 127).to(torch.int8)
    return quantized, scale.to(torch.float32)


def quantize_ple_embeddings(source: Path, output: Path) -> int:
    source_index = json.loads((source / "model.safetensors.index.json").read_text())
    output_index_path = output / "model.safetensors.index.json"
    output_index = json.loads(output_index_path.read_text())
    weight_map = output_index["weight_map"]
    source_weight_map = source_index["weight_map"]
    embedding_names = sorted(
        name for name in source_weight_map if _PLE_EMBEDDING_WEIGHT.fullmatch(name)
    )
    if not embedding_names:
        raise RuntimeError("PLE quantization requested but no PLE embeddings found")

    names_by_source_shard: dict[str, list[str]] = {}
    for name in embedding_names:
        names_by_source_shard.setdefault(source_weight_map[name], []).append(name)

    new_weight_map = dict(weight_map)
    added_bytes = 0
    removed_bytes = 0
    old_shards = set()
    for shard_index, (source_shard, names) in enumerate(
        sorted(names_by_source_shard.items())
    ):
        quantized_tensors = {}
        with safe_open(
            str(source / source_shard), framework="pt", device="cpu"
        ) as source_file:
            for name in names:
                scale_name = f"{name.removesuffix('.weight')}.weight_scale"
                if scale_name in weight_map:
                    raise RuntimeError(
                        f"PLE embedding is already quantized in output: {name}"
                    )
                old_shard = weight_map.get(name)
                if old_shard is not None:
                    old_shards.add(old_shard)
                    with safe_open(
                        str(output / old_shard), framework="pt", device="cpu"
                    ) as output_file:
                        old_weight = output_file.get_tensor(name)
                    removed_bytes += old_weight.numel() * old_weight.element_size()
                weight = source_file.get_tensor(name)
                quantized, scale = _quantize_data_free_int8_embedding(weight)
                quantized_tensors[name] = quantized
                quantized_tensors[scale_name] = scale
                added_bytes += (
                    quantized.numel() * quantized.element_size()
                    + scale.numel() * scale.element_size()
                )

        new_shard = f"model-ple-embedding-{shard_index:05d}.safetensors"
        save_file(quantized_tensors, output / new_shard)
        for name in names:
            new_weight_map[name] = new_shard
            scale_name = f"{name.removesuffix('.weight')}.weight_scale"
            new_weight_map[scale_name] = new_shard

    output_index["weight_map"] = new_weight_map
    output_index["metadata"]["total_size"] += added_bytes - removed_bytes
    referenced_shards = set(new_weight_map.values())
    for old_shard in old_shards - referenced_shards:
        (output / old_shard).unlink()
    output_index_path.write_text(json.dumps(output_index, indent=2) + "\n")
    print(
        f"quantized {len(embedding_names)} PLE embedding shards with "
        "data-free INT8 channel scales"
    )
    return len(embedding_names)


def verify_ple_quantized(output: Path) -> None:
    index = json.loads((output / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    linear_names = sorted(
        name for name in weight_map if _PLE_LINEAR_WEIGHT.fullmatch(name)
    )
    if not linear_names:
        raise RuntimeError("quantized output has no PLE key/value projections")
    for name in linear_names:
        scale_name = f"{name.removesuffix('.weight')}.weight_scale"
        if scale_name not in weight_map:
            raise RuntimeError(f"missing PLE linear scale: {scale_name}")
        with (
            safe_open(
                str(output / weight_map[name]), framework="pt", device="cpu"
            ) as weight_file,
            safe_open(
                str(output / weight_map[scale_name]),
                framework="pt",
                device="cpu",
            ) as scale_file,
        ):
            weight = weight_file.get_tensor(name)
            scale = scale_file.get_tensor(scale_name)
        if weight.dtype != torch.int8:
            raise RuntimeError(f"PLE linear weight is not INT8: {name}")
        if scale.dtype != torch.float32:
            raise RuntimeError(f"PLE linear scale is not FP32: {scale_name}")

    embedding_names = sorted(
        name for name in weight_map if _PLE_EMBEDDING_WEIGHT.fullmatch(name)
    )
    if not embedding_names:
        raise RuntimeError("quantized output has no PLE embedding weights")
    for name in embedding_names:
        scale_name = f"{name.removesuffix('.weight')}.weight_scale"
        if scale_name not in weight_map:
            raise RuntimeError(f"missing PLE embedding scale: {scale_name}")
        with (
            safe_open(
                str(output / weight_map[name]), framework="pt", device="cpu"
            ) as weight_file,
            safe_open(
                str(output / weight_map[scale_name]),
                framework="pt",
                device="cpu",
            ) as scale_file,
        ):
            weight = weight_file.get_tensor(name)
            scale = scale_file.get_tensor(scale_name)
        if weight.dtype != torch.int8:
            raise RuntimeError(f"PLE embedding is not INT8: {name}")
        if scale.dtype != torch.float32:
            raise RuntimeError(f"PLE embedding scale is not FP32: {scale_name}")
        if tuple(scale.shape) != (weight.shape[0], 1):
            raise RuntimeError(
                f"unexpected PLE embedding scale shape for {name}: {tuple(scale.shape)}"
            )
    print(
        f"verified {len(linear_names)} PLE key/value projections and "
        f"{len(embedding_names)} quantized PLE embedding shards"
    )


def update_ple_embedding_dtype(output: Path, quantized: bool) -> None:
    config_path = output / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        raise RuntimeError("output config.json has no object-valued text_config")
    if quantized:
        config["ple_embedding_dtype"] = "int8"
        text_config["ple_embedding_dtype"] = "int8"
    else:
        config.pop("ple_embedding_dtype", None)
        text_config.pop("ple_embedding_dtype", None)
    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def update_w4a8_runtime_config(output: Path, enabled: bool) -> None:
    config_path = output / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    quantization_config = config["quantization_config"]
    if enabled:
        quantization_config["modules_to_not_convert"] = list(QWEN4_W4A8_W8_PATTERNS)
        quantization_config["self_describing"] = True
    else:
        quantization_config.pop("modules_to_not_convert", None)
        quantization_config.pop("self_describing", None)
    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def restore_tokenizer_files(source: Path, output: Path) -> None:
    copied = []
    for name in QWEN4_TOKENIZER_FILES:
        source_path = source / name
        output_path = output / name
        if source_path.is_file():
            shutil.copy2(source_path, output_path)
            copied.append(name)
        elif output_path.exists():
            output_path.unlink()

    source_tiktoken = {
        path.name: path for path in source.glob("*.tiktoken") if path.is_file()
    }
    output_tiktoken = {
        path.name: path for path in output.glob("*.tiktoken") if path.is_file()
    }
    for name, source_path in source_tiktoken.items():
        shutil.copy2(source_path, output / name)
        copied.append(name)
    for name, output_path in output_tiktoken.items():
        if name not in source_tiktoken:
            output_path.unlink()

    if not copied:
        raise RuntimeError(
            f"no tokenizer or processor files found under source model: {source}"
        )
    print(f"restored {len(copied)} tokenizer/processor files from {source}")


def verify_mtp_preserved(source: Path, output: Path) -> None:
    def index(path: Path) -> dict[str, str]:
        return json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]

    source_index = index(source)
    output_index = index(output)
    source_names = {name for name in source_index if name.startswith("mtp.")}
    output_names = {name for name in output_index if name.startswith("mtp.")}
    if source_names != output_names:
        missing = sorted(source_names - output_names)
        extra = sorted(output_names - source_names)
        raise RuntimeError(
            f"MTP checkpoint mismatch, missing={missing[:5]}, extra={extra[:5]}"
        )
    if not source_names:
        raise RuntimeError("source checkpoint has no MTP tensors")
    quantized_mtp = [
        name
        for name in output_names
        if "weight_scale" in name or "weight_scale_inv" in name
    ]
    if quantized_mtp:
        raise RuntimeError(
            f"MTP tensors unexpectedly have quantization scales: {quantized_mtp[:5]}"
        )

    for name in sorted(source_names):
        with (
            safe_open(
                str(source / source_index[name]), framework="pt", device="cpu"
            ) as source_file,
            safe_open(
                str(output / output_index[name]), framework="pt", device="cpu"
            ) as output_file,
        ):
            source_tensor = source_file.get_tensor(name)
            output_tensor = output_file.get_tensor(name)
        if not torch.equal(source_tensor, output_tensor):
            raise RuntimeError(f"MTP tensor changed during quantization: {name}")
    print(f"verified {len(source_names)} preserved, unquantized MTP tensors in output")
