"""Qwen4 model construction and streaming weight adaptation."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoModelForImageTextToText, PretrainedConfig

from llmcompressor.streaming.checkpoint import (
    CheckpointWeightSource,
    SafetensorsWeightSource,
    TensorMetadata,
)
from llmcompressor.streaming.materialization import CastWeightMaterializer

from .attention import install_grouped_gated_delta_rule

QWEN4_MODEL_TYPES = {"qwen4_exp", "qwen4_moe"}
QWEN4_PLE_EMBEDDING_TYPES = {
    "Qwen4ExpTextNGramEmbedding",
    "Qwen4MoeTextNGramEmbedding",
}


def validate_qwen4_config(config: PretrainedConfig) -> None:
    if config.model_type not in QWEN4_MODEL_TYPES:
        raise ValueError(
            f"expected one of {sorted(QWEN4_MODEL_TYPES)}, got {config.model_type}"
        )


class Qwen4FusedExpertSource:
    """Expose fused checkpoint experts as individual linear weights."""

    def __init__(self, checkpoint: str | Path, skip_ple_embeddings: bool = False):
        self._source = SafetensorsWeightSource(checkpoint)
        self._skip_ple_embeddings = skip_ple_embeddings
        self._logical_to_fused: dict[str, tuple[str, int, int, int]] = {}
        names = []
        for name in self._source.tensor_names():
            if name.startswith("mtp."):
                names.append(name)
                continue
            if (
                self._skip_ple_embeddings
                and ".ple.ple_embedding.ngram_embedding.shard_" in name
            ):
                continue
            if name.endswith("mlp.experts.gate_up_proj"):
                metadata = self._source.metadata(name)
                experts, rows, hidden = metadata.shape
                if rows % 2:
                    raise ValueError(f"fused gate_up_proj has an odd row count: {name}")
                intermediate = rows // 2
                for expert in range(experts):
                    prefix = name.removesuffix(".gate_up_proj")
                    for projection, offset in (("gate_proj", 0), ("up_proj", 1)):
                        logical = f"{prefix}.{expert}.{projection}.weight"
                        self._logical_to_fused[logical] = (
                            name,
                            expert,
                            offset,
                            intermediate,
                        )
                        names.append(logical)
                continue
            if name.endswith("mlp.experts.down_proj"):
                metadata = self._source.metadata(name)
                experts, hidden, intermediate = metadata.shape
                for expert in range(experts):
                    logical = (
                        f"{name.removesuffix('.down_proj')}.{expert}.down_proj.weight"
                    )
                    self._logical_to_fused[logical] = (
                        name,
                        expert,
                        0,
                        intermediate,
                    )
                    names.append(logical)
                continue
            names.append(name)
        self._tensor_names = tuple(names)
        self._fused_cache_name: str | None = None
        self._fused_cache: torch.Tensor | None = None

    def tensor_names(self) -> Collection[str]:
        return self._tensor_names

    def metadata(self, name: str) -> TensorMetadata:
        mapping = self._logical_to_fused.get(name)
        if mapping is None:
            return self._source.metadata(name)
        fused_name, _expert, _offset, intermediate = mapping
        metadata = self._source.metadata(fused_name)
        if fused_name.endswith("gate_up_proj"):
            shape = (intermediate, metadata.shape[-1])
        else:
            shape = metadata.shape[1:]
        return TensorMetadata(
            name=name,
            shape=shape,
            dtype=metadata.dtype,
            shard=metadata.shard,
            storage_index=metadata.storage_index,
        )

    def _load_fused(self, name: str) -> torch.Tensor:
        if self._fused_cache_name != name:
            self._fused_cache = self._source.load_tensors_cpu([name])[name]
            self._fused_cache_name = name
        assert self._fused_cache is not None
        return self._fused_cache

    def load_tensors_cpu(self, names: Iterable[str]) -> dict[str, torch.Tensor]:
        result = {}
        for name in dict.fromkeys(names):
            mapping = self._logical_to_fused.get(name)
            if mapping is None:
                result[name] = self._source.load_tensors_cpu([name])[name]
                continue
            fused_name, expert, offset, intermediate = mapping
            fused = self._load_fused(fused_name)
            if fused_name.endswith("gate_up_proj"):
                start = offset * intermediate
                result[name] = fused[expert, start : start + intermediate]
            else:
                result[name] = fused[expert]
        return result

    def iter_tensor_groups_cpu(
        self, groups: Iterable[Iterable[str]]
    ) -> Iterator[dict[str, torch.Tensor]]:
        for group in groups:
            yield self.load_tensors_cpu(group)


class Qwen4FusedExpertMaterializer(CastWeightMaterializer):
    def __init__(self, skip_ple_embeddings: bool = False):
        self._skip_ple_embeddings = skip_ple_embeddings

    def create_source(self, checkpoint: str) -> CheckpointWeightSource:
        return Qwen4FusedExpertSource(
            checkpoint, skip_ple_embeddings=self._skip_ple_embeddings
        )


def _allocate_cpu_tensor(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    if not torch.cuda.is_available():
        return torch.empty(shape, dtype=dtype, device="cpu")
    try:
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
    except RuntimeError:
        return torch.empty(shape, dtype=dtype, device="cpu")


class Qwen4HostOffloadEmbedding(nn.Module):
    """Keep PLE shards on the host and transfer only the selected rows."""

    def __init__(self, checkpoint: str | Path, prefix: str):
        super().__init__()
        source = SafetensorsWeightSource(checkpoint)
        shards = []
        for name in source.tensor_names():
            if not (
                name.startswith(f"{prefix}.ngram_embedding.shard_")
                and name.endswith(".weight")
            ):
                continue
            shard_index = int(name.removesuffix(".weight").rsplit("shard_", 1)[1])
            metadata = source.metadata(name)
            shards.append((shard_index, name, metadata))
        if not shards:
            raise RuntimeError(f"no PLE embedding shards found for {prefix}")
        shards.sort()
        offset = 0
        first_dtype = shards[0][2].dtype
        embedding_dim = shards[0][2].shape[1]
        total_rows = sum(metadata.shape[0] for _, _, metadata in shards)
        host_weight = _allocate_cpu_tensor((total_rows, embedding_dim), first_dtype)
        for _shard_index, name, metadata in shards:
            rows = metadata.shape[0]
            with safe_open(
                str(metadata.shard), framework="pt", device="cpu"
            ) as source_file:
                host_weight[offset : offset + rows].copy_(source_file.get_tensor(name))
            offset += rows
        self._host_weight = host_weight
        self.embedding_dim = embedding_dim
        self.register_buffer(
            "weight",
            torch.empty(0, dtype=first_dtype),
            persistent=False,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat_ids = input_ids.reshape(-1).to(device="cpu")
        rows = self._host_weight.index_select(0, flat_ids)
        if not rows.is_pinned():
            rows = _allocate_cpu_tensor(tuple(rows.shape), rows.dtype)
            rows.copy_(self._host_weight.index_select(0, flat_ids))
        return rows.to(
            device=input_ids.device,
            non_blocking=True,
        ).reshape(
            *input_ids.shape,
            self.embedding_dim,
        )


def install_cpu_ple_embeddings(model: nn.Module, checkpoint: str | Path) -> None:
    for module_name, module in model.named_modules():
        if type(module).__name__ not in QWEN4_PLE_EMBEDDING_TYPES:
            continue
        module.ngram_embedding = Qwen4HostOffloadEmbedding(checkpoint, module_name)


def create_qwen4_model(
    config: PretrainedConfig,
    *,
    checkpoint: str | Path | None = None,
    cpu_ple_embeddings: bool = False,
) -> nn.Module:
    """Construct the native model inside the caller's initialization context."""

    validate_qwen4_config(config)
    if cpu_ple_embeddings and checkpoint is None:
        raise ValueError("CPU PLE embeddings require a source checkpoint")
    model = AutoModelForImageTextToText.from_config(config)
    model.streaming_mtp_passthrough = True
    install_grouped_gated_delta_rule(model)
    if cpu_ple_embeddings:
        install_cpu_ple_embeddings(model, checkpoint)
    return model
