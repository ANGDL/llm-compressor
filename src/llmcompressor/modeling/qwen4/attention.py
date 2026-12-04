"""Adapt Qwen4 grouped-value attention to equal-head kernel interfaces."""

from __future__ import annotations

import inspect
from functools import wraps

from torch import nn

_GATED_DELTA_MODULE_TYPES = {
    "Qwen4ExpTextGatedDeltaNet",
    "Qwen4MoeTextGatedDeltaNet",
}


def grouped_gated_delta_rule(kernel):
    """Expand each query/key head over its consecutive value-head group."""

    @wraps(kernel)
    def adapted(query, key, value, *args, **kwargs):
        key_heads = key.shape[-2]
        value_heads = value.shape[-2]
        if query.shape[-2] != key_heads:
            raise ValueError("Gated delta query and key head counts must match")
        if value_heads != key_heads:
            if key_heads < 1 or value_heads % key_heads:
                raise ValueError(
                    "Gated delta value heads must be a multiple of key heads"
                )
            groups = value_heads // key_heads
            query = query.repeat_interleave(groups, dim=-2)
            key = key.repeat_interleave(groups, dim=-2)
        return kernel(query, key, value, *args, **kwargs)

    adapted._llmcompressor_grouped_heads = True
    return adapted


def install_grouped_gated_delta_rule(model: nn.Module) -> None:
    """Keep the native forward while adapting its chunk and recurrent calls."""

    for module in model.modules():
        if type(module).__name__ not in _GATED_DELTA_MODULE_TYPES:
            continue
        namespace = inspect.unwrap(type(module).forward).__globals__
        for name in (
            "torch_chunk_gated_delta_rule",
            "torch_recurrent_gated_delta_rule",
        ):
            kernel = namespace[name]
            if not getattr(kernel, "_llmcompressor_grouped_heads", False):
                namespace[name] = grouped_gated_delta_rule(kernel)
