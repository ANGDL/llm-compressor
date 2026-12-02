"""GLM-5.3-Flash MTP support.

GLM-5.3 uses the ``glm5_next`` Transformers model.  It is not compatible with
the older ``glm_moe_dsa`` model implementation: the text stack is nested below
``model.language_model``, the main stack mixes KDA and DSA blocks, and the MTP
block is a regular DSA+MoE decoder without the main-stack mHC connections.
"""

from __future__ import annotations

import copy
import json
import os
import re
import types
from collections.abc import Mapping
from math import ceil
from threading import get_ident

import torch
from loguru import logger
from safetensors import safe_open
from torch import nn
from torch.fx._symbolic_trace import is_fx_tracing

from llmcompressor.utils.fusion_backend import (
    available_runtime_workspace_bytes,
    fusion_kda_adapter,
    native_kda_workspace_bytes,
    require_fusion_provider,
    select_kda_backend,
    windowed_native_kda_adapter,
)
from llmcompressor.utils.triton_backend import enable_fla_reference_kda


def _force_fla_reference_kda_backend() -> None:
    """Make GLM-5-next use FLA's reference KDA instead of Triton kernels.

    On backends where fla's Triton KDA kernels cannot be loaded (e.g. Kunlunxin
    P800, where launching them raises ``Triton Error [CUDA]:
    CUDA_ERROR_NOT_SUPPORTED``), replace FLA's KDA entrypoints with FLA's
    ``naive_*`` reference implementations before Transformers binds them.

    This MUST run before ``modeling_glm5_next`` is imported: the decorator binds
    its implementation at decoration (import) time, so a later patch has no
    effect. It is therefore called at module import, ahead of the Transformers
    import below.
    """
    enable_fla_reference_kda()


def _force_torch_kda_backend() -> None:
    """Backward-compatible alias for the FLA reference backend."""

    _force_fla_reference_kda_backend()


def _kda_backend_choice() -> str:
    """Resolve the public selector without exposing a deployment backend."""
    return select_kda_backend(default_uses_triton=True)


_BOUND_KDA_BACKEND = _kda_backend_choice()

if _BOUND_KDA_BACKEND == "fla_reference":
    _force_fla_reference_kda_backend()

try:
    import transformers.models.glm5_next.modeling_glm5_next as _glm5_modeling

    if _BOUND_KDA_BACKEND == "fusion":
        _fusion_provider = require_fusion_provider()
        _glm5_modeling.chunk_kimi_delta_attention = fusion_kda_adapter(_fusion_provider)
        _glm5_modeling.recurrent_kimi_delta_attention = fusion_kda_adapter(
            _fusion_provider, recurrent=True
        )
    elif _BOUND_KDA_BACKEND == "torch":
        # The decorated functions retain the readable Transformers reference
        # under ``__wrapped__``.  Use it only when explicitly requested.
        import inspect

        _glm5_modeling.chunk_kimi_delta_attention = windowed_native_kda_adapter(
            inspect.unwrap(_glm5_modeling.chunk_kimi_delta_attention)
        )
        _glm5_modeling.recurrent_kimi_delta_attention = inspect.unwrap(
            _glm5_modeling.recurrent_kimi_delta_attention
        )

    from transformers.cache_utils import StaticCache
    from transformers.models.glm5_next.modeling_glm5_next import (
        Glm5NextTextAttention,
        Glm5NextTextHyperConnection,
        Glm5NextTextMoE,
        Glm5NextTextRMSNorm,
        Glm5NextTextRMSNormGated,
    )
except ImportError:  # pragma: no cover - depends on the installed Transformers
    Glm5NextTextAttention = None
    Glm5NextTextHyperConnection = None
    Glm5NextTextMoE = None
    Glm5NextTextRMSNorm = None
    Glm5NextTextRMSNormGated = None
    StaticCache = None


DSA_WINDOW_TOKENS_ENV = "LLMCOMPRESSOR_DSA_WINDOW_TOKENS"
HC_WINDOW_TOKENS_ENV = "LLMCOMPRESSOR_HC_WINDOW_TOKENS"
_LOGGED_DSA_WINDOWS: set[tuple[str, int, int, int]] = set()
_LOGGED_HC_WINDOWS: set[tuple[str, int, int, int]] = set()
_LOGGED_GATED_NORM_WINDOWS: set[tuple[str, int, int, int]] = set()

if StaticCache is not None:

    class _PrefixStaticCache(StaticCache):
        """Preallocate DSA state while exposing only the initialized prefix."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._kv_lengths: dict[int, int] = {}
            self._indexer_lengths: dict[int, int] = {}

        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            keys, values = super().update(
                key_states,
                value_states,
                layer_idx,
                *args,
                **kwargs,
            )
            length = self._kv_lengths.get(layer_idx, 0) + key_states.shape[-2]
            self._kv_lengths[layer_idx] = length
            return keys[..., :length, :], values[..., :length, :]

        def update_indexer(self, indexer_key_states, layer_idx):
            states = super().update_indexer(indexer_key_states, layer_idx)
            length = (
                self._indexer_lengths.get(layer_idx, 0) + indexer_key_states.shape[1]
            )
            self._indexer_lengths[layer_idx] = length
            return states[:, :length]

else:  # pragma: no cover - only used without GLM-capable Transformers
    _PrefixStaticCache = None


def _require_transformers_glm5() -> None:
    if Glm5NextTextAttention is None:
        raise ImportError(
            "GLM-5.3 support requires Transformers with the glm5_next model "
            "implementation (Transformers main or a release containing it)."
        )


def _load_mtp_tensors(model_path: str, prefix: str) -> dict[str, torch.Tensor]:
    """Load one GLM-5.3 MTP layer from an index/shard checkpoint."""
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as file:
            weight_map = json.load(file)["weight_map"]
        shards = sorted(
            {
                shard
                for name, shard in weight_map.items()
                if name.startswith(prefix + ".")
            }
        )
    else:
        shards = ["model.safetensors"]

    tensors: dict[str, torch.Tensor] = {}
    for shard in shards:
        shard_path = os.path.join(model_path, shard)
        if not os.path.exists(shard_path):
            raise FileNotFoundError(
                f"GLM-5.3 MTP shard is missing: {shard_path}. "
                "The index is present, but the safetensors data must also be available."
            )
        with safe_open(shard_path, framework="pt") as file:
            for name in file.keys():
                if name.startswith(prefix + "."):
                    tensors[name[len(prefix) + 1 :]] = file.get_tensor(name)

    if not tensors:
        raise ValueError(
            f"No GLM-5.3 MTP tensors found under {prefix!r} in {model_path!r}."
        )
    return tensors


_EXPERT_WEIGHT_RE = re.compile(
    r"^mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)


def _fuse_mtp_experts(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert MTP checkpoint keys to the temporary Transformers layout.

    This is a checkpoint-loading conversion only.  The model is immediately
    passed through ``MoECalibrationModule`` before quantization; no
    ``LinearExperts2D`` path is used.
    """
    per_expert: dict[int, dict[str, torch.Tensor]] = {}
    result: dict[str, torch.Tensor] = {}
    for name, tensor in raw.items():
        match = _EXPERT_WEIGHT_RE.match(name)
        if match:
            per_expert.setdefault(int(match.group(1)), {})[match.group(2)] = tensor
        else:
            result[name] = tensor

    if not per_expert:
        return result

    expected = set(range(max(per_expert) + 1))
    if set(per_expert) != expected or any(
        set(parts) != {"gate_proj", "up_proj", "down_proj"}
        for parts in per_expert.values()
    ):
        raise ValueError(
            "GLM-5.3 MTP expert weights are incomplete; cannot fuse them safely."
        )

    result["mlp.experts.gate_up_proj"] = torch.stack(
        [
            torch.cat([per_expert[i]["gate_proj"], per_expert[i]["up_proj"]], dim=0)
            for i in sorted(per_expert)
        ]
    )
    result["mlp.experts.down_proj"] = torch.stack(
        [per_expert[i]["down_proj"] for i in sorted(per_expert)]
    )
    return result


def _extended_text_config(config, layer_idx: int):
    """Add the regular DSA/sparse MTP slot to a 45-layer text config."""
    text_config = (
        config.get_text_config() if hasattr(config, "get_text_config") else config
    )
    extended = copy.copy(text_config)
    for field, value in (
        ("layer_types", "deepseek_sparse_attention"),
        ("mlp_layer_types", "sparse"),
        ("indexer_types", "full"),
    ):
        values = list(getattr(text_config, field))
        if len(values) <= layer_idx:
            values.extend([value] * (layer_idx + 1 - len(values)))
        setattr(extended, field, values)
    return extended


class Glm5NextMTPLayer(nn.Module):
    """One regular DSA+MoE MTP decoder used by GLM-5.3-Flash.

    The main GLM-5.3 stack uses mHC and KDA layers, but the MTP checkpoint has
    only ``input_layernorm``/``post_attention_layernorm`` and DSA projections.
    This intentionally mirrors the non-mHC decoder path used by
    ``vllm/models/glm5next/nvidia/mtp.py`` and SGLang's
    ``glm5_next_nextn.py``/``deepseek_nextn.py``.  Building the Transformers
    decoder class directly would incorrectly allocate mHC parameters that are
    absent from the MTP checkpoint, so the plain residual path is assembled
    explicitly here.
    """

    _no_split_modules = ["Glm5NextMTPLayer"]

    def __init__(
        self,
        model,
        layer_idx: int,
        raw_tensors: dict[str, torch.Tensor] | None = None,
    ):
        super().__init__()
        _require_transformers_glm5()
        if raw_tensors is not None and not any(
            name.startswith("self_attn.indexer.") for name in raw_tensors
        ):
            raise ValueError(
                "GLM-5.3 MTP requires its own full DSA indexer, but no "
                "self_attn.indexer.* tensors were found in the checkpoint."
            )
        config = _extended_text_config(model.config, layer_idx)
        reference = next(model.parameters())

        self.enorm = Glm5NextTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = Glm5NextTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self.input_layernorm = Glm5NextTextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.self_attn = Glm5NextTextAttention(config, layer_idx=layer_idx)
        self.post_attention_layernorm = Glm5NextTextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = Glm5NextTextMoE(config)
        self.mlp.experts.config = config
        self.shared_head = nn.Module()
        self.shared_head.norm = Glm5NextTextRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self.to(device=reference.device, dtype=reference.dtype)
        if raw_tensors is None:
            return
        state_dict = {
            name: tensor.to(device=reference.device, dtype=reference.dtype)
            for name, tensor in _fuse_mtp_experts(raw_tensors).items()
        }
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        missing = [name for name in missing if "inv_freq" not in name]
        if missing or unexpected:
            raise ValueError(
                "GLM-5.3 MTP state mismatch: "
                f"missing={missing}, unexpected={unexpected}"
            )

    def forward(
        self,
        previous_hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        embed_tokens: nn.Embedding | None = None,
        input_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            if input_ids is None or embed_tokens is None:
                raise ValueError("GLM-5.3 MTP needs input_ids or input_embeds")
            input_embeds = embed_tokens(input_ids)

        # A one-token target pass has no t+1 continuation to predict.  Avoid
        # entering the DSA indexer with a zero-length sequence; its view(...,
        # -1, ...) shape is undefined for that case.  The result is discarded
        # by the calibration wrapper, so returning the aligned hidden states is
        # sufficient and keeps generation-style calls valid.
        # The empty-sequence guard is needed for eager one-token target
        # passes, but ``shape[1] == 0`` is a data-dependent boolean during
        # FX tracing. Keep tracing through the MTP layer so its targets stay
        # visible to sequential/GPTQ target selection.
        if not is_fx_tracing() and input_embeds.shape[1] == 0:
            return previous_hidden_states

        hidden_states = self.eh_proj(
            torch.cat(
                [self.enorm(input_embeds), self.hnorm(previous_hidden_states)], dim=-1
            )
        )
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_out = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=None,
            use_cache=False,
            position_embeddings=None,
            prev_topk_indices=None,
        )
        hidden_states = residual + (
            attn_out[0] if isinstance(attn_out, tuple) else attn_out
        )

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return self.shared_head.norm(residual + hidden_states)


def _register_mtp_no_split_module(model: nn.Module) -> None:
    no_split_modules = list(getattr(model, "_no_split_modules", ()))
    if "Glm5NextMTPLayer" not in no_split_modules:
        model._no_split_modules = [*no_split_modules, "Glm5NextMTPLayer"]


def _configured_dsa_window_tokens() -> int | None:
    configured = os.getenv(DSA_WINDOW_TOKENS_ENV)
    if configured is None or not configured.strip():
        return None
    try:
        tokens = int(configured)
    except ValueError as error:
        raise ValueError(f"{DSA_WINDOW_TOKENS_ENV} must be an integer") from error
    if tokens <= 0:
        raise ValueError(f"{DSA_WINDOW_TOKENS_ENV} must be positive")
    return tokens


def _configured_hc_window_tokens() -> int | None:
    configured = os.getenv(HC_WINDOW_TOKENS_ENV)
    if configured is None or not configured.strip():
        return None
    try:
        tokens = int(configured)
    except ValueError as error:
        raise ValueError(f"{HC_WINDOW_TOKENS_ENV} must be an integer") from error
    if tokens <= 0:
        raise ValueError(f"{HC_WINDOW_TOKENS_ENV} must be positive")
    return tokens


def _gated_norm_workspace_bytes(
    elements_per_token: int,
    groups_per_token: int,
    element_size: int,
) -> int:
    return (
        elements_per_token * (4 * torch.float32.itemsize + element_size)
        + 4 * groups_per_token * torch.float32.itemsize
    )


def _gated_norm_window_tokens(
    hidden_states: torch.Tensor,
    *,
    available_bytes: int,
) -> int:
    sequence_length = hidden_states.shape[1]
    elements_per_token = hidden_states.numel() // sequence_length
    workspace_per_token = _gated_norm_workspace_bytes(
        elements_per_token,
        elements_per_token // hidden_states.shape[-1],
        hidden_states.element_size(),
    )
    persistent = hidden_states.numel() * hidden_states.element_size()
    tokens = max(0, available_bytes - persistent) // max(1, workspace_per_token)
    return min(sequence_length, max(1, tokens))


def _windowed_gated_norm_forward(self, hidden_states, gate=None):
    original_forward = self._streaming_gated_norm_forward
    if is_fx_tracing():
        return original_forward(hidden_states, gate)
    if (
        hidden_states.ndim < 3
        or hidden_states.shape[1] == 0
        or gate is None
        or gate.shape != hidden_states.shape
    ):
        return original_forward(hidden_states, gate)

    available = available_runtime_workspace_bytes(hidden_states)
    if available is None:
        return original_forward(hidden_states, gate)
    sequence_length = hidden_states.shape[1]
    window_tokens = _gated_norm_window_tokens(
        hidden_states,
        available_bytes=available,
    )
    while True:
        output = chunk_output = None
        try:
            output = torch.empty_like(hidden_states)
            for start in range(0, sequence_length, window_tokens):
                end = min(sequence_length, start + window_tokens)
                chunk_output = original_forward(
                    hidden_states[:, start:end],
                    gate[:, start:end],
                )
                output[:, start:end].copy_(chunk_output)
                chunk_output = None
            break
        except torch.OutOfMemoryError:
            output = chunk_output = None
            if window_tokens <= 1:
                raise
            window_tokens = max(1, window_tokens // 2)
        if hidden_states.device.type == "cuda":
            torch.cuda.empty_cache()
        logger.warning(
            "GLM5 gated RMSNorm window exceeded live device headroom | "
            f"retrying with {window_tokens:,} tokens"
        )

    identity = (
        str(hidden_states.device),
        sequence_length,
        hidden_states.numel() // sequence_length,
        window_tokens,
    )
    if window_tokens < sequence_length and identity not in _LOGGED_GATED_NORM_WINDOWS:
        _LOGGED_GATED_NORM_WINDOWS.add(identity)
        logger.info(
            "GLM5 gated RMSNorm uses token windows | "
            f"sequence={sequence_length:,} | window={window_tokens:,}"
        )
    return output


def _hc_runtime_bytes_per_token(hyper_connection: nn.Module) -> int:
    hidden_size = hyper_connection.fn.shape[1] // hyper_connection.hc_mult
    return (
        hidden_size * hyper_connection.fn.element_size()
        + (hyper_connection.hc_mult + hyper_connection.hc_mult**2)
        * torch.float32.itemsize
    )


def _hc_window_workspace_bytes(
    hyper_connection: nn.Module,
    window_tokens: int,
    *,
    batch_size: int,
) -> int:
    hidden_size = hyper_connection.fn.shape[1] // hyper_connection.hc_mult
    return (
        4
        * batch_size
        * window_tokens
        * hyper_connection.hc_mult
        * hidden_size
        * torch.float32.itemsize
    )


def _hc_fixed_runtime_bytes(hyper_connection: nn.Module) -> int:
    return max(
        1 << 20,
        _hc_window_workspace_bytes(
            hyper_connection,
            1,
            batch_size=1,
        ),
    )


def _hc_window_tokens(
    hyper_connection: nn.Module,
    *,
    total_tokens: int,
    sequence_length: int,
    batch_size: int,
    available_bytes: int,
) -> int:
    persistent = total_tokens * _hc_runtime_bytes_per_token(hyper_connection)
    per_window_token = _hc_window_workspace_bytes(
        hyper_connection,
        1,
        batch_size=batch_size,
    )
    tokens = max(1, available_bytes - persistent) // max(1, per_window_token)
    tokens = min(sequence_length, max(1, tokens))
    return max(1, tokens // 64 * 64) if tokens >= 64 else tokens


def _windowed_hc_forward(self, hidden_streams: torch.Tensor):
    original_forward = self._streaming_hc_forward
    sequence_length = hidden_streams.shape[1]
    if is_fx_tracing() or sequence_length == 0:
        return original_forward(hidden_streams)

    configured_window = _configured_hc_window_tokens()
    total_tokens = hidden_streams.shape[0] * sequence_length
    available = available_runtime_workspace_bytes(hidden_streams)
    full_runtime = total_tokens * _hc_runtime_bytes_per_token(
        self
    ) + _hc_window_workspace_bytes(
        self,
        sequence_length,
        batch_size=hidden_streams.shape[0],
    )
    if configured_window is None and (available is None or full_runtime <= available):
        return original_forward(hidden_streams)

    if configured_window is None:
        window_tokens = _hc_window_tokens(
            self,
            total_tokens=total_tokens,
            sequence_length=sequence_length,
            batch_size=hidden_streams.shape[0],
            available_bytes=available,
        )
    else:
        window_tokens = min(sequence_length, configured_window)

    while True:
        post = comb = collapsed = None
        chunk_post = chunk_comb = chunk_collapsed = None
        try:
            post = torch.empty(
                *hidden_streams.shape[:2],
                self.hc_mult,
                dtype=torch.float32,
                device=hidden_streams.device,
            )
            comb = torch.empty(
                *hidden_streams.shape[:2],
                self.hc_mult,
                self.hc_mult,
                dtype=torch.float32,
                device=hidden_streams.device,
            )
            collapsed = torch.empty(
                *hidden_streams.shape[:2],
                hidden_streams.shape[-1],
                dtype=hidden_streams.dtype,
                device=hidden_streams.device,
            )
            for start in range(0, sequence_length, window_tokens):
                end = min(sequence_length, start + window_tokens)
                chunk_post, chunk_comb, chunk_collapsed = original_forward(
                    hidden_streams[:, start:end]
                )
                post[:, start:end].copy_(chunk_post)
                comb[:, start:end].copy_(chunk_comb)
                collapsed[:, start:end].copy_(chunk_collapsed)
                del chunk_post, chunk_comb, chunk_collapsed
                chunk_post = chunk_comb = chunk_collapsed = None
            break
        except torch.OutOfMemoryError:
            if window_tokens <= 1:
                raise
            del (
                post,
                comb,
                collapsed,
                chunk_post,
                chunk_comb,
                chunk_collapsed,
            )
            window_tokens = max(1, window_tokens // 2)
            if window_tokens >= 64:
                window_tokens = max(64, window_tokens // 64 * 64)
            if hidden_streams.device.type == "cuda":
                torch.cuda.empty_cache()
            logger.warning(
                "GLM5 hyper-connection window exceeded live device headroom; "
                f"retrying with {window_tokens:,} tokens"
            )

    identity = (
        str(hidden_streams.device),
        sequence_length,
        self.hc_mult,
        window_tokens,
    )
    if identity not in _LOGGED_HC_WINDOWS:
        _LOGGED_HC_WINDOWS.add(identity)
        logger.info(
            "GLM5 hyper-connection uses token windows | "
            f"sequence={sequence_length:,} | window={window_tokens:,}"
        )
    return post, comb, collapsed


def _dsa_element_size(attention: nn.Module) -> int:
    return attention.o_proj.weight.element_size()


def _dsa_topk_width(attention: nn.Module) -> int:
    indexer = attention.indexer
    if indexer is None:
        return 0
    width = indexer.index_topk
    if indexer.index_kpool_always_select_tail:
        width += indexer.index_kpool - 1
    return width


def _dsa_pool_bytes_per_token(attention: nn.Module) -> int:
    indexer = attention.indexer
    if indexer is None:
        return 0
    element_size = _dsa_element_size(attention)
    grouped_states = 4 * indexer.head_dim * element_size
    fp32_states = 3 * indexer.head_dim * torch.float32.itemsize
    pool_outputs = ceil(
        (indexer.head_dim * element_size + 2 * torch.int64.itemsize)
        / indexer.index_kpool
    )
    return grouped_states + fp32_states + pool_outputs + 32


def _dsa_cross_bytes_per_query_key(attention: nn.Module) -> int:
    indexer = attention.indexer
    indexer_bytes = 0
    if indexer is not None:
        indexer_bytes = (
            ceil(
                (
                    3 * indexer.n_heads * torch.float32.itemsize
                    + 2 * torch.float32.itemsize
                    + 1
                )
                / indexer.index_kpool
            )
            + 2
        )
    if getattr(attention.config, "_attn_implementation", None) == "eager":
        attention_bytes = 2 * attention.num_heads * torch.float32.itemsize
    else:
        attention_bytes = 6
    return max(indexer_bytes, attention_bytes)


def _dsa_query_local_bytes(attention: nn.Module) -> int:
    element_size = _dsa_element_size(attention)
    projection_elements = (
        2 * attention.q_lora_rank
        + attention.num_heads * attention.qk_head_dim
        + 2 * attention.kv_lora_rank
        + 2 * attention.num_heads * (attention.qk_head_dim + attention.v_head_dim)
        + attention.hidden_size
    )
    indexer = attention.indexer
    indexer_bytes = 0
    if indexer is not None:
        indexer_elements = (
            indexer.n_heads * indexer.head_dim
            + 4 * indexer.head_dim
            + 2 * indexer.n_heads
        )
        indexer_bytes = indexer_elements * element_size
        indexer_bytes += 12 * _dsa_topk_width(attention)
    return projection_elements * element_size + indexer_bytes


def _dsa_runtime_bytes_per_token(attention: nn.Module) -> int:
    element_size = _dsa_element_size(attention)
    cache_bytes = (
        attention.num_heads
        * (attention.qk_head_dim + attention.v_head_dim)
        * element_size
    )
    output_bytes = attention.hidden_size * element_size
    indexer_cache = 0
    if attention.indexer is not None:
        indexer_cache = (2 * attention.indexer.head_dim + 1) * element_size
    return (
        cache_bytes
        + output_bytes
        + indexer_cache
        + _dsa_pool_bytes_per_token(attention)
        + _dsa_cross_bytes_per_query_key(attention)
    )


def _dsa_fixed_runtime_bytes(attention: nn.Module) -> int:
    return max(1 << 20, _dsa_query_local_bytes(attention))


def _dsa_runtime_bytes(
    attention: nn.Module,
    *,
    total_tokens: int,
    sequence_length: int,
    window_tokens: int,
    batch_size: int,
) -> int:
    baseline = total_tokens * _dsa_runtime_bytes_per_token(
        attention
    ) + batch_size * _dsa_fixed_runtime_bytes(attention)
    if window_tokens <= 1:
        return baseline
    per_extra_query = total_tokens * _dsa_cross_bytes_per_query_key(
        attention
    ) + batch_size * _dsa_query_local_bytes(attention)
    return baseline + (min(sequence_length, window_tokens) - 1) * per_extra_query


def _dsa_window_tokens(
    attention: nn.Module,
    *,
    total_tokens: int,
    sequence_length: int,
    batch_size: int,
    available_bytes: int,
) -> int:
    baseline = _dsa_runtime_bytes(
        attention,
        total_tokens=total_tokens,
        sequence_length=sequence_length,
        window_tokens=1,
        batch_size=batch_size,
    )
    per_extra_query = total_tokens * _dsa_cross_bytes_per_query_key(
        attention
    ) + batch_size * _dsa_query_local_bytes(attention)
    tokens = 1 + max(0, available_bytes - baseline) // max(1, per_extra_query)
    tokens = min(sequence_length, tokens)
    return max(1, tokens // 64 * 64) if tokens >= 64 else max(1, tokens)


def _slice_dsa_attention_mask(
    attention_mask: torch.Tensor | None,
    start: int,
    end: int,
) -> torch.Tensor | None:
    if attention_mask is None or attention_mask.ndim != 2:
        return attention_mask
    return attention_mask[:, start:end]


def _windowed_dsa_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    past_key_values=None,
    prev_topk_indices: torch.Tensor | None = None,
    **kwargs,
):
    original_forward = self._streaming_dsa_forward
    sequence_length = hidden_states.shape[1]
    if (
        is_fx_tracing()
        or sequence_length == 0
        or past_key_values is not None
        or StaticCache is None
    ):
        return original_forward(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            prev_topk_indices=prev_topk_indices,
            **kwargs,
        )

    configured_window = _configured_dsa_window_tokens()
    total_tokens = hidden_states.shape[0] * sequence_length
    available = available_runtime_workspace_bytes(hidden_states)
    full_runtime = _dsa_runtime_bytes(
        self,
        total_tokens=total_tokens,
        sequence_length=sequence_length,
        window_tokens=sequence_length,
        batch_size=hidden_states.shape[0],
    )
    if configured_window is None and (available is None or full_runtime <= available):
        return original_forward(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=None,
            prev_topk_indices=prev_topk_indices,
            **kwargs,
        )

    if configured_window is None:
        window_tokens = _dsa_window_tokens(
            self,
            total_tokens=total_tokens,
            sequence_length=sequence_length,
            batch_size=hidden_states.shape[0],
            available_bytes=available,
        )
    else:
        window_tokens = min(sequence_length, configured_window)

    while True:
        cache = output = topk_output = None
        chunk_output = chunk_weights = chunk_topk = None
        try:
            cache = _PrefixStaticCache(
                config=self.config,
                max_cache_len=sequence_length,
            )
            output = torch.empty_like(hidden_states)
            if self.next_skip_topk:
                topk_output = torch.empty(
                    hidden_states.shape[0],
                    sequence_length,
                    _dsa_topk_width(self),
                    dtype=torch.int32,
                    device=hidden_states.device,
                )
            for start in range(0, sequence_length, window_tokens):
                end = min(sequence_length, start + window_tokens)
                chunk_output, chunk_weights, chunk_topk = original_forward(
                    hidden_states=hidden_states[:, start:end],
                    attention_mask=_slice_dsa_attention_mask(
                        attention_mask, start, end
                    ),
                    past_key_values=cache,
                    prev_topk_indices=(
                        None
                        if prev_topk_indices is None
                        else prev_topk_indices[:, start:end]
                    ),
                    **kwargs,
                )
                output[:, start:end].copy_(chunk_output)
                if topk_output is not None:
                    topk_output[:, start:end].copy_(chunk_topk)
                del chunk_output, chunk_weights, chunk_topk
                chunk_output = chunk_weights = chunk_topk = None
            break
        except torch.OutOfMemoryError:
            if window_tokens <= 1:
                raise
            del (
                cache,
                output,
                topk_output,
                chunk_output,
                chunk_weights,
                chunk_topk,
            )
            window_tokens = max(1, window_tokens // 2)
            if window_tokens >= 64:
                window_tokens = max(64, window_tokens // 64 * 64)
            if hidden_states.device.type == "cuda":
                torch.cuda.empty_cache()
            logger.warning(
                "GLM5 DSA window exceeded live device headroom; retrying "
                f"with {window_tokens:,} tokens"
            )

    identity = (
        str(hidden_states.device),
        sequence_length,
        self.layer_idx,
        window_tokens,
    )
    if identity not in _LOGGED_DSA_WINDOWS:
        _LOGGED_DSA_WINDOWS.add(identity)
        logger.info(
            "GLM5 DSA uses state-preserving query windows | "
            f"layer={self.layer_idx} | sequence={sequence_length:,} | "
            f"window={window_tokens:,}"
        )
    return output, None, topk_output


def prepare_streaming_moe(model: nn.Module) -> None:
    """Keep routed expert calls visible to FX in the GLM text and MTP layers."""

    def estimate_kda_runtime_per_token(self, modules):
        linears = tuple(module for module in modules if isinstance(module, nn.Linear))
        transient = max(
            (
                4 * (2 * module.in_features + 2 * module.out_features)
                for module in linears
            ),
            default=0,
        )
        outputs = sum(4 * module.out_features for module in linears)
        backend_workspace = (
            2 * self.num_heads * (4 * self.head_dim + 1) if backend == "fla" else 0
        )
        return max(transient, outputs) + backend_workspace

    def estimate_kda_fixed_runtime(self, _modules):
        recurrent_state = (
            self.num_heads * self.head_dim * self.head_dim * torch.float32.itemsize
        )
        if backend != "torch":
            return recurrent_state
        return recurrent_state + native_kda_workspace_bytes(
            64, self.num_heads, self.head_dim, self.head_dim
        )

    def estimate_dsa_runtime_per_token(self, _modules):
        return _dsa_runtime_bytes_per_token(self)

    def estimate_dsa_fixed_runtime(self, _modules):
        return _dsa_fixed_runtime_bytes(self)

    def estimate_hc_runtime_per_token(self, _modules):
        return _hc_runtime_bytes_per_token(self)

    def estimate_hc_fixed_runtime(self, _modules):
        return _hc_fixed_runtime_bytes(self)

    def estimate_gated_norm_runtime_per_token(self, _modules):
        return self._streaming_gated_norm_width * max(
            torch.float32.itemsize, self.weight.element_size()
        )

    def estimate_gated_norm_fixed_runtime(self, _modules):
        return max(
            1 << 20,
            _gated_norm_workspace_bytes(
                self._streaming_gated_norm_width,
                self._streaming_gated_norm_width // self.weight.numel(),
                max(torch.float32.itemsize, self.weight.element_size()),
            ),
        )

    def forward(self, hidden_states):
        residual = hidden_states
        _, topk_weights, topk_indices = self.gate(hidden_states)
        hidden_states = hidden_states.flatten(0, -2)
        hidden_states = self.experts(hidden_states, topk_indices, topk_weights)
        return hidden_states.reshape_as(residual) + self.shared_experts(residual)

    backend = _BOUND_KDA_BACKEND
    text_config = model.config.get_text_config()
    linear_attn_config = getattr(text_config, "linear_attn_config", None)
    kda_layers = set(
        (
            linear_attn_config.get("kda_layers", ())
            if isinstance(linear_attn_config, Mapping)
            else getattr(linear_attn_config, "kda_layers", ())
        )
        or ()
    )
    model.config._streaming_kda_backend = backend
    for layer_index, layer in enumerate(model.model.language_model.layers):
        for hyper_connection in (
            getattr(layer, "attn_hc", None),
            getattr(layer, "ffn_hc", None),
        ):
            if Glm5NextTextHyperConnection is None or not isinstance(
                hyper_connection, Glm5NextTextHyperConnection
            ):
                continue
            hyper_connection._streaming_runtime_policy = "glm5-hc-windowed-v1"
            hyper_connection.estimate_streaming_runtime_bytes_per_token = (
                types.MethodType(
                    estimate_hc_runtime_per_token,
                    hyper_connection,
                )
            )
            hyper_connection.estimate_streaming_runtime_fixed_bytes = types.MethodType(
                estimate_hc_fixed_runtime,
                hyper_connection,
            )
            if not hasattr(hyper_connection, "_streaming_hc_forward"):
                hyper_connection._streaming_hc_forward = hyper_connection.forward
                hyper_connection.forward = types.MethodType(
                    _windowed_hc_forward,
                    hyper_connection,
                )
        attention = getattr(layer, "self_attn", None)
        gated_norm = getattr(attention, "o_norm", None)
        if Glm5NextTextRMSNormGated is not None and isinstance(
            gated_norm, Glm5NextTextRMSNormGated
        ):
            gated_norm._streaming_gated_norm_width = (
                attention.num_heads * attention.head_dim
            )
            gated_norm._streaming_runtime_policy = "glm5-gated-rmsnorm-windowed-v1"
            gated_norm.estimate_streaming_runtime_bytes_per_token = types.MethodType(
                estimate_gated_norm_runtime_per_token, gated_norm
            )
            gated_norm.estimate_streaming_runtime_fixed_bytes = types.MethodType(
                estimate_gated_norm_fixed_runtime, gated_norm
            )
            if not hasattr(gated_norm, "_streaming_gated_norm_forward"):
                gated_norm._streaming_gated_norm_forward = gated_norm.forward
                gated_norm.forward = types.MethodType(
                    _windowed_gated_norm_forward, gated_norm
                )
        if layer_index in kda_layers and backend in {"torch", "fla", "fusion"}:
            policy = {
                "torch": "glm5-kda-windowed-native-v1",
                "fla": "glm5-kda-fla-v1",
                "fusion": "glm5-kda-fusion-v1",
            }[backend]
            layer.self_attn._streaming_runtime_policy = policy
            layer.self_attn.estimate_streaming_runtime_bytes_per_token = (
                types.MethodType(estimate_kda_runtime_per_token, layer.self_attn)
            )
            layer.self_attn.estimate_streaming_runtime_fixed_bytes = types.MethodType(
                estimate_kda_fixed_runtime, layer.self_attn
            )
        elif isinstance(attention, Glm5NextTextAttention):
            attention._streaming_runtime_policy = "glm5-dsa-windowed-static-v1"
            attention.estimate_streaming_runtime_bytes_per_token = types.MethodType(
                estimate_dsa_runtime_per_token, attention
            )
            attention.estimate_streaming_runtime_fixed_bytes = types.MethodType(
                estimate_dsa_fixed_runtime, attention
            )
            if not hasattr(attention, "_streaming_dsa_forward"):
                attention._streaming_dsa_forward = attention.forward
                attention.forward = types.MethodType(_windowed_dsa_forward, attention)
        if isinstance(layer.mlp, Glm5NextTextMoE):
            layer.mlp.forward = types.MethodType(forward, layer.mlp)


def _capture_text_inputs(language_model: nn.Module):
    inputs = {}
    caller_thread = get_ident()

    def capture(module, args, kwargs):
        if get_ident() == caller_thread:
            inputs["inputs_embeds"] = kwargs["inputs_embeds"]

    return inputs, language_model.register_forward_pre_hook(capture, with_kwargs=True)


def attach_mtp_layer(model, model_path: str | None = None) -> None:
    """Attach the calibration MTP layer and optionally load eager weights."""
    _require_transformers_glm5()
    text_config = model.config.get_text_config()
    mtp_count = getattr(text_config, "num_nextn_predict_layers", 1)
    if mtp_count != 1:
        raise ValueError(
            f"GLM-5.3 adapter currently expects one MTP layer, got {mtp_count}."
        )

    layer_idx = text_config.num_hidden_layers
    language_model = model.model.language_model
    if len(language_model.layers) != layer_idx:
        raise ValueError(
            f"Expected {layer_idx} loaded GLM-5.3 text layers, "
            f"got {len(language_model.layers)}."
        )
    prefix = f"model.language_model.layers.{layer_idx}"
    raw = _load_mtp_tensors(model_path, prefix) if model_path is not None else None
    mtp_layer = Glm5NextMTPLayer(model, layer_idx, raw)
    language_model.layers.append(mtp_layer)
    _register_mtp_no_split_module(model)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        output_router_logits=None,
        mm_token_type_ids=None,
        logits_to_keep=0,
        cache_position=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        target_inputs, handle = _capture_text_inputs(self.model.language_model)
        try:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                output_router_logits=output_router_logits,
                mm_token_type_ids=mm_token_type_ids,
                cache_position=cache_position,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )
        finally:
            handle.remove()
        hidden_states = outputs.last_hidden_state
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab_size,
                **kwargs,
            )

        if position_ids is None:
            if cache_position is not None:
                position_ids = cache_position
                if position_ids.ndim == 1:
                    position_ids = position_ids.unsqueeze(0)
            else:
                position_ids = torch.arange(
                    hidden_states.shape[1], device=hidden_states.device
                ).unsqueeze(0)
        if position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0)

        mtp_hidden_states = hidden_states[:, :-1, :]
        mtp_position_ids = position_ids[..., :-1]
        mtp_input_embeds = target_inputs["inputs_embeds"][:, 1:]
        if attention_mask is None:
            mtp_attention_mask = torch.ones(
                mtp_hidden_states.shape[:2],
                dtype=torch.bool,
                device=hidden_states.device,
            )
        elif not isinstance(attention_mask, dict) and attention_mask.ndim == 2:
            mtp_attention_mask = (
                attention_mask[:, :-1].bool() & attention_mask[:, 1:].bool()
            )
        else:
            raise ValueError(
                "GLM-5.3 MTP calibration expects a 2D padding mask; the HF "
                "KPool indexer builds its own causal sparse-attention mask."
            )

        self.model.language_model.layers[self.config.text_config.num_hidden_layers](
            previous_hidden_states=mtp_hidden_states,
            input_embeds=mtp_input_embeds,
            attention_mask=mtp_attention_mask,
            position_ids=mtp_position_ids,
        )

        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )

    model.forward = types.MethodType(forward, model)


try:
    from transformers.models.glm5_next.modeling_glm5_next import (
        MoeCausalLMOutputWithPast,
    )
except ImportError:  # pragma: no cover - imported only by the attach path
    MoeCausalLMOutputWithPast = None


__all__ = [
    "Glm5NextMTPLayer",
    "attach_mtp_layer",
    "prepare_streaming_moe",
]
