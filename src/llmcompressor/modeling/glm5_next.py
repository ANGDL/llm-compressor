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
from threading import get_ident

import torch
from safetensors import safe_open
from torch import nn
from torch.fx._symbolic_trace import is_fx_tracing

from llmcompressor.utils.fusion_backend import (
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

    from transformers.models.glm5_next.modeling_glm5_next import (
        Glm5NextTextAttention,
        Glm5NextTextMoE,
        Glm5NextTextRMSNorm,
    )
except ImportError:  # pragma: no cover - depends on the installed Transformers
    Glm5NextTextAttention = None
    Glm5NextTextMoE = None
    Glm5NextTextRMSNorm = None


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
        ("layer_types", "indexed_attention"),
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
