"""
End-to-end MTP (Multi-Token Prediction) layer support for GLM-5 (GlmMoeDsa) quantization.

GLM-5 has 78 main decoder layers (0–77) plus one MTP layer at index 78
(``model.layers.78.*`` in the checkpoint).  The HuggingFace transformers
``GlmMoeDsaPreTrainedModel`` has::

    _keys_to_ignore_on_load_unexpected = [r"model\\.layers\\.78.*"]

so layer 78 is silently dropped during ``from_pretrained`` and never quantized.

This module provides :func:`attach_mtp_layer` which:

1. Reads the MTP weights directly from the safetensors shards.
2. Builds a :class:`GlmMoeDsaMTPLayer` using the same
   ``GlmMoeDsaDecoderLayer`` / ``GlmMoeDsaRMSNorm`` classes from transformers,
   so all sub-modules (attention projections, MoE experts, norms) are identical
   in structure to the main model layers.
3. Appends the MTP layer at its checkpoint index under ``model.model.layers``
   so its calibration targets and saved tensor names share the same prefix.
4. Monkey-patches ``model.forward`` to run a second forward through the MTP
   layer after the main model forward.  The MTP logits are discarded; only
   the activations matter for Hessian accumulation.

MTP forward formula (mirrors sglang / DeepSeek-V3 NextN design)::

    mtp_hidden = eh_proj(concat(enorm(embed_tokens(input_ids)), hnorm(main_hidden)))
    mtp_out    = decoder(mtp_hidden, ...)          # GlmMoeDsaDecoderLayer
    mtp_out    = shared_head_norm(mtp_out)

Usage in a quantization script::

    from llmcompressor.modeling.glm_moe_dsa_mtp import GlmMoeDsaOneshot, attach_mtp_layer

    model = AutoModelForCausalLM.from_pretrained(model_id, ...)
    attach_mtp_layer(model, model_id)
    GlmMoeDsaOneshot(model=model, recipe=recipe, dataset=dataset)()
"""

from __future__ import annotations

import copy
import json
import os
import types
from typing import Optional

import torch
import torch.nn as nn
from compressed_tensors.utils import patch_attr
from safetensors import safe_open
from torch.fx._symbolic_trace import is_fx_tracing
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.glm_moe_dsa import modeling_glm_moe_dsa
from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
    GlmMoeDsaDecoderLayer,
    GlmMoeDsaRMSNorm,
)

from llmcompressor.entrypoints.oneshot import Oneshot

_COMPRESSION_MASK_FACTORY = getattr(modeling_glm_moe_dsa, "create_compression_mask", None)

# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _load_mtp_tensors(model_path: str, mtp_prefix: str) -> dict[str, torch.Tensor]:
    """Return every tensor whose name starts with ``<mtp_prefix>.`` ."""
    index_file = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(index_file):
        with open(index_file) as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]
        shard_files = sorted(
            {v for k, v in weight_map.items() if k.startswith(mtp_prefix + ".")}
        )
    else:
        shard_files = ["model.safetensors"]

    tensors: dict[str, torch.Tensor] = {}
    for shard in shard_files:
        path = os.path.join(model_path, shard)
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                if key.startswith(mtp_prefix + "."):
                    tensors[key] = f.get_tensor(key)

    if not tensors:
        raise ValueError(
            f"No tensors found with prefix '{mtp_prefix}' in {model_path}. "
            "Make sure this is a GLM-5 checkpoint that contains MTP weights."
        )
    return tensors


def _strip_prefix(
    tensors: dict[str, torch.Tensor], prefix: str
) -> dict[str, torch.Tensor]:
    dot = prefix + "."
    return {k[len(dot):]: v for k, v in tensors.items() if k.startswith(dot)}


# ---------------------------------------------------------------------------
# MTP-specific weight names (not part of the decoder sub-module)
# ---------------------------------------------------------------------------
# Checkpoint layout (relative to ``model.layers.78.``):
#   enorm.weight                   -> enorm
#   hnorm.weight                   -> hnorm
#   eh_proj.weight                 -> eh_proj
#   shared_head.norm.weight        -> shared_head.norm

_MTP_SPEC_PREFIXES = ("enorm.", "hnorm.", "eh_proj.", "shared_head.")


def _fuse_moe_expert_weights(
    decoder_sd: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """
    Convert per-expert Linear keys in *decoder_sd* into the fused 3-D tensors
    that ``GlmMoeDsaNaiveMoe`` expects.

    Checkpoint format (one entry per expert):
        mlp.experts.<i>.gate_proj.weight  [moe_intermediate, hidden]
        mlp.experts.<i>.up_proj.weight    [moe_intermediate, hidden]
        mlp.experts.<i>.down_proj.weight  [hidden, moe_intermediate]

    GlmMoeDsaNaiveMoe format:
        mlp.experts.gate_up_proj  [num_experts, 2*moe_intermediate, hidden]
        mlp.experts.down_proj     [num_experts, hidden, moe_intermediate]

    Keys that do not match the per-expert pattern are passed through unchanged.
    """
    import re

    _EXPERT_RE = re.compile(
        r"^(mlp\.experts\.)(\d+)\.(gate_proj|up_proj|down_proj)(\.weight)$"
    )

    per_expert: dict[int, dict[str, torch.Tensor]] = {}
    passthrough: dict[str, torch.Tensor] = {}

    for key, tensor in decoder_sd.items():
        m = _EXPERT_RE.match(key)
        if m:
            idx = int(m.group(2))
            proj = m.group(3)
            per_expert.setdefault(idx, {})[proj] = tensor
        else:
            passthrough[key] = tensor

    if not per_expert:
        return decoder_sd  # no individual expert keys – nothing to fuse

    num_experts = max(per_expert) + 1
    gate_up_list: list[torch.Tensor] = []
    down_list: list[torch.Tensor] = []
    for i in range(num_experts):
        exp = per_expert[i]
        # cat gate+up along dim-0 → [2*moe_intermediate, hidden]
        gate_up_list.append(torch.cat([exp["gate_proj"], exp["up_proj"]], dim=0))
        down_list.append(exp["down_proj"])

    fused = dict(passthrough)
    fused["mlp.experts.gate_up_proj"] = torch.stack(gate_up_list, dim=0)
    fused["mlp.experts.down_proj"] = torch.stack(down_list, dim=0)
    return fused


# ---------------------------------------------------------------------------
# MTP layer module
# ---------------------------------------------------------------------------

def _build_mtp_attention_mask(config, hidden_states, position_ids, padding_mask):
    if _COMPRESSION_MASK_FACTORY is not None:
        if padding_mask is not None:
            if not isinstance(padding_mask, torch.Tensor) or padding_mask.ndim != 2:
                raise ValueError("GLM-5 MTP calibration expects a 2D padding mask")
            padding_mask = padding_mask[:, :-1].bool() & padding_mask[:, 1:].bool()
        return _COMPRESSION_MASK_FACTORY(
            config=config,
            inputs_embeds=hidden_states,
            attention_mask=padding_mask,
            cache=None,
        )

    key_positions = position_ids[:, None, None, :]
    query_positions = position_ids[:, None, :, None]
    batch_size, seq_length = hidden_states.shape[:2]
    mask = hidden_states.new_zeros((batch_size, 1, seq_length, seq_length))
    mask = mask.masked_fill(key_positions > query_positions, -1e4)
    if padding_mask is not None:
        mask = mask.masked_fill(padding_mask[:, None, None, 1:] == 0, -1e4)
    return mask


class GlmMoeDsaMTPLayer(GlmMoeDsaDecoderLayer):
    """
    One MTP (Multi-Token Prediction) layer for GLM-5.

    Sub-modules
    -----------
    enorm           : RMSNorm applied to the main model's ``hidden_states``.
    hnorm           : RMSNorm applied to the token embedding branch.
    eh_proj         : Linear projection kept in BF16 and excluded from quantization.
    shared_head.norm: Final RMSNorm before the shared ``lm_head``.
    """

    def __init__(
        self,
        config,
        mtp_layer_idx: int,
        raw_tensors: dict[str, torch.Tensor],
        dtype: torch.dtype,
        device: torch.device,
    ):
        # GlmMoeDsaDecoderLayer / GlmMoeDsaAttention access config list fields
        # like mlp_layer_types[mtp_layer_idx] and indexer_types[mtp_layer_idx].
        # The main-model config only has entries for layers 0..num_hidden_layers-1,
        # so we extend them (on a shallow copy) before constructing the decoder.
        needs_extend = (
            len(config.mlp_layer_types) <= mtp_layer_idx
            or (
                hasattr(config, "indexer_types")
                and len(config.indexer_types) <= mtp_layer_idx
            )
        )
        if needs_extend:
            extended = copy.copy(config)
            if len(config.mlp_layer_types) <= mtp_layer_idx:
                extended.mlp_layer_types = (
                    list(config.mlp_layer_types)
                    + ["sparse"] * (mtp_layer_idx - len(config.mlp_layer_types) + 1)
                )
            if hasattr(config, "indexer_types") and len(config.indexer_types) <= mtp_layer_idx:
                # GLM-5.2 introduced cross-layer top-k sharing where some layers run a
                # `"full"` indexer and others are `"shared"` (reuse the previous full
                # layer's top-k). The MTP layer's indexer mode is NOT inferable from the
                # last main layer:
                #   - GLM-5.1: indexer_types absent in config → defaults to all `"full"`,
                #     and MTP layer also has its own indexer.
                #   - GLM-5.2: indexer_types has `"shared"` entries, and the last main
                #     layer (77) happens to be `"shared"`. But the MTP layer (78) ships
                #     with full `self_attn.indexer.*` weights in the checkpoint, so it
                #     must be configured as `"full"`.
                # Detect from the raw tensors whether the MTP layer carries its own
                # indexer weights, and set the slot accordingly.
                mtp_has_indexer = any(
                    name.startswith("self_attn.indexer.") for name in raw_tensors
                )
                fill = "full" if mtp_has_indexer else "shared"
                extended.indexer_types = (
                    list(config.indexer_types)
                    + [fill] * (mtp_layer_idx - len(config.indexer_types) + 1)
                )
        else:
            extended = config

        super().__init__(extended, layer_idx=mtp_layer_idx)
        self.mtp_config = extended
        hidden_size = config.hidden_size
        self.enorm = GlmMoeDsaRMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.hnorm = GlmMoeDsaRMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.shared_head = nn.Module()
        self.shared_head.norm = GlmMoeDsaRMSNorm(hidden_size, eps=config.rms_norm_eps)

        self.to(device=device, dtype=dtype)
        state_dict = _fuse_moe_expert_weights(raw_tensors)
        missing, _ = self.load_state_dict(state_dict, strict=False)
        own_missing = [name for name in missing if name.startswith(_MTP_SPEC_PREFIXES)]
        if own_missing:
            raise ValueError(
                f"[GlmMoeDsaMTPLayer] Missing MTP-specific weights: {own_missing}\n"
                f"Available keys in checkpoint: {list(raw_tensors)}"
            )
        non_rotary = [name for name in missing if "inv_freq" not in name]
        if non_rotary:
            print(f"[GlmMoeDsaMTPLayer] Decoder missing weights: {non_rotary}")

    def forward(
        self,
        token_hidden_states: torch.Tensor,
        input_ids: Optional[torch.Tensor],
        embed_tokens: nn.Embedding,
        input_embeds: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple] = None,
        **kwargs,
    ) -> torch.Tensor:
        if not is_fx_tracing() and token_hidden_states.shape[1] == 0:
            return token_hidden_states

        if input_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or input_embeds must be provided")
            input_embeds = embed_tokens(input_ids)
        token_embeds = input_embeds
        mtp_input = torch.cat(
            [self.enorm(token_embeds), self.hnorm(token_hidden_states)],
            dim=-1,
        )

        # DeepSeek/sglang MTP design: concat then project.
        # The token branch flows through ``enorm`` and the speculative branch
        # flows through ``hnorm`` before the shared projection.
        #   eh_proj weight: [H, 2H]  (in=2H, out=H)
        mtp_hidden = self.eh_proj(mtp_input)
        attention_mask = _build_mtp_attention_mask(
            self.mtp_config, mtp_hidden, position_ids, attention_mask
        )

        mtp_out = super().forward(
            mtp_hidden,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )

        # GlmMoeDsaDecoderLayer.forward returns (hidden_states, ...) tuple;
        # extract the tensor before passing to the norm.
        if isinstance(mtp_out, tuple):
            mtp_out = mtp_out[0]

        return self.shared_head.norm(mtp_out)


class GlmMoeDsaOneshot(Oneshot):
    """Calibrate a GLM model whose MTP forward is installed by ``attach_mtp_layer``."""

    def validate_model(self, model):
        mtp = getattr(model, "mtp", None)
        if isinstance(mtp, GlmMoeDsaMTPLayer) and model.model.layers[-1] is mtp:
            with patch_attr(self, "recipe", None):
                return super().validate_model(model)
        return super().validate_model(model)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def attach_mtp_layer(model, model_path: str) -> None:
    """
    Load the MTP layer (``model.layers.{num_hidden_layers}.*``) from *model_path*
    and attach it to *model* so that the MTP decoder participates in the
    calibration forward pass and gets quantized end-to-end.

    The function mutates *model* in-place:

    * Appends a :class:`GlmMoeDsaMTPLayer` at the checkpoint layer index.
      ``model.mtp`` is an alias used by the checkpoint saver to recognize loaded MTP.
    * Replaces ``model.forward`` with a patched version that runs an additional
      MTP forward after every main-model forward.  The MTP logits are discarded;
      only the activations matter for Hessian accumulation.

    Parameters
    ----------
    model :
        A ``GlmMoeDsaForCausalLM`` instance already loaded via
        ``AutoModelForCausalLM.from_pretrained``.
    model_path :
        Directory containing the original (BF16) safetensors shards.
    """
    config = model.config
    mtp_layer_idx = config.num_hidden_layers   # layer 78 for GLM-5
    layers = model.model.layers
    if hasattr(model, "mtp") or len(layers) != mtp_layer_idx:
        raise ValueError(
            f"Expected {mtp_layer_idx} GLM backbone layers before MTP attach"
        )

    try:
        ref_param = next(iter(model.parameters()))
        dtype, device = ref_param.dtype, ref_param.device
    except StopIteration:
        dtype, device = torch.bfloat16, torch.device("cpu")

    mtp_prefix = f"model.layers.{mtp_layer_idx}"
    print(f"[attach_mtp_layer] Loading MTP weights from '{mtp_prefix}' ...")

    raw = _load_mtp_tensors(model_path, mtp_prefix)
    raw = _strip_prefix(raw, mtp_prefix)
    print(f"[attach_mtp_layer] Found {len(raw)} MTP tensors.")

    mtp_layer = GlmMoeDsaMTPLayer(
        config=config,
        mtp_layer_idx=mtp_layer_idx,
        raw_tensors=raw,
        dtype=dtype,
        device=device,
    )
    layers.append(mtp_layer)
    object.__setattr__(model, "mtp", mtp_layer)
    no_split_modules = list(getattr(model, "_no_split_modules", ()) or ())
    mtp_class_name = type(mtp_layer).__name__
    if mtp_class_name not in no_split_modules:
        model._no_split_modules = [*no_split_modules, mtp_class_name]

    # ------------------------------------------------------------------
    # Patch model.forward to include MTP in a single backbone pass.
    #
    # Design constraints imposed by the sequential pipeline:
    #
    # 1. `inspect.getsource(model.forward)` fetches the source and `exec`s it
    #    in the namespace of `GlmMoeDsaForCausalLM`'s module.  The exec'd
    #    code must define a name ``"forward"`` in that namespace, so the
    #    inner function must be named exactly ``forward``.
    #
    # 2. The exec'd function runs with only the transformers module's globals
    #    in scope – no closures allowed.  Every symbol must be either:
    #    - a name already present in ``transformers.models.glm_moe_dsa``'s
    #      module dict  (e.g. ``CausalLMOutputWithPast``, ``torch``), or
    #    - an attribute access via ``self`` (the bound model instance).
    #
    # 3. The function must be bound with ``types.MethodType`` so that
    #    ``model.forward.__func__`` exists (required by compressed_tensors'
    #    ``offload_module``).
    #
    # 4. We must NOT call the backbone (``self.model``) twice.  The pipeline
    #    uses ``torch.fx.symbolic_trace``; two calls to the same sub-module
    #    would produce a malformed computation graph.  Therefore we inline
    #    the CausalLM logic here and call ``self.model`` exactly once.
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        cache_position=None,
        logits_to_keep=0,
        **kwargs,
    ):
        # ---- backbone (single pass) ----
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state

        # ---- lm_head logits (mirrors GlmMoeDsaForCausalLM.forward) ----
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
                vocab_size=self.config.vocab_size,
                **kwargs,
            )

        # ---- MTP forward ----
        # Activations flow through MTP Linear layers for calibration statistics.
        # The MTP logits are intentionally discarded.
        if position_ids is None:
            if cache_position is not None:
                position_ids = cache_position.unsqueeze(0)
            else:
                seq_len = hidden_states.shape[1]
                position_ids = torch.arange(
                    seq_len, device=hidden_states.device
                ).unsqueeze(0)

        # NextN consumes token t+1 together with the target hidden at t. The
        # first token has no preceding target hidden and is excluded.
        mtp_hidden_states = hidden_states[:, :-1, :]
        mtp_position_ids = position_ids[..., 1:]
        mtp_input_ids = input_ids[:, 1:] if input_ids is not None else None
        mtp_input_embeds = inputs_embeds[:, 1:] if inputs_embeds is not None else None

        mtp_position_embeddings = self.model.rotary_emb(
            mtp_hidden_states, mtp_position_ids
        )
        self.model.layers[self.config.num_hidden_layers](
            token_hidden_states=mtp_hidden_states,
            input_ids=mtp_input_ids,
            input_embeds=mtp_input_embeds,
            embed_tokens=self.model.embed_tokens,
            attention_mask=attention_mask,
            position_ids=mtp_position_ids,
            past_key_values=None,
            cache_position=None,
            position_embeddings=mtp_position_embeddings,
        )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    # Bind as a proper method:
    #   - model.forward.__func__ exists  → compressed_tensors offload_module ✓
    #   - model.forward.__name__ == "forward"  → namespace["forward"] after exec ✓
    model.forward = types.MethodType(forward, model)

    print(
        "[attach_mtp_layer] Done. MTP sub-modules: "
        + ", ".join(n for n, _ in mtp_layer.named_modules() if n)
    )
