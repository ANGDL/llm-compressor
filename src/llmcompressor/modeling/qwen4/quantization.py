"""Quantization target rules for Qwen4 streaming calibration."""

from __future__ import annotations

import torch
from compressed_tensors.quantization import QuantizationScheme
from compressed_tensors.quantization.quant_args import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)

QWEN4_W8A8_COMMON_IGNORES = [
    r"lm_head",
    r"re:.*visual.*",
    r"re:.*embed_tokens$",
    r"re:.*hyper_connection_mixer\."
    r"(?:input_mix_weight_down|input_mix_weight_up)$",
    r"re:.*attn_hyper_connection\."
    r"(?:block_inject_weight|input_mix_weight_down|input_mix_weight_up)$",
    r"re:.*mlp_hyper_connection\."
    r"(?:block_inject_weight|input_mix_weight_down|input_mix_weight_up)$",
    r"re:.*linear_attn\."
    r"conv1d$",
    r"re:.*mlp\.gate$",
    r"re:.*shared_expert_gate$",
    r"re:.*norm$",
    r"re:.*mtp.*",
]

QWEN4_W8A8_NON_KLX_IGNORES = [
    r"re:.*linear_attn\."
    r"(?:in_proj_a|in_proj_b|in_proj_qkv|in_proj_z|out_proj|out_proj_sp)$",
    r"re:.*linear_attn\.in_proj_qkvzba$",
    r"re:.*mlp\.shared_expert\."
    r"(?:down_proj|gate_proj|up_proj)$",
    r"re:.*self_attn\.indexer\."
    r"index_qk_proj$",
    r"re:.*self_attn\."
    r"(?:k_proj|o_proj|o_proj_sp|q_proj|v_proj)$",
]

QWEN4_W8A8_PLE_IGNORES = [
    r"re:.*ple\.conv1d$",
    r"re:.*ple\.(?:key_proj|value_proj)$",
]

QWEN4_W8A8_PLE_LINEAR_IGNORES = [
    r"re:.*ple\.conv1d$",
]

QWEN4_ROUTED_EXPERT_TARGETS = [
    r"re:.*\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)$",
]

QWEN4_W4A8_W8_PATTERNS = [
    r"re:.*\.linear_attn\..*$",
    r"re:.*\.self_attn\..*$",
    r"re:.*\.mlp\.shared_expert\..*$",
    r"re:.*\.ple\.(?:key_proj|value_proj)$",
]


def qwen4_quantization_ignores(
    same_as_klx: bool = False, quantize_ple: bool = False
) -> list[str]:
    ignores = list(QWEN4_W8A8_COMMON_IGNORES)
    if not same_as_klx:
        ignores.extend(QWEN4_W8A8_NON_KLX_IGNORES)
    ignores.extend(
        QWEN4_W8A8_PLE_LINEAR_IGNORES if quantize_ple else QWEN4_W8A8_PLE_IGNORES
    )
    return ignores


def _w8a8_other_targets(same_as_klx: bool, quantize_ple: bool) -> list[str]:
    targets = []
    if same_as_klx:
        targets.extend(
            [
                r"re:.*\.linear_attn\.(?:in_proj_qkvzba|in_proj_qkvz|"
                r"in_proj_ba|in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|"
                r"out_proj|out_proj_sp)$",
                r"re:.*\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj|"
                r"o_proj_sp|indexer\.index_qk_proj)$",
                r"re:.*\.self_attn\.qkv_proj$",
                r"re:.*\.mlp\.shared_expert\."
                r"(?:down_proj|gate_proj|up_proj)$",
                r"re:.*\.mlp\.shared_expert\.gate_up_proj$",
            ]
        )
    if quantize_ple:
        targets.append(r"re:.*\.ple\.(?:key_proj|value_proj)$")
    return targets


def qwen4_mixed_w4a8_schemes(
    same_as_klx: bool = False, quantize_ple: bool = False
) -> dict[str, QuantizationScheme]:
    weights_4bit = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.CHANNEL,
        symmetric=True,
        dynamic=False,
        observer="imatrix_mse",
        scale_dtype=torch.float32,
    )
    weights_8bit = QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.CHANNEL,
        symmetric=True,
        dynamic=False,
        observer="imatrix_mse",
        scale_dtype=torch.float32,
    )
    activations_8bit = QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.TOKEN,
        symmetric=True,
        dynamic=True,
        observer=None,
        scale_dtype=torch.float32,
    )
    schemes = {
        "experts_w4a8": QuantizationScheme(
            targets=QWEN4_ROUTED_EXPERT_TARGETS,
            weights=weights_4bit,
            input_activations=activations_8bit,
        )
    }
    other_targets = _w8a8_other_targets(same_as_klx, quantize_ple)
    if other_targets:
        schemes["other_w8a8"] = QuantizationScheme(
            targets=other_targets,
            weights=weights_8bit,
            input_activations=activations_8bit,
        )
    return schemes
