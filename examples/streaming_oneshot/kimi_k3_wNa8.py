"""Streaming Kimi K3 WNA8 (routed-expert W4, other-linear W8) PTQ.

Kimi K2.5 cannot be used as a naming template here: its experts are
``gate_proj/up_proj/down_proj`` and its MoE block has no K3 latent routed
projections.  K3 instead has ``block_sparse_moe.experts.<id>.w1/w2/w3`` stored
as MXFP4 ``weight_packed`` + ``weight_scale`` and uses SITU activation.  The
expert target set below is generated from the K3 safetensors index, so a layer
is quantized to INT4 only when its native checkpoint contains a scale tensor.

The default recipe uses RTN with the ``imatrix_mse`` weight observer.  Pass
``--use-gptq-quantization`` to run GPTQ with the same observer and schemes.
Activation and weight quantization are symmetric; weights are static per-channel
and activations are dynamic per-token.  ``pack_to_int8=True`` is
also fixed because K3's downstream compressed-tensors/vLLM loaders consume the
packed INT4 layout.  Decoder residual projections, the model-level
``output_attn_res_proj``, and latent routed-expert projections remain in their
source dtype to match the K3 W4A8 checkpoint layout.

Example::

    python examples/streaming_oneshot/kimi_k3_wNa8.py \
        --model-id /path/to/models/K3 \
        --dataset-id lmms-lab/flickr30k \
        --dataset-split test \
        --text-dataset-id HuggingFaceH4/ultrachat_200k \
        --text-dataset-split train_sft \
        --use-float32-scale-dtype \
        --output-dir /path/to/models/K3-WNA8

Add ``--expert-parallel-devices cuda:0 cuda:1`` to run routed experts across
GPUs with either recipe. The first device owns the non-expert modules and must
match ``--device`` when explicitly set. The per-owner token budget defaults to
``auto``. GPTQ propagates updated-weight outputs by default, while RTN reuses
calibration outputs. Pass ``--no-propagate-error`` to reuse outputs with GPTQ.

CUDA calibration defaults to FlashAttention 2 for text MLA. Use
``--text-attention eager`` only for short-sequence debugging or compatibility.

If quantization completes but publication fails, repeat the same command with
``--finalize-only``. Existing target shards are fingerprint-checked and reused;
missing static tensors are copied without rerunning quantization.

The K3 remote model code requires its normal runtime dependencies (including
``tiktoken``, ``einops``, ``fla-core``, ``flash-attn`` and ``torchvision``).
This repository does not need the full 96-shard checkpoint for the static MXFP4
decoder checks, but a complete checkpoint is required to run the end-to-end
streaming job.
"""

from __future__ import annotations

import argparse
import json
import re
from functools import partial
from pathlib import Path
from typing import Any

import torch
from compressed_tensors.quantization import QuantizationScheme
from compressed_tensors.quantization.quant_args import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)
from loguru import logger
from torch.utils.data import DataLoader
from transformers import AutoProcessor
from transformers.utils import is_flash_attn_2_available

from llmcompressor.datasets import (
    build_calibration_messages,
    load_calibration_datasets,
)
from llmcompressor.modeling.kimi_k3 import (
    KimiK3Config,
    KimiK3ForConditionalGeneration,
    patch_kimi_k3_transformers_compat,
)
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.streaming import KimiK3WeightMaterializer, streaming_oneshot
from llmcompressor.utils import ImatrixFallbackStats
from llmcompressor.utils.dev import resolve_execution_device

_EXPERT_TARGET_PATTERN = KimiK3WeightMaterializer.raw_expert_target
_EXPERT_TARGET = re.compile(
    r"^language_model\.model\.layers\.(\d+)\.block_sparse_moe\.experts\."
    r"(\d+)\.(w[123])$"
)
_OTHER_LINEAR_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "f_a_proj",
    "f_b_proj",
    "b_proj",
    "g_proj",
    "g_a_proj",
    "g_b_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
_OTHER_LINEAR_RE = re.compile(
    r"^language_model\.model\.(?!.*\.block_sparse_moe\.experts\.)(?:.*\.)?(?:"
    + "|".join(map(re.escape, _OTHER_LINEAR_SUFFIXES))
    + r")$"
)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be a non-negative integer")
    return parsed


def _expert_parallel_token_budget(value: str) -> str | int:
    if value == "auto":
        return value
    return positive_int(value)


def _preprocess_multimodal_example(
    example: dict[str, Any],
    index: int,
    *,
    processor: Any,
    text_examples: list[dict[str, Any]],
    max_sequence_length: int,
) -> dict[str, Any]:
    messages = build_calibration_messages(
        example,
        text_examples[index % len(text_examples)] if text_examples else None,
        image_format="image",
    )
    return processor(
        messages=messages,
        padding=False,
        max_length=max_sequence_length,
        truncation=True,
    )


def _collate_multimodal_batch(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    if len(batch) != 1:
        raise ValueError("Kimi K3 multimodal calibration requires batch-size=1")
    return {
        key: torch.tensor(
            value,
            dtype=torch.bfloat16 if key == "pixel_values" else None,
        )
        for key, value in batch[0].items()
    }


def _index_weight_map(model_id: Path) -> dict[str, str]:
    index_path = model_id / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing Kimi K3 index: {index_path}")
    with index_path.open(encoding="utf-8") as file:
        index = json.load(file)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid weight_map in {index_path}")
    return weight_map


def _expert_targets_from_index(
    model_id: Path, config: Any
) -> tuple[str, set[str]]:
    """Validate native MXFP4 expert keys and return a structural target regex."""
    weight_map = _index_weight_map(model_id)
    all_scale_keys = {key for key in weight_map if key.endswith(".weight_scale")}
    scale_keys = {
        key
        for key in all_scale_keys
        if _EXPERT_TARGET.match(key.removesuffix(".weight_scale"))
    }
    if not scale_keys:
        raise ValueError("Kimi K3 index contains no routed-expert weight_scale keys")
    unexpected_scales = all_scale_keys - scale_keys
    if unexpected_scales:
        raise ValueError(
            "Kimi K3 index contains weight_scale tensors outside routed experts: "
            f"{sorted(unexpected_scales)[:3]}"
        )

    targets = {key.removesuffix(".weight_scale") for key in scale_keys}
    all_packed_targets = {
        key.removesuffix(".weight_packed")
        for key in weight_map
        if key.endswith(".weight_packed")
    }
    packed_targets = {
        name for name in all_packed_targets if _EXPERT_TARGET.fullmatch(name)
    }
    unexpected_packed = all_packed_targets - packed_targets
    if unexpected_packed:
        raise ValueError(
            "Kimi K3 index contains weight_packed tensors outside routed experts: "
            f"{sorted(unexpected_packed)[:3]}"
        )
    if targets != packed_targets:
        missing_packed = sorted(targets - packed_targets)
        missing_scale = sorted(packed_targets - targets)
        raise ValueError(
            "Kimi K3 expert weight_scale/weight_packed targets differ: "
            f"missing_packed={missing_packed[:3]}, "
            f"missing_scale={missing_scale[:3]}"
        )

    matches = [_EXPERT_TARGET.fullmatch(name) for name in targets]
    layers = {int(match.group(1)) for match in matches}
    experts = {int(match.group(2)) for match in matches}
    projections = {match.group(3) for match in matches}

    text_config = getattr(config, "text_config", config)
    num_hidden_layers = int(text_config.num_hidden_layers)
    first_moe_layer = int(text_config.first_k_dense_replace)
    moe_layer_freq = int(getattr(text_config, "moe_layer_freq", 1))
    num_experts = int(text_config.num_experts)
    if moe_layer_freq <= 0 or num_experts <= 0:
        raise ValueError(
            "Kimi K3 num_experts and moe_layer_freq must be positive; "
            f"got num_experts={num_experts}, moe_layer_freq={moe_layer_freq}"
        )
    expected_layers = {
        layer
        for layer in range(num_hidden_layers)
        if layer >= first_moe_layer and layer % moe_layer_freq == 0
    }
    if layers != expected_layers:
        raise ValueError(
            "Kimi K3 expert layers disagree with text_config: "
            f"actual={sorted(layers)}, expected={sorted(expected_layers)}"
        )
    expected_experts = set(range(num_experts))
    if experts != expected_experts:
        raise ValueError(
            "Kimi K3 expert indices disagree with text_config: "
            f"actual_count={len(experts)}, expected_count={num_experts}, "
            f"missing={sorted(expected_experts - experts)[:3]}, "
            f"unexpected={sorted(experts - expected_experts)[:3]}"
        )
    if projections != {"w1", "w2", "w3"}:
        raise ValueError(f"Kimi K3 expert projections are incomplete: {projections}")
    expected_count = len(layers) * len(experts) * len(projections)
    if len(targets) != expected_count:
        raise ValueError(
            "Kimi K3 expert weight_scale keys do not form a complete "
            f"layer/expert/projection set: {len(targets)} != {expected_count}"
        )

    return _EXPERT_TARGET_PATTERN, targets


def _other_targets_from_index(
    model_id: Path, expert_targets: set[str]
) -> tuple[str, set[str]]:
    weight_names = {
        key.removesuffix(".weight")
        for key in _index_weight_map(model_id)
        if key.endswith(".weight") and key.startswith("language_model.model.")
    }
    other = {name for name in weight_names if _OTHER_LINEAR_RE.fullmatch(name)}
    if not other:
        raise ValueError("Kimi K3 index contains no non-expert Linear targets")
    overlap = other & expert_targets
    if overlap:
        raise ValueError(f"Kimi K3 INT4/INT8 target overlap: {sorted(overlap)[:3]}")
    return f"re:{_OTHER_LINEAR_RE.pattern}", other


def _resolve_text_attention(requested: str, device: torch.device) -> str:
    backend = requested
    if backend == "auto":
        backend = "flash_attention_2" if device.type == "cuda" else "eager"
    if backend == "flash_attention_2" and (
        device.type != "cuda" or not is_flash_attn_2_available()
    ):
        raise ValueError(
            "Kimi K3 text FlashAttention 2 requires a CUDA-compatible device and "
            "a working flash-attn installation. To run short calibration inputs "
            "without FlashAttention, explicitly pass --text-attention eager."
        )
    return backend


def _register_k3_model(model_id: Path, *, text_attention: str | None = None):
    """Load the repository-owned K3 config for the explicit local model factory."""

    # Transformers 5 renamed the FA2 capability flag. Keep the compatibility
    # shim used by the checkpoint-native loader before constructing the local
    # vision tower, which still advertises ``_supports_flash_attn_2``.
    patch_kimi_k3_transformers_compat()
    config = KimiK3Config.from_pretrained(model_id, local_files_only=True)
    if text_attention is not None:
        config.text_config._attn_implementation = text_attention
    return config


def _build_k3_streaming_model(config: KimiK3Config):
    requested = config.text_config._attn_implementation
    model = KimiK3ForConditionalGeneration(config)
    actual = model.language_model.model.config._attn_implementation
    if actual != requested:
        raise RuntimeError(
            f"Kimi K3 text attention changed from {requested!r} to {actual!r} "
            "during model initialization. Refusing to trace with a different backend."
        )
    logger.info(f"Kimi K3 streaming text MLA attention: {actual}")
    return model


def _kda_num_heads(config: Any) -> int:
    text_config = getattr(config, "text_config", None)
    linear_attn_config = getattr(text_config, "linear_attn_config", None)
    if isinstance(linear_attn_config, dict):
        num_heads = linear_attn_config.get("num_heads")
    else:
        num_heads = getattr(linear_attn_config, "num_heads", None)
    if isinstance(num_heads, bool) or not isinstance(num_heads, int) or num_heads <= 0:
        raise ValueError(
            "Kimi K3 text_config.linear_attn_config.num_heads must be a "
            "positive integer"
        )
    return num_heads


def _int_scheme(
    num_bits: int,
    targets: list[str],
    scale_dtype: torch.dtype | None = None,
) -> QuantizationScheme:
    return QuantizationScheme(
        targets=targets,
        weights=QuantizationArgs(
            num_bits=num_bits,
            type=QuantizationType.INT,
            strategy=QuantizationStrategy.CHANNEL,
            symmetric=True,
            dynamic=False,
            observer="imatrix_mse",
            scale_dtype=scale_dtype,
        ),
        input_activations=QuantizationArgs(
            num_bits=8,
            type=QuantizationType.INT,
            strategy=QuantizationStrategy.TOKEN,
            symmetric=True,
            dynamic=True,
            observer=None,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", "--model_id", type=Path, required=True)
    parser.add_argument("--dataset-id", "--dataset_id", required=True)
    parser.add_argument("--dataset-split", "--dataset_split", default="test")
    parser.add_argument("--text-dataset-id", "--text_dataset_id", default=None)
    parser.add_argument(
        "--text-dataset-split",
        "--text_dataset_split",
        default="train_sft",
    )
    parser.add_argument(
        "--num-calibration-samples",
        "--num_calibration_samples",
        type=positive_int,
        default=32,
    )
    parser.add_argument(
        "--text-calibration-samples",
        "--text_calibration_samples",
        type=non_negative_int,
        default=128,
        help="Number of text conversations to cycle across multimodal samples.",
    )
    parser.add_argument(
        "--max-sequence-length",
        "--max_sequence_length",
        type=positive_int,
        default=2048,
    )
    parser.add_argument("--batch-size", "--batch_size", type=positive_int, default=1)
    parser.add_argument("--output-dir", "--output_dir", type=Path, required=True)
    parser.add_argument("--work-dir", "--work_dir", type=Path, default=None)
    parser.add_argument("--device", help="Execution device, e.g. cpu or cuda:0.")
    parser.add_argument(
        "--text-attention",
        choices=("auto", "flash_attention_2", "eager"),
        default="auto",
        help="Text MLA backend: auto requires FA2 on CUDA and uses eager elsewhere.",
    )
    parser.add_argument(
        "--expert-parallel-devices",
        nargs="+",
        help="Expert owner devices, e.g. cuda:0 cuda:1. The first sets the "
        "execution device and must match --device if specified.",
    )
    parser.add_argument(
        "--expert-parallel-token-budget",
        type=_expert_parallel_token_budget,
        default="auto",
        help="Positive per-owner routed token ceiling, or auto (default).",
    )
    parser.add_argument(
        "--use-gptq-quantization",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use GPTQ with the same WNA8 schemes and iMatrix weight observer.",
    )
    parser.add_argument(
        "--propagate-error",
        "--propagate_error",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run a second forward with updated GPTQ weights "
        "(default: enabled for GPTQ). RTN always reuses calibration outputs.",
    )
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Publish completed work-dir shards without rerunning quantization.",
    )
    parser.add_argument(
        "--moe-calibrate-all-experts",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Calibrate every K3 routed expert on all tokens.",
    )
    parser.add_argument(
        "--use-float32-scale-dtype",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use float32 for weight scale tensors instead of bfloat16.",
    )
    args = parser.parse_args()
    if args.batch_size != 1:
        parser.error("Kimi K3 multimodal calibration requires --batch-size 1")
    if args.expert_parallel_token_budget != "auto" and not args.expert_parallel_devices:
        parser.error(
            "--expert-parallel-token-budget requires --expert-parallel-devices"
        )
    if args.expert_parallel_devices and args.device is None:
        args.device = args.expert_parallel_devices[0]

    try:
        device = resolve_execution_device(args.device)
        text_attention = _resolve_text_attention(args.text_attention, device)
    except ValueError as error:
        parser.error(str(error))

    model_id = args.model_id.expanduser().resolve()
    config = _register_k3_model(model_id, text_attention=text_attention)
    _, expert_targets = _expert_targets_from_index(model_id, config)
    other_pattern, other_targets = _other_targets_from_index(model_id, expert_targets)

    processor = AutoProcessor.from_pretrained(
        model_id,
        trust_remote_code=True,
        local_files_only=True,
    )
    multimodal_dataset, text_examples = load_calibration_datasets(
        args.dataset_id,
        args.dataset_split,
        args.text_dataset_id,
        args.text_dataset_split,
        args.num_calibration_samples,
        args.text_calibration_samples if args.text_dataset_id else 0,
    )
    dataset = multimodal_dataset.map(
        partial(
            _preprocess_multimodal_example,
            processor=processor,
            text_examples=text_examples,
            max_sequence_length=args.max_sequence_length,
        ),
        with_indices=True,
        remove_columns=multimodal_dataset.column_names,
    )
    calibration_dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=_collate_multimodal_batch,
    )

    ignores = [
        r"re:^vision_tower(?:\.|$)",
        r"re:^mm_projector(?:\.|$)",
        r"re:.*\.embed_tokens$",
        r"re:.*\.lm_head$",
    ]
    scale_dtype = torch.float32 if args.use_float32_scale_dtype else None
    config_groups = {
        "routed_experts_w4a8": _int_scheme(
            4, [KimiK3WeightMaterializer.linearized_expert_target], scale_dtype
        ),
        "other_linear_w8a8": _int_scheme(8, [other_pattern], scale_dtype),
    }
    modifier_class = (
        GPTQModifier if args.use_gptq_quantization else QuantizationModifier
    )
    modifier = modifier_class(config_groups=config_groups, ignore=ignores)

    with ImatrixFallbackStats():
        result = streaming_oneshot(
            model=model_id,
            model_config=config,
            model_factory=_build_k3_streaming_model,
            dataset=calibration_dataloader,
            tokenizer=processor,
            recipe=[modifier],
            output_dir=args.output_dir,
            work_dir=args.work_dir,
            num_calibration_samples=args.num_calibration_samples,
            max_seq_length=args.max_sequence_length,
            batch_size=args.batch_size,
            shuffle_calibration_samples=False,
            device=device,
            expert_parallel_devices=args.expert_parallel_devices,
            expert_parallel_token_budget=args.expert_parallel_token_budget,
            propagate_error=args.propagate_error,
            processor_identity={"kimi_k3_text_attention": text_attention},
            moe_calibrate_all_experts=args.moe_calibrate_all_experts,
            materializer=KimiK3WeightMaterializer(
                kda_num_heads=_kda_num_heads(config), linearized_expert_names=True
            ),
            # Keep adjacent boundaries in memory and publish final shards only.
            checkpoint_progress=False,
            # K3 downstream readers expect packed INT4 tensors in the output.
            pack_to_int8=True,
            overwrite_output=True,
            finalize_only=args.finalize_only,
        )
    processor.save_pretrained(result)
    print(
        f"Saved Kimi K3 WNA8 checkpoint to {result} "
        f"(INT4 routed experts={len(expert_targets)}, "
        f"INT8 other={len(other_targets)})"
    )


if __name__ == "__main__":
    main()
