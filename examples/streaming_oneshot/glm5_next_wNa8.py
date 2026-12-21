"""Stream GLM-5.3-Flash calibration and mixed W4A8/W8A8 quantization.

This example uses the out-of-core :func:`streaming_oneshot` frontend. Packed
routed experts are linearized by the frontend before recipe targets are resolved.
Routed expert projections use W4A8, while selected attention and dense/shared MLP
projections use W8A8. RTN is used by default; pass
``--use-gptq-quantization`` to use GPTQ with the same target selection.
``--no-use-imatrix`` switches the weight observer from ``imatrix_mse`` to
plain ``mse`` for experiments that intentionally exclude imatrix.
Routed experts can be distributed across multiple CUDA devices with
``--expert-parallel-devices``.
KDA/indexer parameters, norms, embeddings, heads, and the visual branch remain
in their source dtype. The text config must provide a non-empty
``linear_attn_config.kda_layers`` layout with valid layer indices; missing or
invalid layouts fail before calibration data is loaded.

Example::

    python examples/streaming_oneshot/glm5_next_wNa8.py \
        --model-id /models/GLM-5.3-Flash-BF16 \
        --dataset-id lmms-lab/flickr30k \
        --text-dataset-id HuggingFaceH4/ultrachat_200k \
        --text-calibration-samples 256 \
        --num-calibration-samples 256 \
        --output-dir /models/GLM-5.3-Flash-WNA8

For GPTQ with four expert-parallel owners::

    python examples/streaming_oneshot/glm5_next_wNa8.py \
        --model-id /models/GLM-5.3-Flash-BF16 \
        --dataset-id lmms-lab/flickr30k \
        --num-calibration-samples 128 \
        --use-gptq-quantization \
        --expert-parallel-devices cuda:0 cuda:1 cuda:2 cuda:3 \
        --output-dir /models/GLM-5.3-Flash-WNA8-GPTQ-EP4
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import torch
from compressed_tensors.quantization import QuantizationScheme
from compressed_tensors.quantization.quant_args import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    AutoProcessor,
)

from llmcompressor.datasets import (
    build_calibration_messages,
    load_calibration_datasets,
)
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.streaming import WeightMap, streaming_oneshot
from llmcompressor.utils import ImatrixFallbackStats
from llmcompressor.utils.fusion_backend import (
    KDA_WINDOW_TOKENS_ENV,
    load_fusion_provider,
    native_kda_workspace_bytes,
)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def preprocess_calibration(
    example: dict[str, Any],
    index: int,
    *,
    processor: Any,
    text_examples: list[dict[str, Any]],
    max_sequence_length: int,
) -> dict[str, Any]:
    if "input_ids" in example:
        return example
    messages = build_calibration_messages(
        example,
        text_examples[index % len(text_examples)] if text_examples else None,
        image_format="url",
    )
    if "image" in example and example["image"] is not None:
        return dict(
            processor.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                processor_kwargs={
                    "padding": False,
                    "max_length": max_sequence_length,
                    "truncation": True,
                },
            )
        )
    text = processor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return dict(
        processor(
            text=text,
            padding=False,
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=False,
        )
    )


def data_collator(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    if len(batch) != 1:
        raise ValueError("GLM-5.3 multimodal calibration requires batch_size=1")
    return {
        key: torch.as_tensor(
            value, dtype=torch.bfloat16 if key == "pixel_values" else None
        )
        for key, value in batch[0].items()
        if value is not None
    }


def _config_value(config, key):
    if isinstance(config, dict):
        return config.get(key)
    return getattr(config, key, None)


def _native_kda_runtime_bytes(config, sequence_length: int) -> int:
    text_config = _config_value(config, "text_config") or config
    linear_config = _config_value(text_config, "linear_attn_config")
    num_heads = _config_value(linear_config, "num_heads")
    head_dim = _config_value(linear_config, "head_dim")
    if not isinstance(num_heads, int) or not isinstance(head_dim, int):
        raise ValueError("GLM-5.3 KDA config must define num_heads and head_dim")
    return native_kda_workspace_bytes(
        sequence_length,
        num_heads,
        head_dim,
        head_dim,
    )


def _resolve_kda_backend(
    requested: str,
    *,
    required_bytes: int,
    usable_bytes: int | None,
    fusion_available: bool,
    fla_available: bool,
) -> str:
    oversized = usable_bytes is not None and required_bytes > usable_bytes
    if requested == "auto" and not oversized:
        return "auto"
    if requested == "auto":
        if fusion_available:
            return "fusion"
        return "torch"
    if oversized and requested not in {"fusion", "fla", "torch"}:
        raise RuntimeError(
            f"KDA backend {requested!r} has an estimated "
            f"{required_bytes / 2**30:.2f} GiB runtime working set, exceeding "
            f"the available {usable_bytes / 2**30:.2f} GiB; use fusion, fla, "
            "or the state-preserving torch window backend"
        )
    if requested == "fusion" and not fusion_available:
        raise RuntimeError("KDA backend 'fusion' is unavailable")
    if requested == "fla" and not fla_available:
        raise RuntimeError("KDA backend 'fla' is unavailable")
    return requested


def _fla_kda_available() -> bool:
    try:
        from fla.ops.kda import chunk_kda, fused_recurrent_kda
    except Exception:
        return False
    return callable(chunk_kda) and callable(fused_recurrent_kda)


def _configure_kda_backend(config, args) -> tuple[str, int, int | None]:
    required = _native_kda_runtime_bytes(config, args.max_sequence_length)
    device = torch.device(args.device)
    usable = None
    if device.type == "cuda" and torch.cuda.is_available():
        free = int(torch.cuda.mem_get_info(device)[0])
        usable = free
    resolved = _resolve_kda_backend(
        args.kda_backend,
        required_bytes=required,
        usable_bytes=usable,
        fusion_available=load_fusion_provider() is not None,
        fla_available=_fla_kda_available(),
    )
    os.environ["LLMCOMPRESSOR_KDA_BACKEND"] = resolved
    if args.kda_window_tokens is not None:
        os.environ[KDA_WINDOW_TOKENS_ENV] = str(args.kda_window_tokens)
    if resolved == "fla":
        os.environ["LLMCOMPRESSOR_DISABLE_TRITON"] = "0"
        os.environ["CT_ENFORCE_EAGER"] = "1"
    return resolved, required, usable


def build_ignores(config) -> list[str]:
    """Modules excluded from mixed W4A8/W8A8 quantization."""
    text_config = _config_value(config, "text_config")
    if text_config is None:
        text_config = config
    linear_attn_config = _config_value(text_config, "linear_attn_config")
    kda_layers = _config_value(linear_attn_config, "kda_layers")
    num_hidden_layers = _config_value(text_config, "num_hidden_layers")
    if not isinstance(kda_layers, (list, tuple)) or not kda_layers:
        raise ValueError(
            "GLM-5.3 text config must define linear_attn_config.kda_layers"
        )
    if not isinstance(num_hidden_layers, int) or any(
        not isinstance(layer, int) or layer < 0 or layer >= num_hidden_layers
        for layer in kda_layers
    ):
        raise ValueError("GLM-5.3 text config contains invalid KDA layer indices")

    kda_layer_pattern = "(?:" + "|".join(map(str, sorted(set(kda_layers)))) + ")"
    return [
        rf"re:.*\.layers\.{kda_layer_pattern}\.self_attn(?:\..*)?$",
        "lm_head",
        r"re:.*(?:^|\.)embed_tokens$",
        r"re:.*(?:^|\.)visual(?:\..*)?$",
        r"re:.*(?:^|\.)norm$",
        r"re:.*(?:^|\.)(?:input_layernorm|post_attention_layernorm)$",
        r"re:.*(?:^|\.)(?:attn_hc|ffn_hc|hyper_connection|mapping_proj|router)(?:\..*)?$",
        r"re:.*\.self_attn\.(?:indexer|kv_a_layernorm|kv_b_proj|q_a_layernorm)(?:\..*)?$",
        r"re:.*\.self_attn\.(?:f_a_proj|f_b_proj)$",
        r"re:.*\.mlp\.gate(?:\..*)?$",
        r"re:.*\.(?:enorm|hnorm|eh_proj|shared_head\.norm)$",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", type=Path, required=True)
    parser.add_argument("--dataset-id", nargs="+", default=["lmms-lab/flickr30k"])
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--text-dataset-id", default="HuggingFaceH4/ultrachat_200k")
    parser.add_argument("--text-dataset-split", default="train_sft")
    parser.add_argument("--text-calibration-samples", type=int, default=0)
    parser.add_argument("--num-calibration-samples", type=positive_int, default=32)
    parser.add_argument("--max-sequence-length", type=positive_int, default=4096)
    parser.add_argument("--batch-size", type=positive_int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--kda-backend",
        choices=("auto", "default", "fusion", "fla", "torch", "fla_reference"),
        default="auto",
        help=(
            "KDA execution backend. Auto selects a bounded backend when the "
            "native chunk workspace exceeds current device headroom."
        ),
    )
    parser.add_argument(
        "--kda-window-tokens",
        type=positive_int,
        default=None,
        help=(
            "Optional ceiling for state-preserving native KDA windows. The "
            "default derives the window from live device memory."
        ),
    )
    parser.add_argument(
        "--expert-parallel-devices",
        nargs="+",
        help="Expert owner devices, e.g. cuda:0 cuda:1; first must match --device.",
    )
    parser.add_argument(
        "--expert-parallel-token-budget",
        default="auto",
        help="Per-owner routed token ceiling, or auto for memory-based capacities.",
    )
    parser.add_argument(
        "--use-float32-scale-dtype", action=argparse.BooleanOptionalAction
    )
    parser.add_argument(
        "--shared-experts-bits",
        type=int,
        choices=(4, 8),
        default=8,
        help="Weight bits for mlp.shared_experts projections (default: 8).",
    )
    parser.add_argument(
        "--moe-calibrate-all-experts",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--checkpoint-progress",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--overwrite-output",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--async-save",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Overlap checkpoint writes with computation. Defaults to enabled for "
            "EP runs unless --checkpoint-progress is set."
        ),
    )
    parser.add_argument(
        "--use-gptq-quantization",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use GPTQ instead of RTN for the selected targets.",
    )
    parser.add_argument(
        "--propagate-error",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Control updated-weight propagation for GPTQ; RTN keeps the default "
            "calibration-output reuse behavior."
        ),
    )
    parser.add_argument(
        "--use-imatrix",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use the imatrix_mse weight observer. Disable with --no-use-imatrix "
            "to run plain MSE/GPTQ without imatrix."
        ),
    )
    args = parser.parse_args()
    if args.batch_size != 1:
        parser.error("GLM-5.3 multimodal calibration requires --batch-size 1")
    if args.text_calibration_samples < 0:
        parser.error("--text-calibration-samples must be non-negative")
    if args.async_save is None:
        args.async_save = (
            bool(args.expert_parallel_devices) and not args.checkpoint_progress
        )
    if args.checkpoint_progress and args.async_save:
        parser.error("--async-save cannot be combined with --checkpoint-progress")
    if args.expert_parallel_token_budget != "auto":
        try:
            args.expert_parallel_token_budget = int(args.expert_parallel_token_budget)
        except ValueError:
            parser.error("--expert-parallel-token-budget must be auto or an integer")
        if args.expert_parallel_token_budget <= 0:
            parser.error("--expert-parallel-token-budget must be positive")

    config = AutoConfig.from_pretrained(args.model_id, local_files_only=True)
    kda_backend, kda_required, kda_usable = _configure_kda_backend(config, args)
    if kda_backend != args.kda_backend:
        print(
            "Selected KDA backend "
            f"{kda_backend!r}: native estimate={kda_required / 2**30:.2f} GiB, "
            "usable="
            + (f"{kda_usable / 2**30:.2f} GiB" if kda_usable is not None else "unknown")
        )
    from llmcompressor.modeling.glm5_next import (
        attach_mtp_layer,
        prepare_streaming_moe,
    )

    ignores = build_ignores(config)
    processor = AutoProcessor.from_pretrained(
        args.model_id,
        local_files_only=True,
    )
    tokenizer = processor.tokenizer
    dataset, text_examples = load_calibration_datasets(
        args.dataset_id,
        args.dataset_split,
        args.text_dataset_id,
        args.text_dataset_split,
        args.num_calibration_samples,
        args.text_calibration_samples if args.text_dataset_id else 0,
        args.seed,
    )
    dataset = dataset.map(
        preprocess_calibration,
        with_indices=True,
        fn_kwargs={
            "processor": processor,
            "text_examples": text_examples,
            "max_sequence_length": args.max_sequence_length,
        },
        remove_columns=dataset.column_names,
    )
    calibration_dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=data_collator,
    )
    scale_dtype = torch.float32 if args.use_float32_scale_dtype else None
    weight_observer = "imatrix_mse" if args.use_imatrix else "mse"
    weights_args_4 = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.CHANNEL,
        symmetric=True,
        dynamic=False,
        observer=weight_observer,
        scale_dtype=scale_dtype,
    )
    weights_args_8 = QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.CHANNEL,
        symmetric=True,
        dynamic=False,
        observer=weight_observer,
        scale_dtype=scale_dtype,
    )
    activation_args = QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.TOKEN,
        symmetric=True,
        dynamic=True,
        observer=None,
        scale_dtype=torch.float32,
    )
    routed_expert_targets = [
        r"re:.*\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$",
    ]
    shared_expert_target = (
        r"re:.*\.mlp\.shared_experts(?:\..+)?\.(gate_proj|up_proj|down_proj)$"
    )
    if args.shared_experts_bits == 4:
        routed_expert_targets.append(shared_expert_target)
    other_targets = [
        r"re:.*\.self_attn\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)$",
        r"re:.*\.mlp\.(gate_proj|up_proj|down_proj)$",
    ]
    if args.shared_experts_bits == 8:
        other_targets.append(shared_expert_target)
    schemes = {
        "experts_w4a8": QuantizationScheme(
            targets=routed_expert_targets,
            weights=weights_args_4,
            input_activations=activation_args,
        ),
        "other_w8a8": QuantizationScheme(
            targets=other_targets,
            weights=weights_args_8,
            input_activations=activation_args,
        ),
    }

    modifier_type = GPTQModifier if args.use_gptq_quantization else QuantizationModifier
    recipe = [modifier_type(config_groups=schemes, ignore=ignores)]

    text_config = config.get_text_config()
    mtp_prefix = f"model.language_model.layers.{text_config.num_hidden_layers}."
    has_mtp = getattr(text_config, "num_nextn_predict_layers", 0) and any(
        name.startswith(mtp_prefix) for name in WeightMap.from_checkpoint(args.model_id)
    )

    def model_factory(model_config):
        # GLM5 Next is registered as a vision-language model in Transformers;
        # AutoModelForCausalLM does not know this configuration class.
        model = AutoModelForImageTextToText.from_config(model_config)
        if has_mtp:
            attach_mtp_layer(model)
        prepare_streaming_moe(model)
        return model

    with ImatrixFallbackStats():
        streaming_oneshot(
            model=args.model_id,
            model_config=config,
            model_factory=model_factory,
            dataset=calibration_dataloader,
            tokenizer=tokenizer,
            recipe=recipe,
            output_dir=args.output_dir,
            work_dir=args.work_dir,
            num_calibration_samples=args.num_calibration_samples,
            max_seq_length=args.max_sequence_length,
            batch_size=args.batch_size,
            seed=args.seed,
            device=args.device,
            moe_calibrate_all_experts=args.moe_calibrate_all_experts,
            expert_parallel_devices=args.expert_parallel_devices,
            expert_parallel_token_budget=args.expert_parallel_token_budget,
            checkpoint_progress=args.checkpoint_progress,
            async_save=args.async_save,
            propagate_error=args.propagate_error,
            overwrite_output=args.overwrite_output,
            pack_to_int8=True,
        )


if __name__ == "__main__":
    main()
