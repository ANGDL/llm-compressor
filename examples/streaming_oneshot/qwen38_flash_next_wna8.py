"""Stream Qwen3.8-Flash-Next / Qwen4-MoE W8A8 / mixed W4A8 quantization.

The INT8 targets use a fixed set of Qwen3.8-Flash-Next module-name regular
expressions.  The model's special convolution, normalization, embedding, router,
vision, and MTP support layers stay in their native dtype by default. The
``--quantize-ple`` switch quantizes PLE key/value projections through the
calibrated W8A8 path and PLE ngram embeddings with data-free per-row INT8 RTN.
The ``--same-as-klx`` switch also quantizes the shared expert, linear attention,
and full attention projections used by the KLX checkpoint layout.
Use ``--no-quantize-ple`` to disable PLE quantization when either of those
options would otherwise enable it.
The ``--w4a8`` switch keeps every other quantized projection at W8A8 and uses
INT4 per-channel symmetric weights for routed expert projections only.

For a full checkpoint, use the Flickr30k multimodal calibration data and append
the text calibration data with ``--text-dataset-id``.  A local tiny checkpoint
can use only ``calibration_data_deepseek-v4-flash-0731.jsonl``.

Weight quantization uses the project's iMatrix observer with RTN by default.
Pass ``--use-gptq-quantization`` to use GPTQ with the same target selection.
Routed experts can be distributed across multiple CUDA devices with
``--expert-parallel-devices``.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from typing import Any

import torch
from compressed_tensors.quantization import preset_name_to_scheme
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoProcessor, AutoTokenizer

from llmcompressor.datasets import (
    build_calibration_messages,
    load_calibration_datasets,
)
from llmcompressor.modeling.qwen4 import (
    Qwen4FusedExpertMaterializer,
    create_qwen4_model,
    quantize_ple_embeddings,
    qwen4_mixed_w4a8_schemes,
    qwen4_quantization_ignores,
    restore_tokenizer_files,
    update_ple_embedding_dtype,
    update_w4a8_runtime_config,
    validate_qwen4_config,
    verify_mtp_preserved,
    verify_ple_quantized,
)
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.streaming import streaming_oneshot
from llmcompressor.utils import ImatrixFallbackStats


def _preprocess_calibration(
    example: dict[str, Any],
    index: int,
    *,
    processor: Any,
    text_examples: list[dict[str, Any]],
    max_sequence_length: int,
) -> dict[str, Any]:
    text_example = text_examples[index % len(text_examples)] if text_examples else None
    messages = build_calibration_messages(
        example,
        text_example,
        image_format="image",
    )
    if example.get("image") is not None:
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        try:
            from qwen_vl_utils import process_vision_info

            image_inputs, video_inputs = process_vision_info(messages)
        except ImportError:
            image_inputs = [messages[0]["content"][0]["image"]]
            video_inputs = None
        return dict(
            processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=False,
                max_length=max_sequence_length,
                truncation=True,
            )
        )

    text = processor.apply_chat_template(messages, tokenize=False)
    return dict(
        processor(
            text=text,
            padding=False,
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=False,
        )
    )


def _data_collator(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    if len(batch) != 1:
        raise ValueError("Qwen3.8-Flash-Next calibration requires batch_size=1")
    collated = {}
    for key, value in batch[0].items():
        if value is None:
            continue
        tensor = torch.as_tensor(value)
        if key == "pixel_values":
            tensor = tensor.to(torch.bfloat16).squeeze(0)
        if key in {"input_ids", "attention_mask"} and tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        collated[key] = tensor
    return collated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--dataset-id", nargs="*", default=[])
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--text-dataset-id", nargs="*", default=[])
    parser.add_argument("--text-dataset-split", default="train")
    parser.add_argument("--num-calibration-samples", type=int, default=128)
    parser.add_argument(
        "--text-calibration-samples",
        type=int,
        default=None,
        help=(
            "Text rows to cycle through multimodal samples. Defaults to the "
            "primary sample count when --text-dataset-id is provided."
        ),
    )
    parser.add_argument("--max-sequence-length", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite-output", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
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
        "--checkpoint-progress",
        action="store_true",
        help="Publish target shards incrementally for resumable runs.",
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
        "--moe-calibrate-all-experts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Collect calibration statistics for every routed expert.",
    )
    parser.add_argument(
        "--quantize-ple",
        action="store_true",
        help="quantize PLE key/value projections and data-free ngram embeddings",
    )
    parser.add_argument(
        "--same-as-klx",
        action="store_true",
        help=(
            "quantize the KLX-aligned shared expert, attention projections, "
            "and PLE tensors"
        ),
    )
    parser.add_argument(
        "--no-quantize-ple",
        action="store_true",
        help="disable PLE quantization even when another option enables it",
    )
    parser.add_argument(
        "--w4a8",
        action="store_true",
        help=(
            "quantize routed experts with INT4 per-channel symmetric weights; "
            "all other quantized projections remain W8A8"
        ),
    )
    parser.add_argument(
        "--ple-embedding-device",
        choices=("gpu", "cpu"),
        default="gpu",
        help="place PLE ngram embeddings on GPU or use CPU shard lookup",
    )
    args = parser.parse_args()
    if args.num_calibration_samples < 1 or args.max_sequence_length < 1:
        parser.error("calibration samples and sequence length must be positive")
    if args.text_calibration_samples is not None and args.text_calibration_samples < 0:
        parser.error("--text-calibration-samples must be non-negative")
    if not args.dataset_id and not args.text_dataset_id:
        parser.error("provide --dataset-id and/or --text-dataset-id")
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

    source_config = AutoConfig.from_pretrained(args.model_id, local_files_only=True)
    validate_qwen4_config(source_config)
    if args.dataset_id:
        processor = AutoProcessor.from_pretrained(
            args.model_id, local_files_only=True, trust_remote_code=True
        )
    else:
        processor = AutoTokenizer.from_pretrained(
            args.model_id, local_files_only=True, trust_remote_code=True
        )
    primary_sources = args.dataset_id or args.text_dataset_id
    text_sources = args.text_dataset_id if args.dataset_id else None
    text_samples = (
        0
        if not text_sources
        else (
            args.text_calibration_samples
            if args.text_calibration_samples is not None
            else args.num_calibration_samples
        )
    )
    calibration_dataset, text_examples = load_calibration_datasets(
        primary_sources,
        args.dataset_split if args.dataset_id else args.text_dataset_split,
        text_sources,
        args.text_dataset_split,
        args.num_calibration_samples,
        text_samples,
        seed=args.seed,
    )
    dataset = calibration_dataset.map(
        partial(
            _preprocess_calibration,
            processor=processor,
            text_examples=text_examples,
            max_sequence_length=args.max_sequence_length,
        ),
        with_indices=True,
        remove_columns=calibration_dataset.column_names,
    )
    calibration_dataloader = DataLoader(
        dataset, batch_size=1, collate_fn=_data_collator
    )

    quantize_ple = (args.quantize_ple or args.same_as_klx) and not args.no_quantize_ple
    cpu_ple_embeddings = quantize_ple and args.ple_embedding_device == "cpu"
    ignores = qwen4_quantization_ignores(args.same_as_klx, quantize_ple)
    if args.w4a8:
        config_groups = qwen4_mixed_w4a8_schemes(args.same_as_klx, quantize_ple)
    else:
        scheme = preset_name_to_scheme("W8A8", ["Linear"])
        scheme.weights.observer = "imatrix_mse"
        scheme.weights.scale_dtype = torch.float32
        config_groups = {"group_0": scheme}
    modifier_type = GPTQModifier if args.use_gptq_quantization else QuantizationModifier
    recipe = [modifier_type(config_groups=config_groups, ignore=ignores)]

    with ImatrixFallbackStats():
        output = streaming_oneshot(
            model=args.model_id,
            model_config=source_config,
            model_factory=partial(
                create_qwen4_model,
                checkpoint=args.model_id,
                cpu_ple_embeddings=cpu_ple_embeddings,
            ),
            tokenizer=processor,
            dataset=calibration_dataloader,
            recipe=recipe,
            output_dir=args.output_dir,
            work_dir=args.work_dir,
            num_calibration_samples=args.num_calibration_samples,
            max_seq_length=args.max_sequence_length,
            batch_size=1,
            shuffle_calibration_samples=False,
            seed=args.seed,
            moe_calibrate_all_experts=args.moe_calibrate_all_experts,
            device=args.device,
            expert_parallel_devices=args.expert_parallel_devices,
            expert_parallel_token_budget=args.expert_parallel_token_budget,
            materializer=Qwen4FusedExpertMaterializer(
                skip_ple_embeddings=cpu_ple_embeddings
            ),
            checkpoint_progress=args.checkpoint_progress,
            async_save=args.async_save,
            propagate_error=args.propagate_error,
            overwrite_output=args.overwrite_output,
            pack_to_int8=args.w4a8,
        )
    processor.save_pretrained(output)
    restore_tokenizer_files(args.model_id, Path(output))
    if quantize_ple:
        quantize_ple_embeddings(args.model_id, Path(output))
        verify_ple_quantized(Path(output))
    update_ple_embedding_dtype(Path(output), quantize_ple)
    update_w4a8_runtime_config(Path(output), args.w4a8)
    verify_mtp_preserved(args.model_id, Path(output))
    precision = "W4A8" if args.w4a8 else "W8A8"
    algorithm = "GPTQ" if args.use_gptq_quantization else "RTN"
    print(f"saved {precision} {algorithm} checkpoint to {output}")


if __name__ == "__main__":
    main()
