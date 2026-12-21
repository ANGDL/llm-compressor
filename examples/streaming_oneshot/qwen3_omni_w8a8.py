"""Calibrate Qwen3-Omni with images, text, or paired image and text sources."""

import argparse
from itertools import islice, zip_longest

from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import AutoProcessor, Qwen3OmniMoeForConditionalGeneration

from llmcompressor.datasets import format_calibration_text, load_calibration_source
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.streaming import fingerprint_json, streaming_oneshot
from llmcompressor.utils import ImatrixFallbackStats


class Qwen3OmniCalibrationModel(Qwen3OmniMoeForConditionalGeneration):
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        pixel_values=None,
        image_grid_thw=None,
    ):
        return self.thinker(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            use_cache=False,
        )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--dataset-id",
        nargs="+",
        default=["lmms-lab/flickr30k"],
        help=(
            "Hugging Face datasets or local JSON/JSONL files. When both images "
            "and text-only rows are present, pair them in one conversation."
        ),
    )
    parser.add_argument(
        "--dataset-split",
        nargs="+",
        default=["test"],
        help="One split for all sources or one per source. JSON files use train.",
    )
    parser.add_argument(
        "--num-calibration-samples",
        type=int,
        default=512,
        help="Maximum number of conversations. A paired conversation counts once.",
    )
    parser.add_argument("--max-sequence-length", type=int, default=2048)
    parser.add_argument(
        "--moe-calibrate-all-experts",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="calibrate all MoE experts instead of only routed experts",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="image samples require 1, text-only sources can use larger batches",
    )
    args = parser.parse_args()
    if min(args.batch_size, args.num_calibration_samples, args.max_sequence_length) < 1:
        parser.error(
            "batch size, calibration samples and sequence length must be positive"
        )
    if len(args.dataset_split) == 1:
        args.dataset_split *= len(args.dataset_id)
    elif len(args.dataset_split) != len(args.dataset_id):
        parser.error("--dataset-split expects one split or one per dataset")
    return args


def _images(row):
    images = row.get("image")
    if images is None:
        images = row.get("images")
    if images is None:
        return []
    return images if isinstance(images, list) else [images]


def _caption(row):
    caption = row.get("caption")
    return " ".join(caption) if isinstance(caption, list) else caption


def _conversation(row, images, companion):
    caption = _caption(row)
    if caption is None and row.get("messages") is not None:
        messages = row["messages"]
    else:
        text = caption if caption is not None else row.get("text")
        if text is None:
            raise ValueError("Calibration rows require caption, messages or text")
        if not images:
            return text
        prompt = "What does this image show?" if caption is not None else text
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"} for _ in images]
                + [{"type": "text", "text": prompt}],
            },
        ]
        if caption is not None:
            messages.append({"role": "assistant", "content": caption})

    if companion is not None:
        if companion.get("caption") is not None:
            companion = {"text": _caption(companion)}
        extra = format_calibration_text(companion)
        # A chat template can only accept system instructions at the start.
        messages = (
            [turn for turn in extra if turn["role"] == "system"]
            + messages
            + [turn for turn in extra if turn["role"] != "system"]
        )
    return messages


def _encode(processor, row, companion, max_length):
    images = _images(row)
    prompt = _conversation(row, images, companion)
    if not isinstance(prompt, str):
        prompt = processor.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=False
        )
    inputs = processor(
        text=prompt,
        images=images or None,
        padding=False,
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    # Only pass fields accepted by Qwen3OmniCalibrationModel.forward. The
    # processor already batches input_ids and flattens patches across images.
    keys = ["input_ids", "attention_mask"]
    if images:
        keys.extend(["pixel_values", "image_grid_thw"])
    return {key: inputs[key] for key in keys}


def _sample_refs(groups, limit):
    # Alternate sources within each modality, skipping exhausted sources.
    refs = (ref for group in zip_longest(*groups) for ref in group if ref is not None)
    return list(islice(refs, limit))


def calibration_loader(parts, processor, *, samples, batch_size, max_length):
    # Keep indices so decoded images and pixel tensors only live for one batch.
    vision, text = [], []
    for source, part in enumerate(parts):
        image_rows, text_rows = [], []
        image_columns = [key for key in ("image", "images") if key in part.column_names]
        if image_columns:
            # Check nullable image fields without decoding the images twice.
            columns = part.select_columns(image_columns).with_format("arrow")
            rows = (
                row
                for batch in columns.iter(batch_size=16)
                for row in batch.to_pylist()
            )
            for index, row in enumerate(rows):
                (image_rows if _images(row) else text_rows).append((source, index))
        else:
            text_rows = [(source, index) for index in range(len(part))]
        vision.append(image_rows)
        text.append(text_rows)

    images = _sample_refs(vision, samples)
    texts = _sample_refs(text, samples)
    if images and batch_size != 1:
        raise ValueError("Image calibration requires --batch-size 1")

    def get_row(refs, index):
        source, row = refs[index % len(refs)]
        return parts[source][row]

    def collate(indices):
        inputs = []
        for index in indices:
            row = get_row(images or texts, index)
            companion = get_row(texts, index) if images and texts else None
            inputs.append(_encode(processor, row, companion, max_length))
        if len(inputs) == 1:
            return inputs[0]
        pad_id = processor.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = processor.tokenizer.eos_token_id
        return {
            key: pad_sequence(
                [sample[key][0] for sample in inputs],
                batch_first=True,
                padding_value=pad,
            )
            for key, pad in (("input_ids", pad_id), ("attention_mask", 0))
        }

    count = max(len(images), len(texts))
    loader = DataLoader(range(count), batch_size=batch_size, collate_fn=collate)
    fingerprint = fingerprint_json(
        {
            "sources": [part._fingerprint for part in parts],
            "images": images,
            "texts": texts,
            "max_length": max_length,
            "batch_size": batch_size,
        }
    )
    return loader, fingerprint


def main():
    args = parse_args()
    parts = []
    for source, split in zip(args.dataset_id, args.dataset_split):
        part = load_calibration_source(source, split, args.num_calibration_samples)
        if not len(part):
            raise ValueError(f"No samples loaded from {source!r}")
        parts.append(part.shuffle(seed=42))

    processor = AutoProcessor.from_pretrained(args.model_id)
    loader, fingerprint = calibration_loader(
        parts,
        processor,
        samples=args.num_calibration_samples,
        batch_size=args.batch_size,
        max_length=args.max_sequence_length,
    )
    recipe = [
        QuantizationModifier(
            scheme="W8A8",
            targets="Linear",
            ignore=[
                r"re:.*lm_head$",
                r"re:.*visual.*",
                r"re:.*code2wav.*",
                r"re:.*audio_tower.*",
                r"re:.*mlp\.gate$",
            ],
            weight_observer="imatrix_mse",
        ),
    ]
    with ImatrixFallbackStats():
        result = streaming_oneshot(
            model=args.model_id,
            model_factory=Qwen3OmniCalibrationModel,
            tokenizer=processor,
            dataset=loader,
            dataset_fingerprint=fingerprint,
            recipe=recipe,
            batch_size=args.batch_size,
            max_seq_length=args.max_sequence_length,
            num_calibration_samples=len(loader.dataset),
            shuffle_calibration_samples=False,
            moe_calibrate_all_experts=args.moe_calibrate_all_experts,
            overwrite_output=True,
            output_dir=args.output_dir,
        )
        processor.save_pretrained(result)
        print(f"Saved Qwen3-Omni W8A8 model and processor to {result}")


if __name__ == "__main__":
    main()
