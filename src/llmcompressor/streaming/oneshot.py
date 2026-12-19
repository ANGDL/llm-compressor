"""Public orchestration entry point for the three streaming PTQ stages."""

from __future__ import annotations

import resource
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import yaml
from compressed_tensors.quantization import QuantizationScheme
from loguru import logger
from torch import nn

from llmcompressor.recipe import Recipe
from llmcompressor.utils.dev import resolve_execution_device

from ._cleanup import cleanup_successful_work_dir
from .artifacts import fingerprint_checkpoint
from .checkpoint import with_work_directory_lock
from .collect import collect_calibration_statistics
from .execution import (
    fingerprint_streaming_value,
    fingerprint_streaming_values,
    freeze_calibration_inputs,
    streaming_configuration,
)
from .finalize import finalize_streaming_checkpoint, validate_published_output
from .materialization import (
    CastWeightMaterializer,
    StreamingDTypePolicy,
    WeightMaterializer,
)
from .output import build_quantization_config
from .quantize import _scheme_fingerprint, quantize_streaming
from .statistics import CandidateStatisticsCache

__all__ = ["streaming_oneshot"]


def _serialize_recipe(recipe: Any) -> str:
    if isinstance(recipe, Mapping):
        return yaml.safe_dump(
            dict(recipe), allow_unicode=True, sort_keys=False, width=88
        )
    return Recipe.create_instance(recipe).yaml()


def _directory_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def _resource_summary(device: torch.device, path: Path) -> str:
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gpu_peak = (
        torch.get_device_module(device).max_memory_allocated(device)
        if device.type == "cuda"
        else 0
    )
    return (
        f"rss_peak_mib={rss_kib / 1024:.1f}, "
        f"gpu_peak_mib={gpu_peak / (1024**2):.1f}, "
        f"disk_mib={_directory_bytes(path) / (1024**2):.1f}"
    )


@with_work_directory_lock
def _streaming_oneshot_from_boundaries(
    *,
    model_factory: Callable[..., nn.Module],
    checkpoint: str | Path,
    output_dir: str | Path,
    work_dir: str | Path,
    calibration_batches: Iterable[Any] | Callable[[], Iterable[Any]],
    targets: Sequence[str],
    recipe: Mapping[str, Any] | Sequence[Any],
    dataset_fingerprint: str,
    schemes: Mapping[str, QuantizationScheme],
    model_args: Sequence[Any] = (),
    model_kwargs: Mapping[str, Any] | None = None,
    execution_model: nn.Module | None = None,
    materializer: WeightMaterializer | None = None,
    target_module_selector: Callable[[nn.Module, str], Mapping[str, nn.Module]]
    | None = None,
    forward_target: Callable[[nn.Module, Any], Any] | None = None,
    algorithms: Sequence[str] = ("gptq", "imatrix"),
    use_gptq: bool = True,
    device: torch.device | str | None = None,
    target_dtype: torch.dtype = torch.bfloat16,
    dtype_policy: StreamingDTypePolicy | None = None,
    blocksize: int = 128,
    dampening_frac: float = 0.01,
    num_samples: int | None = None,
    max_seq_length: int | None = None,
    seed: int | None = None,
    validate_config: bool = True,
    pack_to_int8: bool = True,
    statistics_cache: CandidateStatisticsCache | None = None,
    candidate_config: Any | None = None,
    prefix_fingerprint: str = "",
    overwrite_output: bool = False,
) -> Path:
    """Run collect, quantize, and finalize with resumable intermediates."""
    work = Path(work_dir).expanduser()
    output = Path(output_dir).expanduser()
    resolved_work = work.resolve()
    resolved_output = output.resolve()
    resolved_checkpoint = Path(checkpoint).expanduser().resolve()
    if resolved_work.is_relative_to(resolved_output) or resolved_output.is_relative_to(
        resolved_work
    ):
        raise ValueError("work_dir and output_dir must use separate directories")
    if resolved_work.is_relative_to(
        resolved_checkpoint
    ) or resolved_checkpoint.is_relative_to(resolved_work):
        raise ValueError("work_dir and checkpoint must use separate directories")
    if statistics_cache is not None:
        cache_root = statistics_cache.root.resolve()
        if (
            cache_root.is_relative_to(resolved_work)
            or resolved_work.is_relative_to(cache_root)
            or cache_root.is_relative_to(resolved_output)
        ):
            raise ValueError("Statistics cache must be separate from work/output")
    artifact_dir = work / "artifacts"
    staging_dir = work / "staging"
    device = torch.device(device)
    dtype_policy = dtype_policy or StreamingDTypePolicy.for_quantized_modules(
        target_dtype, schemes
    )
    if resolved_output.is_relative_to(
        resolved_checkpoint
    ) or resolved_checkpoint.is_relative_to(resolved_output):
        raise ValueError("output_dir and checkpoint must use separate directories")
    reuse = (output / "FINALIZED").is_file() and not overwrite_output
    if output.exists() and any(output.iterdir()) and not (overwrite_output or reuse):
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    materializer = materializer or CastWeightMaterializer()
    batches = (
        calibration_batches() if callable(calibration_batches) else calibration_batches
    )
    if reuse:
        inputs = fingerprint_streaming_values(enumerate(batches))
    else:
        # Use the snapshot as boundary zero so one-shot iterators are read once.
        calibration_batches = freeze_calibration_inputs(
            batches, work / "inputs", traced=False
        )
        inputs = calibration_batches.fingerprint

    def callable_name(fn):
        if fn is None:
            return None
        return (
            getattr(fn, "__module__", type(fn).__module__),
            getattr(fn, "__qualname__", type(fn).__qualname__),
        )

    request_fingerprint = fingerprint_streaming_value(
        {
            "source": fingerprint_checkpoint(checkpoint).content_fingerprint,
            "dataset": (dataset_fingerprint, inputs, num_samples, max_seq_length, seed),
            "recipe": recipe,
            "targets": tuple(targets),
            "algorithms": sorted(algorithms),
            "scheme": _scheme_fingerprint(
                schemes,
                use_gptq=use_gptq,
                blocksize=blocksize,
                dampening_frac=dampening_frac,
                pack_to_int8=pack_to_int8,
            ),
            "materializer": materializer.manifest_info(
                target_dtype=target_dtype, dtype_policy=dtype_policy
            ),
            "factory": callable_name(model_factory),
            "model": streaming_configuration((model_args, model_kwargs)),
            "selector": callable_name(target_module_selector),
            "forward": callable_name(forward_target),
            "candidate": candidate_config,
            "prefix": prefix_fingerprint,
        }
    )
    if reuse:
        validate_published_output(output, request_fingerprint)
        return output

    if device.type == "cuda":
        torch.get_device_module(device).reset_peak_memory_stats(device)
    started = time.monotonic()
    logger.info(f"streaming collect: starting {len(targets)} sequential targets")
    collect_calibration_statistics(
        model_factory=model_factory,
        checkpoint=str(checkpoint),
        artifact_dir=str(artifact_dir),
        calibration_batches=calibration_batches,
        boundary_store=calibration_batches.store,
        targets=targets,
        recipe=recipe,
        dataset_fingerprint=dataset_fingerprint,
        model_args=model_args,
        model_kwargs=model_kwargs,
        execution_model=execution_model,
        materializer=materializer,
        dtype_policy=dtype_policy,
        target_module_selector=target_module_selector,
        forward_target=forward_target,
        algorithms=algorithms,
        device=device,
        target_dtype=target_dtype,
        num_samples=num_samples,
        max_seq_length=max_seq_length,
        seed=seed,
        statistics_cache=statistics_cache,
        candidate_config=candidate_config,
        prefix_fingerprint=prefix_fingerprint,
    )
    logger.info(
        f"streaming collect: completed in {time.monotonic() - started:.2f}s; "
        f"{_resource_summary(device, artifact_dir)}"
    )

    started = time.monotonic()
    logger.info("streaming quantize: starting output staging shards")
    quantize_streaming(
        checkpoint=checkpoint,
        artifact_dir=artifact_dir,
        staging_dir=staging_dir,
        schemes=schemes,
        use_gptq=use_gptq,
        materializer=materializer,
        dtype_policy=dtype_policy,
        device=device,
        target_dtype=target_dtype,
        blocksize=blocksize,
        dampening_frac=dampening_frac,
        pack_to_int8=pack_to_int8,
    )
    logger.info(
        f"streaming quantize: completed in {time.monotonic() - started:.2f}s; "
        f"{_resource_summary(device, staging_dir)}"
    )

    qconfig = build_quantization_config(schemes)
    started = time.monotonic()
    logger.info("streaming finalize: publishing checkpoint")
    result = finalize_streaming_checkpoint(
        checkpoint=checkpoint,
        artifact_dir=artifact_dir,
        staging_dir=staging_dir,
        output_dir=output,
        quantization_config=qconfig,
        materializer=materializer,
        validate_config=validate_config,
        recipe_yaml=_serialize_recipe(recipe),
        request_fingerprint=request_fingerprint,
        overwrite_output=overwrite_output,
    )
    logger.info(
        f"streaming finalize: completed in {time.monotonic() - started:.2f}s; "
        f"{_resource_summary(device, result)}"
    )
    cleanup_successful_work_dir(work)
    return result


def streaming_oneshot(
    *,
    model: str | Path | None = None,
    model_config: Any = None,
    dataset: Any = None,
    recipe: Any = None,
    output_dir: str | Path,
    work_dir: str | Path | None = None,
    num_calibration_samples: int = 512,
    max_seq_length: int | None = None,
    batch_size: int = 1,
    shuffle_calibration_samples: bool = True,
    moe_calibrate_all_experts: bool = True,
    splits: str | None = None,
    preprocessing_func: Callable[[Any], Any] | None = None,
    tokenizer: Any = None,
    dataset_fingerprint: str | None = None,
    device: torch.device | str | None = None,
    target_dtype: torch.dtype = torch.bfloat16,
    dtype_policy: StreamingDTypePolicy | None = None,
    # Advanced boundary-mode arguments. These keep the low-level API available
    # for model adapters while normal callers use ``model`` and ``dataset``.
    model_factory: Callable[..., nn.Module] | None = None,
    checkpoint: str | Path | None = None,
    calibration_batches: Iterable[Any] | Callable[[], Iterable[Any]] | None = None,
    targets: Sequence[str] | None = None,
    schemes: Mapping[str, QuantizationScheme] | None = None,
    model_args: Sequence[Any] = (),
    model_kwargs: Mapping[str, Any] | None = None,
    materializer: WeightMaterializer | None = None,
    target_module_selector: Callable[[nn.Module, str], Mapping[str, nn.Module]]
    | None = None,
    forward_target: Callable[[nn.Module, Any], Any] | None = None,
    algorithms: Sequence[str] = ("gptq", "imatrix"),
    use_gptq: bool = True,
    blocksize: int = 128,
    dampening_frac: float = 0.01,
    seed: int | None = None,
    validate_config: bool = True,
    checkpoint_progress: bool = False,
    overwrite_output: bool = False,
    async_save: bool | None = None,
    pack_to_int8: bool = True,
    finalize_only: bool = False,
    sequential_targets: Sequence[str] | str | None = None,
    sequential_targets_per_subgraph: int = 1,
    expert_parallel_devices: Sequence[torch.device | str] | None = None,
    expert_parallel_token_budget: str | int = "auto",
    propagate_error: bool | None = None,
    statistics_cache: CandidateStatisticsCache | None = None,
    candidate_config: Any | None = None,
    prefix_fingerprint: str = "",
    processor_identity: Any = None,
) -> Path:
    """Run resumable streaming PTQ.

    Normal callers provide a local Hugging Face ``model``, a calibration
    ``dataset``, and a standard quantization recipe. The sequential tracer derives
    model-prefix and decoder-target boundaries without loading the full model.
    Advanced callers may instead supply explicit boundary-mode arguments.

    By default, INT4 weights using the ``int-quantized`` W4A8 layout are packed
    two values per INT8 immediately before checkpoint I/O. Set
    ``pack_to_int8=False`` to retain the legacy unpacked layout.

    Normal pretrained expert-parallel runs default to ``async_save=True``.
    Set ``async_save=False`` to write shards synchronously.

    GPTQ pretrained runs with expert collections automatically use the same
    fine-grained ``Linear`` target policy as
    ``oneshot(..., pipeline="sequential", sequential_targets="Linear")`` unless
    ``sequential_targets`` is supplied. This lets GPTQ release each module's
    Hessian at its sequential boundary, which is required for large MoE layers.
    ``sequential_targets_per_subgraph`` controls how many consecutive traced
    targets share one streaming lifecycle; automatic GPTQ MoE runs use up to eight
    expert owners per device.

    ``expert_parallel_devices`` enables single-process expert parallelism on an
    explicit ordered list of CUDA devices. The first device must match ``device``.
    Routed expert weights and Hessians stay on their owner device; attention,
    routing and shared model state use the first device. The initial adapter
    supports one GPTQModifier or QuantizationModifier.

    ``expert_parallel_token_budget`` sets an optional per-owner routed token
    ceiling. ``"auto"`` derives independent capacities from device memory,
    target shapes and modifier workspaces. It does not change ``batch_size``.

    ``propagate_error`` chooses the outputs passed to the next target for a
    single RTN/GPTQ recipe: ``False`` reuses calibration outputs, ``True`` runs
    a second forward after modifier update. ``None`` follows modifier contracts:
    RTN reuses outputs, GPTQ recomputes them, with or without expert parallelism.
    RTN explicit ``True`` is downgraded to ``False`` with a warning because RTN
    compresses weights after the propagation pass. Propagation uses the existing
    streaming execution precision; this option does not add fake-quant QDQ to
    the second pass.

    Reusing a published output requires the same request and replayable
    calibration inputs. Both frontends re-read batches to verify their content.
    Use ``overwrite_output=True`` to intentionally replace an old publication.

    Set ``finalize_only=True`` to validate and publish completed direct-writer
    shards after a previous normal-mode run failed during finalization.

    After successful publication, temporary artifacts are removed in every mode,
    including checkpoint-progress mode. Failed runs retain their work directory
    for recovery. Unrelated files in an explicit work directory are preserved.
    """
    device = resolve_execution_device(device)
    if work_dir is None:
        output = Path(output_dir).expanduser()
        work_dir = output.with_name(f"{output.name}.streaming-work")
    if model is not None:
        if (
            statistics_cache is not None
            or candidate_config is not None
            or prefix_fingerprint
        ):
            raise ValueError(
                "Candidate statistics reuse requires explicit fixed boundaries; "
                "use evaluate_streaming_candidates or boundary-mode streaming_oneshot"
            )
        if checkpoint is not None or calibration_batches is not None:
            raise ValueError(
                "Pass either model/dataset or checkpoint/calibration_batches, not both"
            )
        from .pretrained import streaming_oneshot_from_pretrained

        return streaming_oneshot_from_pretrained(
            model=model,
            model_config=model_config,
            model_factory=model_factory,
            dataset=dataset,
            recipe=recipe,
            output_dir=output_dir,
            work_dir=work_dir,
            num_calibration_samples=num_calibration_samples,
            max_seq_length=max_seq_length,
            batch_size=batch_size,
            shuffle_calibration_samples=shuffle_calibration_samples,
            moe_calibrate_all_experts=moe_calibrate_all_experts,
            splits=splits,
            preprocessing_func=preprocessing_func,
            tokenizer=tokenizer,
            dataset_fingerprint=dataset_fingerprint,
            device=device,
            target_dtype=target_dtype,
            dtype_policy=dtype_policy,
            materializer=materializer,
            blocksize=blocksize,
            dampening_frac=dampening_frac,
            seed=seed,
            validate_config=validate_config,
            checkpoint_progress=checkpoint_progress,
            overwrite_output=overwrite_output,
            async_save=async_save,
            pack_to_int8=pack_to_int8,
            finalize_only=finalize_only,
            sequential_targets=sequential_targets,
            sequential_targets_per_subgraph=sequential_targets_per_subgraph,
            expert_parallel_devices=expert_parallel_devices,
            expert_parallel_token_budget=expert_parallel_token_budget,
            propagate_error=propagate_error,
            processor_identity=processor_identity,
        )

    if async_save:
        raise ValueError("async_save currently requires pretrained mode")
    if propagate_error is not None:
        raise ValueError("propagate_error currently requires pretrained mode")
    if expert_parallel_devices is not None:
        raise ValueError("expert_parallel_devices currently requires pretrained mode")
    if expert_parallel_token_budget != "auto":
        raise ValueError("expert_parallel_token_budget requires expert parallel mode")
    if finalize_only:
        raise ValueError("finalize_only currently requires pretrained mode")
    if sequential_targets is not None:
        raise ValueError("sequential_targets currently requires pretrained mode")
    if sequential_targets_per_subgraph != 1:
        raise ValueError(
            "sequential_targets_per_subgraph currently requires pretrained mode"
        )
    if processor_identity is not None:
        raise ValueError(
            "Boundary mode records processor identity in candidate_config; "
            "processor_identity requires pretrained mode"
        )

    required = {
        "model_factory": model_factory,
        "checkpoint": checkpoint,
        "calibration_batches": calibration_batches,
        "targets": targets,
        "dataset_fingerprint": dataset_fingerprint,
        "schemes": schemes,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise TypeError(
            "Boundary mode requires explicit arguments: " + ", ".join(missing)
        )
    return _streaming_oneshot_from_boundaries(
        model_factory=model_factory,
        checkpoint=checkpoint,
        output_dir=output_dir,
        work_dir=work_dir,
        overwrite_output=overwrite_output,
        calibration_batches=calibration_batches,
        targets=targets,
        recipe=recipe,
        dataset_fingerprint=dataset_fingerprint,
        schemes=schemes,
        model_args=model_args,
        model_kwargs=model_kwargs,
        materializer=materializer,
        target_module_selector=target_module_selector,
        forward_target=forward_target,
        algorithms=algorithms,
        use_gptq=use_gptq,
        device=device,
        target_dtype=target_dtype,
        dtype_policy=dtype_policy,
        blocksize=blocksize,
        dampening_frac=dampening_frac,
        num_samples=num_calibration_samples,
        max_seq_length=max_seq_length,
        seed=seed,
        validate_config=validate_config,
        pack_to_int8=pack_to_int8,
        statistics_cache=statistics_cache,
        candidate_config=candidate_config,
        prefix_fingerprint=prefix_fingerprint,
    )
