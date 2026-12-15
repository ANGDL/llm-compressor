"""GPTQ resource and coalesced-call compatibility owned by streaming."""

from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import wraps
from time import perf_counter

import torch
from compressed_tensors.offload.dist_utils import is_source_process as is_src
from compressed_tensors.utils import get_execution_device
from loguru import logger

from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.gptq.helpers import (
    GPTQ_PRECISION,
    available_batch_bytes,
    batch_key,
    predict_batch_size,
    quantization_batch_peak_bytes,
    quantization_peak_bytes,
)
from llmcompressor.modifiers.quantization.calibration import (
    observe,
    update_qparams,
)
from llmcompressor.observers import ACTIVATION_OBS

from .calibration import calibration_sample_count
from .numerics import native_gptq_factorization
from .quantization_adapter import QuantizationWindowAdapter

_MAX_AUTO_STACK_BYTES = 2 * 2**30


def _auto_batch_cap(modules, block_size, device, available_bytes=None):
    """Bound both FP32 stacks before GPTQ consumes any per-module statistics."""
    live_bytes = available_batch_bytes(device)
    if live_bytes is not None:
        available_bytes = (
            live_bytes if available_bytes is None else min(live_bytes, available_bytes)
        )
    predicted = predict_batch_size(modules, "auto", block_size, available_bytes)
    weight_bytes = (
        max(module.weight.numel() for module in modules) * GPTQ_PRECISION.itemsize
    )
    columns = max(module.weight.shape[1] for module in modules)
    hessian_bytes = columns**2 * GPTQ_PRECISION.itemsize
    stack_limit = max(1, _MAX_AUTO_STACK_BYTES // max(weight_bytes, hessian_bytes, 1))
    cap = min(predicted, stack_limit)
    logger.info(
        f"GPTQ | auto batch | device={device} | predicted={predicted} | "
        f"batch_cap={cap} | budget_bytes={available_bytes} | "
        f"weight_stack_max_gib={weight_bytes * cap / 2**30:.3f} | "
        f"hessian_stack_max_gib={hessian_bytes * cap / 2**30:.3f}"
    )
    return cap, available_bytes


@contextmanager
def _override_method(modifier, name, method):
    """Restore the original instance or class method when streaming exits."""
    had_override = name in vars(modifier)
    previous = vars(modifier).get(name)
    object.__setattr__(modifier, name, method)
    try:
        yield
    finally:
        if had_override:
            object.__setattr__(modifier, name, previous)
        else:
            object.__delattr__(modifier, name)


@dataclass
class GPTQStreamingMemoryAdapter(QuantizationWindowAdapter):
    modifier: GPTQModifier
    _owner_update_baseline: int | None = field(default=None, init=False, repr=False)
    _owner_update_count: int = field(default=0, init=False, repr=False)

    def estimate_update_memory(self, modules: Sequence[torch.nn.Module]) -> int:
        """Bound compression scratch before admission.

        ``"auto"`` is sized from live device memory at update time, so the
        admission estimate only requires one module to fit. Explicit integer
        caps retain their configured bound.
        """
        batches = {}
        for module in modules:
            if not self.modifier._is_calibrated(module):
                continue
            key = batch_key(module)
            batches.setdefault(key if key is not None else id(module), []).append(
                module
            )
        scratch = 0
        for members in batches.values():
            batch_size = (
                1
                if self.modifier.batched_quantization == "auto"
                else min(
                    len(members),
                    self.modifier.batched_quantization or 1,
                )
            )
            scratch = max(
                scratch,
                quantization_batch_peak_bytes(
                    members[0],
                    batch_size,
                    self.modifier.block_size,
                ),
            )
        return scratch

    def estimate_update_work(self, modules: Sequence[torch.nn.Module]) -> float:
        """Estimate owner placement work for GPTQ compression."""
        return float(
            sum(
                quantization_peak_bytes(module, self.modifier.block_size)
                for module in modules
                if self.modifier._is_calibrated(module)
            )
        )

    def estimate_batch_memory(
        self, module: torch.nn.Module, dispatch_tokens: int, phase: str
    ) -> int:
        """Bound FP32 input conversion and the temporary Hessian product."""
        if phase != "calibration" or not self.modifier._is_calibrated(module):
            return 0
        columns = module.weight.shape[1]
        return (2 * dispatch_tokens * columns + columns * columns) * (
            GPTQ_PRECISION.itemsize
        )

    def update_owner(
        self,
        owner: torch.device,
        modules: Sequence[torch.nn.Module],
        *,
        available_bytes: int | None = None,
    ) -> None:
        """Observe and compress only the Hessians owned by one EP device."""

        modules = [module for module in modules if self.modifier._is_calibrated(module)]
        if not modules:
            return
        started = perf_counter()
        observe(modules, base_name="weight")
        observed = perf_counter()
        self.modifier.sync_obs_act_stats(modules)
        synced = perf_counter()
        update_qparams(
            modules,
            ACTIVATION_OBS,
            only_update_onload=not is_src(),
        )
        qparams = perf_counter()
        batch_size_cap = None
        if self.modifier.batched_quantization == "auto":
            batch_size_cap, available_bytes = _auto_batch_cap(
                modules, self.modifier.block_size, owner, available_bytes
            )
        predicted = perf_counter()
        self.modifier.compress_module_list(
            modules,
            batch_size_cap=batch_size_cap,
        )
        compressed = perf_counter()
        max_weight_bytes = max(
            module.weight.numel() * module.weight.element_size() for module in modules
        )
        max_module_peak_bytes = max(
            quantization_peak_bytes(module, self.modifier.block_size)
            for module in modules
        )
        batch_groups = len(
            {key for module in modules if (key := batch_key(module)) is not None}
        )
        available_text = (
            f"{available_bytes / 2**30:.2f}" if available_bytes is not None else "n/a"
        )
        logger.info(
            f"GPTQ | update timing | device={owner} | modules={len(modules)} | "
            f"groups={batch_groups} | "
            f"batch_cap={batch_size_cap or self.modifier.batched_quantization} | "
            f"batch_budget_gib={available_text} | "
            f"weight_max_gib={max_weight_bytes / 2**30:.3f} | "
            f"module_peak_gib={max_module_peak_bytes / 2**30:.3f} | "
            f"predict_s={predicted - qparams:.2f} | "
            f"observe_s={observed - started:.2f} | sync_s={synced - observed:.2f} | "
            f"qparams_s={qparams - synced:.2f} | "
            f"compress_s={compressed - predicted:.2f} | "
            f"total_s={compressed - started:.2f}"
        )

    def begin_owner_update(self, modules: Sequence[torch.nn.Module]) -> None:
        """Snapshot shared bookkeeping before concurrent compression starts."""

        self._owner_update_baseline = self.modifier._num_compressed_modules
        self._owner_update_count = sum(
            self.modifier._is_calibrated(module) for module in modules
        )

    def finalize_owner_update(self) -> None:
        """Restore deterministic shared compression bookkeeping after the join."""

        if self._owner_update_baseline is None:
            return
        self.modifier._num_compressed_modules = (
            self._owner_update_baseline + self._owner_update_count
        )
        self._owner_update_baseline = None
        self._owner_update_count = 0

    @contextmanager
    def expert_window(self, model, modules):
        """Release GPTQ statistics when the shared observer window closes."""
        try:
            with super().expert_window(model, modules):
                yield
        finally:
            for module in modules:
                self.modifier._hessians.pop(module, None)
                self.modifier._num_samples.pop(module, None)

    @contextmanager
    def calibration_context(self):
        """Scope sample counts and serial auto batching to this streaming session."""
        modifier = self.modifier
        original = modifier.calibrate_module
        original_compress = modifier.compress_module_list

        @wraps(original)
        def calibrate(module, args, output):
            result = original(module, args, output)
            expected = calibration_sample_count(args[0].ndim)
            if expected is not None:
                observed = 1 if args[0].ndim == 2 else args[0].shape[0]
                modifier._num_samples[module].add_(expected - observed)
            return result

        @wraps(original_compress)
        def compress(module_list, *, batch_size_cap=None):
            if batch_size_cap is None and len(module_list) > 1:
                batch_size_cap, _ = _auto_batch_cap(
                    module_list,
                    modifier.block_size,
                    get_execution_device(module_list[0]),
                )
            return original_compress(module_list, batch_size_cap=batch_size_cap)

        with ExitStack() as stack:
            stack.enter_context(
                _override_method(modifier, "calibrate_module", calibrate)
            )
            if modifier.batched_quantization == "auto":
                stack.enter_context(
                    _override_method(modifier, "compress_module_list", compress)
                )
            stack.enter_context(native_gptq_factorization())
            yield
