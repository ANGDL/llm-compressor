"""Checked asynchronous D2H copies for CUDA-compatible XPU runtimes."""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from llmcompressor.logger import logger

_D2H_RETRY_CHUNK_BYTES = 256 * 2**20
_RETRYABLE_SUBMISSION_ERRORS = (1, 999)


class _D2HCopyError(RuntimeError):
    def __init__(self, status: int, message: str, *, retryable: bool = True):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class _CudaErrorState:
    def __init__(
        self,
        get_error: Callable[[], int],
        describe: Callable[[int], bytes | None],
        library: Any = None,
        memcpy: Callable[[int, int, int, int, int], int] | None = None,
    ):
        self.get_error = get_error
        self.describe = describe
        self.library = library
        self.memcpy = memcpy

    def failure(
        self, status: int, context: str, *, retryable: bool = True
    ) -> _D2HCopyError:
        description = self.describe(status)
        detail = description.decode(errors="replace") if description else "unknown"
        return _D2HCopyError(
            status, f"{context}: CUDA status {status} ({detail})", retryable=retryable
        )


class _DlInfo(ctypes.Structure):
    _fields_ = [
        ("filename", ctypes.c_char_p),
        ("base", ctypes.c_void_p),
        ("symbol", ctypes.c_char_p),
        ("symbol_address", ctypes.c_void_p),
    ]


def _load_xpu_error_state() -> _CudaErrorState:
    process = ctypes.CDLL(None)
    function = process.cudaMemcpyAsync
    libdl = ctypes.CDLL("libdl.so.2")
    libdl.dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]
    libdl.dladdr.restype = ctypes.c_int
    information = _DlInfo()
    address = ctypes.cast(function, ctypes.c_void_p)
    if not libdl.dladdr(address, ctypes.byref(information)) or not information.filename:
        raise RuntimeError("Cannot identify the active XPU CUDA runtime")
    path = Path(information.filename.decode()).resolve()
    if "kunlun" not in path.name:
        raise RuntimeError(
            f"XPU D2H error checking requires the active Kunlun runtime, got {path}"
        )
    library = ctypes.CDLL(str(path))
    get_error = library.cudaGetLastError
    get_error.argtypes = []
    get_error.restype = ctypes.c_int
    describe = library.cudaGetErrorString
    describe.argtypes = [ctypes.c_int]
    describe.restype = ctypes.c_char_p
    memcpy = library.cudaMemcpyAsync
    memcpy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    memcpy.restype = ctypes.c_int
    return _CudaErrorState(get_error, describe, library, memcpy)


@lru_cache(maxsize=1)
def _xpu_error_state() -> _CudaErrorState | None:
    if not torch.cuda.is_available():
        return None
    backend = torch.cuda.memory.get_allocator_backend().strip().lower()
    if not backend.startswith("xpu"):
        return None
    return _load_xpu_error_state()


def _checked_copy(
    target: torch.Tensor, source: torch.Tensor, state: _CudaErrorState
) -> None:
    if (
        state.memcpy is not None
        and source.is_cuda
        and target.device.type == "cpu"
        and target.is_pinned()
        and source.layout == torch.strided
        and target.layout == torch.strided
        and source.shape == target.shape
        and source.dtype == target.dtype
        and source.is_contiguous()
        and target.is_contiguous()
        and not source.requires_grad
        and not target.requires_grad
        and not source.is_conj()
        and not target.is_conj()
        and not source.is_neg()
        and not target.is_neg()
    ):
        stream = torch.cuda.current_stream()
        status = state.memcpy(
            target.data_ptr(), source.data_ptr(), source.nbytes, 2, stream.cuda_stream
        )
        if status:
            pending = state.get_error()
            if pending not in (0, status):
                raise state.failure(
                    pending,
                    "Additional CUDA error after rejected D2H submission",
                    retryable=False,
                )
            raise state.failure(status, "Asynchronous D2H copy failed")
        return
    try:
        target.copy_(source, non_blocking=True)
    except RuntimeError as error:
        status = state.get_error()
        if status:
            raise state.failure(status, "Asynchronous D2H copy failed") from error
        raise
    status = state.get_error()
    if status:
        raise state.failure(status, "Asynchronous D2H copy failed")


def _chunks(
    target: torch.Tensor, source: torch.Tensor, max_bytes: int
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    if max_bytes < source.element_size():
        raise ValueError("D2H retry chunks must hold at least one tensor element")
    if source.nbytes <= max_bytes:
        yield target, source
        return
    dimension = next(index for index, length in enumerate(source.shape) if length > 1)
    bytes_per_index = source.nbytes // source.shape[dimension]
    step = max(1, max_bytes // bytes_per_index)
    for offset in range(0, source.shape[dimension], step):
        length = min(step, source.shape[dimension] - offset)
        yield from _chunks(
            target.narrow(dimension, offset, length),
            source.narrow(dimension, offset, length),
            max_bytes,
        )


@lru_cache(maxsize=None)
def _warn_chunked_retry(status: int, max_bytes: int) -> None:
    logger.warning(
        f"XPU asynchronous D2H submission failed with CUDA status {status}; "
        f"retrying in asynchronous chunks of at most {max_bytes} bytes"
    )


def copy_async_d2h(target: torch.Tensor, source: torch.Tensor) -> None:
    """Copy on the current stream, retrying rejected XPU submissions in chunks.

    Callers retain both tensors until their completion event has synchronized.
    Other backends keep their ordinary full-size asynchronous copy unchanged.
    """
    state = _xpu_error_state()
    if state is None:
        target.copy_(source, non_blocking=True)
        return
    pending = state.get_error()
    if pending:
        raise state.failure(pending, "CUDA error pending before asynchronous D2H copy")
    try:
        _checked_copy(target, source, state)
    except _D2HCopyError as error:
        if (
            not error.retryable
            or error.status not in _RETRYABLE_SUBMISSION_ERRORS
            or source.nbytes <= _D2H_RETRY_CHUNK_BYTES
            or target.shape != source.shape
            or target.dtype != source.dtype
            or source.layout != torch.strided
            or target.layout != torch.strided
        ):
            raise
        _warn_chunked_retry(error.status, _D2H_RETRY_CHUNK_BYTES)
        try:
            for target_chunk, source_chunk in _chunks(
                target, source, _D2H_RETRY_CHUNK_BYTES
            ):
                _checked_copy(target_chunk, source_chunk, state)
        except BaseException as retry_error:
            raise retry_error from error
