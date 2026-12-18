import ctypes
from types import SimpleNamespace
from weakref import ref

import pytest
import torch

from llmcompressor.streaming import _copy as copies
from llmcompressor.streaming.activations.transfer import transfer_tree_to_cpu


def install_rejection(monkeypatch, status=999, chunk_bytes=16, chunk_failure=None):
    pending = {"status": 0}
    calls = []
    original_copy = torch.Tensor.copy_

    def get_error():
        status = pending["status"]
        pending["status"] = 0
        return status

    state = copies._CudaErrorState(get_error, lambda _status: b"test error")

    def copy(target, source, non_blocking=False):
        if not non_blocking and target.device.type == source.device.type == "cpu":
            return original_copy(target, source)
        calls.append((source.nbytes, non_blocking, source.untyped_storage().data_ptr()))
        if len(calls) == 1:
            pending["status"] = status
            return target
        if chunk_failure is not None and len(calls) == 2:
            pending["status"] = chunk_failure
            return target
        return original_copy(target, source, non_blocking=non_blocking)

    monkeypatch.setattr(copies, "_xpu_error_state", lambda: state)
    monkeypatch.setattr(copies, "_RETRY_CHUNK_BYTES", chunk_bytes)
    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    return calls, pending


def test_non_xpu_copy_does_not_load_runtime_or_split_large_values(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(copies, "_RETRY_CHUNK_BYTES", 4)
    calls = []
    original_copy = torch.Tensor.copy_

    def unexpected_loader():
        raise AssertionError("non-XPU copies must not load the XPU runtime")

    def record_copy(target, source, non_blocking=False):
        calls.append((source.nbytes, non_blocking))
        return original_copy(target, source, non_blocking=non_blocking)

    monkeypatch.setattr(copies, "_load_xpu_error_state", unexpected_loader)
    monkeypatch.setattr(torch.Tensor, "copy_", record_copy)
    copies._xpu_error_state.cache_clear()
    try:
        source = torch.arange(16)
        target = torch.empty_like(source)
        copies.copy_async_d2h(target, source)
        torch.testing.assert_close(target, source)
        assert calls == [(128, True)]
    finally:
        copies._xpu_error_state.cache_clear()


def test_xpu_backend_loads_error_state_once(monkeypatch):
    state = copies._CudaErrorState(lambda: 0, lambda _status: b"success")
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda.memory, "get_allocator_backend", lambda: "xpu native"
    )

    def loader():
        calls.append(True)
        return state

    monkeypatch.setattr(copies, "_load_xpu_error_state", loader)
    copies._xpu_error_state.cache_clear()
    try:
        assert copies._xpu_error_state() is state
        assert copies._xpu_error_state() is state
        assert calls == [True]
    finally:
        copies._xpu_error_state.cache_clear()


def test_successful_xpu_copy_is_not_split(monkeypatch):
    calls = []
    state = copies._CudaErrorState(lambda: 0, lambda _status: b"success")
    original_copy = torch.Tensor.copy_

    def record_copy(target, source, non_blocking=False):
        calls.append((source.nbytes, non_blocking))
        return original_copy(target, source, non_blocking=non_blocking)

    monkeypatch.setattr(copies, "_xpu_error_state", lambda: state)
    monkeypatch.setattr(copies, "_RETRY_CHUNK_BYTES", 16)
    monkeypatch.setattr(torch.Tensor, "copy_", record_copy)
    source = torch.arange(15, dtype=torch.float32)
    target = torch.empty_like(source)
    copies.copy_async_d2h(target, source)
    torch.testing.assert_close(target, source)
    assert calls == [(60, True)]


@pytest.mark.parametrize("status", [1, 999])
@pytest.mark.parametrize("copy", [copies.copy_async_d2h, copies.copy_async_h2d])
def test_silent_submission_failure_retries_async_chunks_and_tail(
    monkeypatch, status, copy
):
    source = torch.arange(15, dtype=torch.float32)
    target = torch.zeros_like(source)
    calls, pending = install_rejection(monkeypatch, status=status)

    copy(target, source)

    torch.testing.assert_close(target, source)
    assert [size for size, _flag, _pointer in calls] == [60, 16, 16, 16, 12]
    assert all(flag for _size, flag, _pointer in calls)
    assert pending["status"] == 0


@pytest.mark.parametrize("view", ["transpose", "conjugate"])
def test_chunk_retry_preserves_views_without_materializing_source(monkeypatch, view):
    if view == "transpose":
        source = torch.arange(30, dtype=torch.float32).reshape(5, 6).t()
    else:
        source = torch.complex(torch.arange(15.0), torch.arange(15.0)).conj()
    target = torch.zeros(source.shape, dtype=source.dtype)
    calls, _pending = install_rejection(monkeypatch)

    copies.copy_async_d2h(target, source)

    torch.testing.assert_close(target, source)
    assert all(size <= 16 for size, _flag, _pointer in calls[1:])
    assert sum(size for size, _flag, _pointer in calls[1:]) == source.nbytes
    assert all(
        pointer == source.untyped_storage().data_ptr()
        for _size, _flag, pointer in calls
    )


@pytest.mark.parametrize("copy", [copies.copy_async_d2h, copies.copy_async_h2d])
def test_pending_cuda_error_is_not_hidden_or_retried(monkeypatch, copy):
    calls, pending = install_rejection(monkeypatch)
    pending["status"] = 999

    with pytest.raises(copies._AsyncCopyError, match="pending before"):
        copy(torch.empty(15), torch.ones(15))

    assert calls == []


@pytest.mark.parametrize("status", [2, 700, 400])
def test_unrelated_submission_errors_are_not_retried(monkeypatch, status):
    calls, _pending = install_rejection(monkeypatch, status=status)

    with pytest.raises(copies._AsyncCopyError) as raised:
        copies.copy_async_d2h(torch.zeros(15), torch.ones(15))

    assert raised.value.status == status
    assert len(calls) == 1


def test_failed_small_copy_is_not_recursively_retried(monkeypatch):
    calls, _pending = install_rejection(monkeypatch)

    with pytest.raises(copies._AsyncCopyError):
        copies.copy_async_d2h(torch.zeros(4), torch.ones(4))

    assert len(calls) == 1


def test_failed_retry_propagates_with_original_submission_error(monkeypatch):
    calls, _pending = install_rejection(monkeypatch, chunk_failure=1)

    with pytest.raises(copies._AsyncCopyError) as raised:
        copies.copy_async_d2h(torch.zeros(15), torch.ones(15))

    assert raised.value.status == 1
    assert raised.value.__cause__.status == 999
    assert len(calls) == 2


def test_framework_error_without_runtime_status_is_not_retried(monkeypatch):
    calls = []
    state = copies._CudaErrorState(lambda: 0, lambda _status: b"success")
    monkeypatch.setattr(copies, "_xpu_error_state", lambda: state)

    def invalid_copy(target, source, non_blocking=False):
        calls.append(True)
        raise RuntimeError("invalid tensor operation")

    monkeypatch.setattr(torch.Tensor, "copy_", invalid_copy)
    with pytest.raises(RuntimeError, match="invalid tensor operation"):
        copies.copy_async_d2h(torch.zeros(15), torch.ones(15))
    assert calls == [True]


@pytest.mark.parametrize("mismatch", ["shape", "dtype"])
def test_mismatched_tensor_contract_does_not_retry(monkeypatch, mismatch):
    calls, _pending = install_rejection(monkeypatch)
    source = torch.ones(15)
    target = (
        torch.zeros(14) if mismatch == "shape" else torch.zeros(15, dtype=torch.int64)
    )

    with pytest.raises(copies._AsyncCopyError):
        copies.copy_async_d2h(target, source)
    assert len(calls) == 1


def test_chunk_limit_smaller_than_element_is_rejected():
    source = torch.ones(1, dtype=torch.float64)
    with pytest.raises(ValueError, match="one tensor element"):
        list(copies._chunks(source.clone(), source, 4))


class CopyTensor:
    def __init__(self, tensor, is_cuda):
        self.tensor = tensor
        self.is_cuda = is_cuda
        self.device = torch.device("cuda:0" if is_cuda else "cpu")

    def __getattr__(self, name):
        return getattr(self.tensor, name)

    def is_pinned(self):
        return not self.is_cuda

    def narrow(self, dimension, offset, length):
        return CopyTensor(self.tensor.narrow(dimension, offset, length), self.is_cuda)

    def copy_(self, source, non_blocking=False):
        self.tensor.copy_(source.tensor, non_blocking=non_blocking)
        return self


@pytest.mark.parametrize("status", [1, 999])
@pytest.mark.parametrize("set_error_flag", [False, True])
@pytest.mark.parametrize("kind", [1, 2])
def test_native_return_code_triggers_retry_even_without_error_flag(
    monkeypatch, status, set_error_flag, kind
):
    # Weight staging can start at a nonzero offset in a larger pinned buffer.
    source = CopyTensor(torch.arange(19, dtype=torch.float32)[4:], kind == 2)
    target = CopyTensor(torch.zeros(15), kind == 1)
    pending = {"status": 0}
    calls = []

    def get_error():
        status = pending["status"]
        pending["status"] = 0
        return status

    def memcpy(target_pointer, source_pointer, size, kind, stream):
        calls.append((size, kind, stream))
        if len(calls) == 1:
            pending["status"] = status if set_error_flag else 0
            return status
        ctypes.memmove(target_pointer, source_pointer, size)
        return 0

    state = copies._CudaErrorState(
        get_error, lambda _status: b"test error", memcpy=memcpy
    )
    monkeypatch.setattr(copies, "_xpu_error_state", lambda: state)
    monkeypatch.setattr(copies, "_RETRY_CHUNK_BYTES", 16)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=123)
    )

    copy = copies.copy_async_h2d if kind == 1 else copies.copy_async_d2h
    copy(target, source)
    torch.testing.assert_close(target.tensor, source.tensor)
    assert calls == [(size, kind, 123) for size in (60, 16, 16, 16, 12)]
    # A rejection must not switch subsequent submissions to chunked mode.
    copy(target, source)
    assert calls[-1] == (60, kind, 123)
    assert pending["status"] == 0


@pytest.mark.parametrize("view", ["conjugate", "negative"])
def test_lazy_views_keep_torch_dispatch_instead_of_raw_memcpy(monkeypatch, view):
    tensor = torch.arange(5, dtype=torch.float32)
    if view == "conjugate":
        tensor = torch.complex(tensor, tensor).conj()
    else:
        tensor = torch._neg_view(tensor)
    source = CopyTensor(tensor, True)
    target = CopyTensor(torch.zeros_like(tensor), False)

    def unexpected_memcpy(*_arguments):
        raise AssertionError("lazy views must not be copied as raw bytes")

    state = copies._CudaErrorState(
        lambda: 0, lambda _status: b"success", memcpy=unexpected_memcpy
    )
    monkeypatch.setattr(copies, "_xpu_error_state", lambda: state)

    copies.copy_async_d2h(target, source)

    torch.testing.assert_close(target.tensor, source.tensor)


def test_successful_native_copy_is_not_split(monkeypatch):
    source = CopyTensor(torch.arange(15, dtype=torch.float32), True)
    target = CopyTensor(torch.zeros(15), False)
    calls = []

    def memcpy(target_pointer, source_pointer, size, kind, stream):
        calls.append(size)
        ctypes.memmove(target_pointer, source_pointer, size)
        return 0

    state = copies._CudaErrorState(lambda: 0, lambda _status: b"success", memcpy=memcpy)
    monkeypatch.setattr(copies, "_xpu_error_state", lambda: state)
    monkeypatch.setattr(copies, "_RETRY_CHUNK_BYTES", 16)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=123)
    )

    copies.copy_async_d2h(target, source)

    torch.testing.assert_close(target.tensor, source.tensor)
    assert calls == [60]


def test_additional_native_error_is_not_misclassified_as_copy_rejection(monkeypatch):
    source = CopyTensor(torch.ones(15), True)
    target = CopyTensor(torch.zeros(15), False)
    errors = iter([0, 999])
    calls = []

    def memcpy(*arguments):
        calls.append(arguments[2])
        return 1

    state = copies._CudaErrorState(
        lambda: next(errors), lambda _status: b"test error", memcpy=memcpy
    )
    monkeypatch.setattr(copies, "_xpu_error_state", lambda: state)
    monkeypatch.setattr(copies, "_RETRY_CHUNK_BYTES", 16)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=123)
    )

    with pytest.raises(copies._AsyncCopyError, match="Additional CUDA error") as raised:
        copies.copy_async_d2h(target, source)

    assert raised.value.status == 999
    assert not raised.value.retryable
    assert calls == [60]


def test_raw_memcpy_does_not_bypass_autograd(monkeypatch):
    source = CopyTensor(torch.arange(5.0, requires_grad=True), True)
    target = CopyTensor(torch.zeros(5), False)

    def unexpected_memcpy(*_arguments):
        raise AssertionError("gradient tracking requires PyTorch dispatch")

    state = copies._CudaErrorState(
        lambda: 0, lambda _status: b"success", memcpy=unexpected_memcpy
    )
    monkeypatch.setattr(copies, "_xpu_error_state", lambda: state)

    copies.copy_async_d2h(target, source)
    target.tensor.sum().backward()

    torch.testing.assert_close(source.tensor.grad, torch.ones(5))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("separate_buffers", [False, True])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_retry_keeps_stream_ordering_aliases_and_staging_budget(
    monkeypatch, separate_buffers, noncontiguous
):
    from llmcompressor.streaming.activations import transfer as transfers
    from llmcompressor.streaming.loading.host_memory import HostMemoryBudget

    calls, _pending = install_rejection(monkeypatch)
    if separate_buffers:
        monkeypatch.setattr(transfers, "_MAX_PACKED_TRANSFER_BYTES", 32)
    producer = torch.cuda.Stream(device=0)
    copy_stream = torch.cuda.Stream(device=0)
    with torch.cuda.stream(producer):
        source = torch.arange(16, dtype=torch.float32, device="cuda:0") + 7
    expected = torch.arange(16, dtype=torch.float32) + 7
    if noncontiguous:
        source = source.reshape(4, 4).t()
        expected = expected.reshape(4, 4).t()
    budget = HostMemoryBudget(
        safety_reserve_bytes=0,
        system_available=lambda: 1024,
        cgroup_available=lambda: None,
    )
    transfer = transfer_tree_to_cpu(
        [source, source], stream=copy_stream, wait_stream=producer, host_budget=budget
    )
    try:
        assert transfer.event is not None
        assert transfer.source_value is not None
        result = transfer.wait()
        assert result[0] is result[1]
        torch.testing.assert_close(result[0], expected)
        assert result[0].is_pinned()
        assert transfer.source_value is None
        assert transfer.total_bytes == 64
        assert sum(item.committed_bytes for item in budget._reservations) == 64
        assert [size for size, _flag, _pointer in calls] == [64, 16, 16, 16, 16]
    finally:
        transfer.close()
    assert not budget._reservations


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_failed_chunk_releases_transfer_host_reservation(monkeypatch):
    from llmcompressor.streaming.loading.host_memory import HostMemoryBudget

    install_rejection(monkeypatch, chunk_failure=1)
    source = torch.arange(16, dtype=torch.float32, device="cuda:0")
    budget = HostMemoryBudget(
        safety_reserve_bytes=0,
        system_available=lambda: 1024,
        cgroup_available=lambda: None,
    )
    with pytest.raises(copies._AsyncCopyError):
        transfer_tree_to_cpu(
            source,
            stream=torch.cuda.current_stream(source.device),
            host_budget=budget,
        )
    assert not budget._reservations


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("separate_buffers", [False, True])
def test_native_retry_retains_source_until_completion(monkeypatch, separate_buffers):
    from llmcompressor.streaming.activations import transfer as transfers

    if not torch.cuda.memory.get_allocator_backend().lower().startswith("xpu"):
        pytest.skip("requires the CUDA-compatible XPU runtime")
    native = copies._load_xpu_error_state()
    pending = {"status": 0}
    calls = []

    def get_error():
        if pending["status"]:
            status = pending["status"]
            pending["status"] = 0
            return status
        return native.get_error()

    def memcpy(target, source, size, kind, stream):
        calls.append(size)
        if len(calls) == 1:
            pending["status"] = 999
            return 999
        return native.memcpy(target, source, size, kind, stream)

    state = copies._CudaErrorState(get_error, native.describe, native.library, memcpy)
    monkeypatch.setattr(copies, "_xpu_error_state", lambda: state)
    monkeypatch.setattr(copies, "_RETRY_CHUNK_BYTES", 16)
    if separate_buffers:
        monkeypatch.setattr(transfers, "_MAX_PACKED_TRANSFER_BYTES", 32)
    producer = torch.cuda.Stream(device=0)
    copy_stream = torch.cuda.Stream(device=0)
    with torch.cuda.stream(producer):
        source = torch.arange(16, dtype=torch.float32, device="cuda:0") + 7
    source_reference = ref(source)
    transfer = transfer_tree_to_cpu(
        [source, source], stream=copy_stream, wait_stream=producer
    )
    del source
    try:
        assert source_reference() is not None
        result = transfer.wait()
        assert result[0] is result[1]
        torch.testing.assert_close(result[0], torch.arange(16, dtype=torch.float32) + 7)
        assert source_reference() is None
        assert calls == [64, 16, 16, 16, 16]
    finally:
        transfer.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_packed_h2d_retry_preserves_aliases_and_staging(monkeypatch):
    from llmcompressor.streaming.activations.transfer import transfer_tree
    from llmcompressor.streaming.loading.host_memory import HostMemoryBudget

    source = torch.arange(15, dtype=torch.float32)
    budget = HostMemoryBudget()
    stream = torch.cuda.Stream()
    calls, pending = install_rejection(monkeypatch, status=1)
    with transfer_tree(
        [source, source], "cuda:0", stream=stream, host_budget=budget
    ) as transfer:
        result = transfer.wait()
        assert result[0] is result[1]
        torch.testing.assert_close(result[0].cpu(), source)
        assert transfer.cpu_buffer is not None
        assert sum(r.committed_bytes for r in budget._reservations) == source.nbytes
        assert pending["status"] == 0
        assert [size for size, flag, _ in calls if flag] == [60, 16, 16, 16, 12]
    assert not budget._reservations
