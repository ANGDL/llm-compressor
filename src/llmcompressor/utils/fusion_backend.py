"""Public contract for optional fused KDA providers.

The open-source package deliberately knows only the ``fusion`` capability.  A
deployment-specific package may provide ``llmcompressor_fusion_backend`` and
implement the protocol there without adding vendor headers or symbols to this
repository.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from math import ceil
from typing import Any, Protocol, runtime_checkable

import torch
from loguru import logger

FUSION_BACKEND_MODULE = "llmcompressor_fusion_backend"
KDA_BACKEND_ENV = "LLMCOMPRESSOR_KDA_BACKEND"
KDA_WINDOW_TOKENS_ENV = "LLMCOMPRESSOR_KDA_WINDOW_TOKENS"
KDA_BACKENDS = frozenset({"auto", "default", "fusion", "fla", "torch", "fla_reference"})
_FALSE_VALUES = {"", "0", "false", "no", "off"}
_LOGGED_NATIVE_WINDOWS: set[tuple[str, int, int, int, int]] = set()
_RUNTIME_WORKSPACE_LIMIT: ContextVar[int | None] = ContextVar(
    "llmcompressor_runtime_workspace_limit", default=None
)


@runtime_checkable
class FusionKDAProvider(Protocol):
    """Provider contract implemented by an optional deployment package.

    The tensor contract matches the Transformers KDA functions: q/k/v are
    ``[batch, sequence, heads, dim]``, g is the log-space forget gate,
    beta is already sigmoid-activated, and the return value is
    ``(output, final_state)``.
    """

    name: str

    def is_available(self) -> bool:
        """Return whether the provider can run on the current process/device."""

    def forward(self, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        """Run fused KDA using the public tensor contract."""


def requested_kda_backend() -> str:
    """Read and validate the public backend selector.

    ``triton`` remains accepted as a compatibility alias for ``fla``; new
    deployments should use the backend names documented in ``KDA_BACKENDS``.
    """

    value = os.getenv(KDA_BACKEND_ENV, "auto").strip().lower()
    if value == "triton":
        value = "fla"
    if value not in KDA_BACKENDS:
        choices = ", ".join(sorted(KDA_BACKENDS))
        raise ValueError(
            f"invalid {KDA_BACKEND_ENV}={value!r}; choose one of {choices}"
        )
    return value


def triton_is_disabled() -> bool:
    """Read the package-wide Triton switch without importing model code."""

    configured = os.getenv("LLMCOMPRESSOR_DISABLE_TRITON")
    return configured is None or configured.strip().lower() not in _FALSE_VALUES


def load_fusion_provider() -> FusionKDAProvider | None:
    """Load the optional provider without exposing its implementation details."""

    try:
        module = importlib.import_module(FUSION_BACKEND_MODULE)
        factory: Callable[[], FusionKDAProvider] | None = getattr(
            module, "get_provider", None
        )
        provider = (
            factory() if factory is not None else getattr(module, "provider", None)
        )
    except Exception:
        return None
    if provider is None or not isinstance(provider, FusionKDAProvider):
        return None
    try:
        return provider if provider.is_available() else None
    except Exception:
        return None


def require_fusion_provider() -> FusionKDAProvider:
    """Return the provider or raise a backend-neutral configuration error."""

    provider = load_fusion_provider()
    if provider is None:
        raise RuntimeError(
            "KDA backend 'fusion' was requested, but no usable fusion provider "
            "is installed for this device"
        )
    return provider


def select_kda_backend(*, default_uses_triton: bool) -> str:
    """Resolve a backend while preserving strict manual selection semantics."""

    choice = requested_kda_backend()
    if choice == "auto":
        if not (default_uses_triton and triton_is_disabled()):
            return "default"
        if load_fusion_provider() is not None:
            return "fusion"
        return "torch"
    if choice == "fla" and triton_is_disabled():
        raise RuntimeError(
            "KDA backend 'fla' was requested, but Triton is disabled by "
            "LLMCOMPRESSOR_DISABLE_TRITON"
        )
    if choice == "fusion":
        require_fusion_provider()
    return choice


def native_kda_workspace_bytes(
    sequence_length: int,
    num_heads: int,
    key_dim: int,
    value_dim: int | None = None,
    *,
    batch_size: int = 1,
    chunk_size: int = 64,
) -> int:
    """Conservatively estimate the Transformers native chunk-KDA workspace."""

    if min(sequence_length, num_heads, key_dim, batch_size, chunk_size) <= 0:
        raise ValueError("native KDA dimensions must be positive")
    value_dim = key_dim if value_dim is None else value_dim
    if value_dim <= 0:
        raise ValueError("native KDA value_dim must be positive")

    chunks = ceil(sequence_length / chunk_size)
    padded_tokens = chunks * chunk_size
    fp32_bytes = torch.float32.itemsize
    token_vectors = (
        batch_size
        * padded_tokens
        * num_heads
        * (5 * key_dim + 3 * value_dim + 1)
        * fp32_bytes
    )
    decay_intermediates = (
        4
        * batch_size
        * chunks
        * num_heads
        * chunk_size
        * chunk_size
        * key_dim
        * fp32_bytes
    )
    attention_matrices = (
        2 * batch_size * chunks * num_heads * chunk_size * chunk_size * fp32_bytes
    )
    return token_vectors + decay_intermediates + attention_matrices


def _configured_kda_window_tokens(chunk_size: int) -> int | None:
    configured = os.getenv(KDA_WINDOW_TOKENS_ENV)
    if configured is None or not configured.strip():
        return None
    try:
        tokens = int(configured)
    except ValueError as error:
        raise ValueError(f"{KDA_WINDOW_TOKENS_ENV} must be an integer") from error
    if tokens <= 0:
        raise ValueError(f"{KDA_WINDOW_TOKENS_ENV} must be positive")
    return max(chunk_size, tokens // chunk_size * chunk_size)


def _allocatable_device_bytes(tensor: torch.Tensor) -> int | None:
    if tensor.device.type != "cuda" or not torch.cuda.is_available():
        return None
    free, _total = torch.cuda.mem_get_info(tensor.device)
    reserved = torch.cuda.memory_reserved(tensor.device)
    allocated = torch.cuda.memory_allocated(tensor.device)
    return int(free + max(0, reserved - allocated))


@contextmanager
def runtime_workspace_limit(max_bytes: int | None):
    """Bound model runtime workspaces within the caller's admission reservation."""

    if max_bytes is not None and max_bytes <= 0:
        raise ValueError("runtime workspace limit must be positive")
    token = _RUNTIME_WORKSPACE_LIMIT.set(max_bytes)
    try:
        yield
    finally:
        _RUNTIME_WORKSPACE_LIMIT.reset(token)


@contextmanager
def attention_workspace_limit(max_bytes: int | None):
    """Backward-compatible alias for the shared runtime workspace limit."""

    with runtime_workspace_limit(max_bytes):
        yield


@contextmanager
def kda_workspace_limit(max_bytes: int | None):
    """Backward-compatible alias for the shared attention workspace limit."""

    with runtime_workspace_limit(max_bytes):
        yield


def available_runtime_workspace_bytes(
    tensor: torch.Tensor,
) -> int | None:
    """Return the smaller of live allocator capacity and admitted runtime."""

    available = _allocatable_device_bytes(tensor)
    limit = _RUNTIME_WORKSPACE_LIMIT.get()
    if available is None:
        return limit
    if limit is None:
        return available
    return min(available, limit)


def available_attention_runtime_bytes(tensor: torch.Tensor) -> int | None:
    """Backward-compatible alias for shared model runtime capacity."""

    return available_runtime_workspace_bytes(tensor)


def _bounded_kda_workspace_bytes(tensor: torch.Tensor) -> int | None:
    return available_runtime_workspace_bytes(tensor)


def _native_kda_window_tokens(
    query: torch.Tensor,
    value: torch.Tensor,
    *,
    chunk_size: int,
    available_bytes: int,
) -> int:
    per_chunk = native_kda_workspace_bytes(
        chunk_size,
        query.shape[2],
        query.shape[3],
        value.shape[3],
        batch_size=query.shape[0],
        chunk_size=chunk_size,
    )
    chunks = max(1, available_bytes // per_chunk - 1)
    return min(query.shape[1], chunks * chunk_size)


def windowed_native_kda_adapter(function):
    """Bound native chunk-KDA workspace with state-preserving token windows."""

    @wraps(function)
    def adapted(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=64,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        **kwargs,
    ):
        sequence_length = query.shape[1]
        if sequence_length == 0:
            return function(
                query,
                key,
                value,
                g,
                beta,
                chunk_size=chunk_size,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                **kwargs,
            )
        configured_window = _configured_kda_window_tokens(chunk_size)
        available = _bounded_kda_workspace_bytes(query)
        full_workspace = native_kda_workspace_bytes(
            sequence_length,
            query.shape[2],
            query.shape[3],
            value.shape[3],
            batch_size=query.shape[0],
            chunk_size=chunk_size,
        )
        if configured_window is None and (
            available is None or full_workspace <= available
        ):
            try:
                return function(
                    query,
                    key,
                    value,
                    g,
                    beta,
                    chunk_size=chunk_size,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    **kwargs,
                )
            except torch.OutOfMemoryError:
                if available is None:
                    raise
                if query.device.type == "cuda":
                    torch.cuda.empty_cache()
                logger.warning(
                    "Full native KDA exceeded live device headroom; retrying "
                    "with state-preserving windows"
                )

        output = torch.empty(
            (*query.shape[:3], value.shape[3]),
            dtype=query.dtype,
            device=query.device,
        )
        initial_runtime_state = (
            torch.zeros(
                query.shape[0],
                query.shape[2],
                query.shape[3],
                value.shape[3],
                dtype=torch.float32,
                device=query.device,
            )
            if initial_state is None
            else initial_state.to(device=query.device, dtype=torch.float32)
        )
        if configured_window is None:
            available = _bounded_kda_workspace_bytes(query)
            if available is None:
                raise RuntimeError(
                    "Automatic native KDA windowing requires a CUDA device"
                )
            window_tokens = _native_kda_window_tokens(
                query,
                value,
                chunk_size=chunk_size,
                available_bytes=available,
            )
        else:
            window_tokens = min(sequence_length, configured_window)

        while True:
            state = initial_runtime_state
            chunk_output = None
            try:
                for start in range(0, sequence_length, window_tokens):
                    end = min(sequence_length, start + window_tokens)
                    chunk_output, state = function(
                        query[:, start:end],
                        key[:, start:end],
                        value[:, start:end],
                        g[:, start:end],
                        beta[:, start:end],
                        chunk_size=chunk_size,
                        initial_state=state,
                        output_final_state=True,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                        **kwargs,
                    )
                    output[:, start:end].copy_(chunk_output)
                break
            except torch.OutOfMemoryError:
                if window_tokens <= chunk_size:
                    raise
                del chunk_output, state
                window_tokens = max(
                    chunk_size,
                    (window_tokens // 2) // chunk_size * chunk_size,
                )
                if query.device.type == "cuda":
                    torch.cuda.empty_cache()
                logger.warning(
                    "Native KDA window exceeded live device headroom; retrying "
                    f"with {window_tokens:,} tokens"
                )

        identity = (
            str(query.device),
            query.shape[2],
            query.shape[3],
            value.shape[3],
            window_tokens,
        )
        if identity not in _LOGGED_NATIVE_WINDOWS:
            _LOGGED_NATIVE_WINDOWS.add(identity)
            logger.info(
                "Native KDA uses state-preserving windows | "
                f"device={query.device} | tokens={window_tokens:,} | "
                f"sequence={sequence_length:,}"
            )
        return output, state if output_final_state else None

    return adapted


def fusion_kda_adapter(provider: FusionKDAProvider, *, recurrent: bool = False):
    """Adapt a provider to the public FLA/Transformers KDA call signature."""

    def adapted(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=64,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        transpose_state_layout=False,
        **kwargs,
    ):
        if transpose_state_layout and initial_state is not None:
            initial_state = initial_state.transpose(-1, -2)
        output, state = provider.forward(
            query,
            key,
            value,
            g,
            beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            recurrent=recurrent,
            **kwargs,
        )
        if transpose_state_layout and state is not None:
            state = state.transpose(-1, -2)
        return output, state

    return adapted
