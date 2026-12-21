"""Discover optional prebuilt operator providers without changing CT dispatch."""

from __future__ import annotations

import inspect
import os
import threading
import warnings
from collections.abc import Mapping
from functools import wraps
from importlib.metadata import entry_points
from typing import Callable

from llmcompressor.logger import logger

_ENTRY_POINT_GROUP = "llmcompressor.ops"
_PROTOCOL_VERSION = 1
_PROVIDERS: tuple | None = None
_PROVIDER_LOCK = threading.RLock()
_LOGGED_PROVIDERS: set[tuple[str, str, str]] = set()
_LOGGED_FALLBACKS: set[tuple[str, str, str]] = set()


def _operators() -> tuple:
    global _PROVIDERS
    with _PROVIDER_LOCK:
        if _PROVIDERS is not None:
            return _PROVIDERS
        operators = []
        for entry in entry_points(group=_ENTRY_POINT_GROUP):
            try:
                provider = entry.load()()
                if provider.protocol_version != _PROTOCOL_VERSION:
                    raise ValueError("incompatible operator provider protocol")
                candidates = tuple(provider.operators)
                for candidate in candidates:
                    if (
                        not isinstance(candidate.name, str)
                        or not isinstance(candidate.backend, str)
                        or not isinstance(candidate.implementation, str)
                        or not isinstance(candidate.contract_version, int)
                        or not isinstance(candidate.priority, int)
                        or candidate.execution_kind != "precompiled_native"
                        or not callable(candidate.supports)
                        or not callable(candidate.invoke)
                    ):
                        raise ValueError("invalid precompiled operator descriptor")
                operators.extend(candidates)
            except Exception as error:
                warnings.warn(
                    f"Cannot load hardware operator provider {entry.name!r}: {error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        keys = set()
        for candidate in operators:
            key = (
                candidate.name,
                candidate.contract_version,
                candidate.backend,
                candidate.priority,
            )
            if key in keys:
                raise ValueError(f"Conflicting hardware operator registration: {key}")
            keys.add(key)
        _PROVIDERS = tuple(sorted(operators, key=lambda candidate: candidate.priority))
        return _PROVIDERS


def available_hardware_ops() -> tuple[dict, ...]:
    """Describe installed providers without running their operators."""
    return tuple(
        {
            "name": candidate.name,
            "contract_version": candidate.contract_version,
            "backend": candidate.backend,
            "implementation": candidate.implementation,
            "execution_kind": candidate.execution_kind,
        }
        for candidate in _operators()
    )


def _log_selected_provider(candidate) -> None:
    key = (candidate.name, candidate.backend, candidate.implementation)
    with _PROVIDER_LOCK:
        if key in _LOGGED_PROVIDERS:
            return
        _LOGGED_PROVIDERS.add(key)
    logger.info(
        "Using precompiled native operator "
        f"{candidate.name!r} (backend={candidate.backend!r}, "
        f"implementation={candidate.implementation!r}, "
        f"contract_version={candidate.contract_version})"
    )


def _log_native_fallback(name, candidates, args, kwargs) -> None:
    tensor = next(
        (
            value
            for value in (*args, *kwargs.values())
            if getattr(getattr(value, "device", None), "type", None) == "cuda"
        ),
        None,
    )
    if tensor is None or not candidates:
        return
    providers = ", ".join(
        f"{candidate.backend}/{candidate.implementation}" for candidate in candidates
    )
    parameters = ", ".join(
        f"{key}={kwargs[key]!r}"
        for key in (
            "norm",
            "grid",
            "maxshrink",
            "magnitude_normalization",
            "expand",
            "chunk_size",
        )
        if key in kwargs
        and isinstance(kwargs[key], (str, int, float, bool, type(None)))
    )
    key = (name, providers, parameters)
    with _PROVIDER_LOCK:
        if key in _LOGGED_FALLBACKS:
            return
        _LOGGED_FALLBACKS.add(key)
    logger.warning(
        f"Installed precompiled providers rejected {name!r}; "
        f"using the internal fallback. Providers={providers}; "
        f"dtype={getattr(tensor, 'dtype', None)}; "
        f"shape={tuple(getattr(tensor, 'shape', ()))}; {parameters}"
    )


def optional_hardware_backend(
    name: str,
    contract_version: int = 1,
    *,
    provider_defaults: Mapping[str, object] | None = None,
) -> Callable:
    """Try prebuilt providers before the unchanged internal backend entrypoint.

    ``provider_defaults`` preserves a versioned provider payload when the
    internal callable removes an unused field. Defaults are sent only to
    providers; native and Torch fallback calls retain their original arguments.
    """

    def decorate(fallback: Callable) -> Callable:
        eager = getattr(fallback, "__wrapped__", fallback)
        signature = inspect.signature(eager) if provider_defaults is not None else None
        defaults = dict(provider_defaults or {})

        @wraps(fallback)
        def dispatch(*args, **kwargs):
            mode = os.environ.get("LLMCOMPRESSOR_OPS_BACKEND", "auto").strip().lower()
            if not mode:
                raise ValueError("LLMCOMPRESSOR_OPS_BACKEND must not be empty")
            if mode == "torch":
                return eager(*args, **kwargs)
            if mode == "native":
                return fallback(*args, **kwargs)
            provider_args, provider_kwargs = args, kwargs
            if signature is not None:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                provider_args = ()
                provider_kwargs = {**defaults, **bound.arguments}
            candidates = []
            for candidate in _operators():
                if (
                    candidate.name != name
                    or candidate.contract_version != contract_version
                ):
                    continue
                if mode != "auto" and candidate.backend != mode:
                    continue
                candidates.append(candidate)
                if candidate.supports(*provider_args, **provider_kwargs):
                    _log_selected_provider(candidate)
                    return candidate.invoke(*provider_args, **provider_kwargs)
            if mode != "auto":
                raise RuntimeError(
                    f"No supported hardware implementation for {name!r} "
                    f"with backend {mode!r}"
                )
            _log_native_fallback(name, candidates, provider_args, provider_kwargs)
            return fallback(*args, **kwargs)

        return dispatch

    return decorate
