"""Load one target's weights for the duration of a context manager."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, TypeVar

import torch
from accelerate import init_empty_weights
from torch import nn

from llmcompressor.streaming._logging import streaming_logger
from llmcompressor.streaming.checkpoint import CheckpointWeightSource
from llmcompressor.streaming.materialization import (
    CastWeightMaterializer,
    StreamingDTypePolicy,
    WeightMaterializer,
    materialize_weights,
)
from llmcompressor.utils.helpers import disable_hf_kernels

from .host_memory import HostMemoryBudget

_ModelT = TypeVar("_ModelT", bound=nn.Module)


def _move_persistent_buffers_to_meta(model: nn.Module) -> None:
    replacements: dict[int, torch.Tensor] = {}
    for module in model.modules():
        for name, buffer in module._buffers.items():
            if (
                buffer is None
                or buffer.is_meta
                or name in module._non_persistent_buffers_set
            ):
                continue
            replacement = replacements.get(id(buffer))
            if replacement is None:
                replacement = torch.empty_like(buffer, device="meta")
                replacements[id(buffer)] = replacement
            module._buffers[name] = replacement


def build_meta_model(
    factory: Callable[..., _ModelT],
    *args,
    keep_nonpersistent_buffers: bool = False,
    **kwargs,
) -> _ModelT:
    """Construct a module while allocating parameters and buffers on meta."""

    if keep_nonpersistent_buffers:
        # Model-derived buffers such as rotary frequencies are not checkpoint
        # weights, but traced prefix execution needs their real values.
        configs = [
            value
            for value in (*args, *kwargs.values())
            if hasattr(value, "to_dict")
        ]
        previous = [
            (config, getattr(config, "_streaming_meta_init", None))
            for config in configs
        ]
        try:
            for config in configs:
                config._streaming_meta_init = True
            with init_empty_weights(include_buffers=False):
                model = factory(*args, **kwargs)
        finally:
            for config, value in previous:
                if value is None:
                    delattr(config, "_streaming_meta_init")
                else:
                    config._streaming_meta_init = value
        tie_weights = getattr(model, "tie_weights", None)
        if callable(tie_weights):
            tie_weights()
        _move_persistent_buffers_to_meta(model)
    else:
        with torch.device("meta"):
            model = factory(*args, **kwargs)
    if not isinstance(model, nn.Module):
        raise TypeError("Meta model factory must return torch.nn.Module")
    disable_hf_kernels(model)
    return model


def _join_name(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix and name else prefix or name


def _owner_and_name(module: nn.Module, qualified_name: str) -> tuple[nn.Module, str]:
    owner_name, _, tensor_name = qualified_name.rpartition(".")
    return module.get_submodule(owner_name) if owner_name else module, tensor_name


@dataclass(frozen=True)
class TargetLoadPlan:
    """Immutable model-side description of one checkpoint-backed target."""

    name: str
    target: nn.Module
    parameter_groups: list[tuple[torch.Tensor, list[str]]]
    buffer_groups: list[tuple[torch.Tensor, list[str]]]
    runtime_buffer_groups: list[tuple[torch.Tensor, list[str]]]
    parameter_sources: dict[int, str]
    buffer_sources: dict[int, str]
    allow_missing_state: bool


@dataclass
class PreparedTargetWeights:
    """Materialized values that are not installed into the shared model yet."""

    plan: TargetLoadPlan
    device: torch.device
    dtype: torch.dtype
    parameter_values: dict[str, torch.Tensor]
    buffer_values: dict[str, torch.Tensor]

    @property
    def nbytes(self) -> int:
        return sum(
            value.numel() * value.element_size()
            for values in (self.parameter_values, self.buffer_values)
            for value in values.values()
        )

    def release_values(self) -> None:
        """Drop preparation-owned references after installation transfers ownership."""

        self.parameter_values.clear()
        self.buffer_values.clear()

    def close(self) -> None:
        self.release_values()


class TargetWeightLoader:
    """Materialize exactly one model target and restore it to meta on exit."""

    def __init__(
        self,
        model: nn.Module,
        source: CheckpointWeightSource,
        materializer: WeightMaterializer | None = None,
        dtype_policy: StreamingDTypePolicy | None = None,
    ):
        self.model = model
        self.source = source
        self.materializer = materializer or CastWeightMaterializer()
        self.dtype_policy = dtype_policy
        self._source_names = frozenset(source.tensor_names())
        # Parameters and persistent buffers present when the meta model is
        # built are checkpoint-backed state.  Modifiers may add qparams later;
        # those are the only state that may legitimately be absent from the
        # source and initialized during installation.
        self._initial_state_names = frozenset(model.state_dict().keys())
        self._active_targets: set[str] = set()
        expanded_ties = getattr(model, "get_expanded_tied_weights_keys", None)
        declared_ties = (
            expanded_ties()
            if callable(expanded_ties)
            else getattr(model, "_tied_weights_keys", None)
        )
        self._tied_weight_sources = (
            {
                str(alias): str(canonical)
                for alias, canonical in declared_ties.items()
            }
            if isinstance(declared_ties, dict)
            else {}
        )
        streaming_logger.debug(
            "weights | loader initialized | source_tensors={} | "
            "initial_state={} | tied_aliases={} | materializer={}",
            len(self._source_names),
            len(self._initial_state_names),
            len(self._tied_weight_sources),
            type(self.materializer).__name__,
        )

    @contextmanager
    def loaded(
        self,
        target_name: str,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        allow_missing_state: bool = False,
    ) -> Generator[nn.Module, None, None]:
        """Yield a CPU-resident target, then release its storage on any exit."""

        resolved_device = torch.device(device)
        if resolved_device.type != "cpu":
            raise ValueError(
                "TargetWeightLoader.loaded() is CPU-only; move streaming weights "
                "with PreparedSubgraphWeights.move_to()"
            )

        plan = self.plan(
            target_name, allow_missing_state=allow_missing_state
        )
        prepared_bytes, workspace_bytes = self.estimate_preparation(
            plan, dtype=dtype
        )
        with HostMemoryBudget().reserve(
            f"target {target_name!r}", prepared_bytes + workspace_bytes
        ) as reservation:
            prepared = self.materialize_cpu(
                plan, dtype=dtype, reservation=reservation
            )
            reservation.release_reserved(reservation.reserved_bytes)
            with self.installed(prepared) as target:
                yield target

    def plan(
        self,
        target_name: str,
        *,
        allow_missing_state: bool = False,
    ) -> TargetLoadPlan:
        """Resolve model aliases and source names without loading tensors."""

        return self._plan(target_name, allow_missing_state, {})

    def plan_targets(
        self,
        target_names: Sequence[str],
        *,
        allow_missing_state: bool = False,
    ) -> tuple[TargetLoadPlan, ...]:
        """Share fallback alias lookups across one planning pass."""

        aliases: dict[bool, dict[int, list[str]]] = {}
        return tuple(
            self._plan(name, allow_missing_state, aliases) for name in target_names
        )

    def _plan(
        self,
        target_name: str,
        allow_missing_state: bool,
        aliases: dict[bool, dict[int, list[str]]],
    ) -> TargetLoadPlan:
        if target_name in self._active_targets:
            raise RuntimeError(
                f"Target {target_name!r} is already materialized"
            )
        try:
            target = self.model.get_submodule(target_name)
        except AttributeError as error:
            raise ValueError(f"Unknown target module {target_name!r}") from error

        parameter_groups = self._group_tensors(target, parameters=True)
        buffer_groups, runtime_buffer_groups = self._group_buffers(target)
        self._validate_meta(parameter_groups, "parameter")
        self._validate_meta(buffer_groups, "buffer")

        parameter_group_count = len(parameter_groups)
        buffer_group_count = len(buffer_groups)
        parameter_sources = self._resolve_sources(
            target_name,
            parameter_groups,
            parameters=True,
            allow_missing=allow_missing_state,
            alias_cache=aliases,
        )
        buffer_sources = self._resolve_sources(
            target_name,
            buffer_groups,
            parameters=False,
            allow_missing=allow_missing_state,
            alias_cache=aliases,
        )
        parameter_groups = [
            group
            for group in parameter_groups
            if id(group[0]) in parameter_sources
        ]
        buffer_groups = [
            group for group in buffer_groups if id(group[0]) in buffer_sources
        ]
        self._validate_shapes(parameter_sources, parameter_groups)
        self._validate_shapes(buffer_sources, buffer_groups)
        streaming_logger.debug(
            "weights | plan | target={} | source_parameters={}/{} | "
            "source_buffers={}/{} | auxiliary_parameters={} | "
            "runtime_buffers={}",
            target_name or "<root>",
            len(parameter_sources),
            parameter_group_count,
            len(buffer_sources),
            buffer_group_count,
            parameter_group_count - len(parameter_sources),
            len(runtime_buffer_groups),
        )
        return TargetLoadPlan(
            name=target_name,
            target=target,
            parameter_groups=parameter_groups,
            buffer_groups=buffer_groups,
            runtime_buffer_groups=runtime_buffer_groups,
            parameter_sources=parameter_sources,
            buffer_sources=buffer_sources,
            allow_missing_state=allow_missing_state,
        )

    def plan_parameters(
        self,
        parameter_names: Sequence[str],
        *,
        allow_missing_state: bool = False,
    ) -> tuple[TargetLoadPlan, ...]:
        """Plan selected parameters without loading the owning module subtree."""

        grouped: dict[str, dict[int, tuple[torch.Tensor, list[str]]]] = {}
        for qualified_name in dict.fromkeys(parameter_names):
            owner_name, separator, local_name = qualified_name.rpartition(".")
            if not separator:
                owner_name = ""
            owner = self.model.get_submodule(owner_name)
            parameter = owner._parameters.get(local_name)
            if parameter is None:
                raise ValueError(
                    f"Streaming parameter dependency {qualified_name!r} is not "
                    "a direct parameter of its declared owner"
                )
            owner_groups = grouped.setdefault(owner_name, {})
            identity = id(parameter)
            if identity not in owner_groups:
                owner_groups[identity] = (parameter, [])
            owner_groups[identity][1].append(local_name)

        plans = []
        for owner_name, parameter_groups_by_id in grouped.items():
            parameter_groups = list(parameter_groups_by_id.values())
            self._validate_meta(parameter_groups, "parameter")
            parameter_sources = self._resolve_sources(
                owner_name,
                parameter_groups,
                parameters=True,
                allow_missing=allow_missing_state,
            )
            parameter_groups = [
                group
                for group in parameter_groups
                if id(group[0]) in parameter_sources
            ]
            self._validate_shapes(parameter_sources, parameter_groups)
            plans.append(
                TargetLoadPlan(
                    name=owner_name,
                    target=self.model.get_submodule(owner_name),
                    parameter_groups=parameter_groups,
                    buffer_groups=[],
                    runtime_buffer_groups=[],
                    parameter_sources=parameter_sources,
                    buffer_sources={},
                    allow_missing_state=allow_missing_state,
                )
            )
        return tuple(plans)

    def estimate_preparation(
        self, plan: TargetLoadPlan, *, dtype: torch.dtype
    ) -> tuple[int, int]:
        """Return prepared bytes and reusable peak materialization workspace."""

        prepared_bytes = 0
        workspace_bytes = 0
        for groups, sources in (
            (plan.parameter_groups, plan.parameter_sources),
            (plan.buffer_groups, plan.buffer_sources),
        ):
            for tensor, _aliases in groups:
                source_name = sources[id(tensor)]
                metadata = self.source.metadata(source_name)
                output_dtype = self._resolved_dtype(
                    sources[id(tensor)], metadata, dtype, tensor.dtype
                )
                output_elements = 1
                for dimension in self.materializer.logical_shape(
                    source_name, metadata
                ):
                    output_elements *= dimension
                prepared_bytes += output_elements * output_dtype.itemsize
                if tensor.dtype.is_floating_point:
                    raw_names = (
                        source_name,
                        *self.materializer.dependencies(source_name, metadata),
                    )
                    raw_bytes = sum(
                        self._metadata_nbytes(self.source.metadata(name))
                        for name in dict.fromkeys(raw_names)
                    )
                    workspace_bytes = max(
                        workspace_bytes,
                        raw_bytes
                        + self.materializer.estimate_workspace_bytes(
                            source_name,
                            metadata,
                            output_dtype,
                        ),
                    )
        return prepared_bytes, workspace_bytes

    def estimate_materialized_bytes(
        self, plan: TargetLoadPlan, *, dtype: torch.dtype
    ) -> int:
        """Return the bytes installed after CPU materialization."""
        prepared_bytes = 0
        for groups, sources in (
            (plan.parameter_groups, plan.parameter_sources),
            (plan.buffer_groups, plan.buffer_sources),
        ):
            for tensor, _aliases in groups:
                source_name = sources[id(tensor)]
                metadata = self.source.metadata(source_name)
                output_dtype = self._resolved_dtype(
                    source_name, metadata, dtype, tensor.dtype
                )
                output_elements = 1
                for dimension in self.materializer.logical_shape(
                    source_name, metadata
                ):
                    output_elements *= dimension
                prepared_bytes += output_elements * output_dtype.itemsize
        return prepared_bytes

    @staticmethod
    def _metadata_nbytes(metadata) -> int:
        elements = 1
        for dimension in metadata.shape:
            elements *= dimension
        return elements * metadata.dtype.itemsize

    def materialize_cpu(
        self,
        plan: TargetLoadPlan,
        *,
        dtype: torch.dtype = torch.bfloat16,
        reservation=None,
    ) -> PreparedTargetWeights:
        """Read and decode a plan on CPU without mutating the shared model."""

        if not dtype.is_floating_point:
            raise TypeError(f"Target computation dtype must be floating, got {dtype}")

        parameter_values = self._load_parameters(
            plan.parameter_sources,
            plan.parameter_groups,
            dtype=dtype,
            reservation=reservation,
        )
        try:
            buffer_values = self._load_buffers(
                plan.buffer_sources,
                plan.buffer_groups,
                dtype=dtype,
                reservation=reservation,
            )
        except Exception:
            parameter_values.clear()
            raise
        prepared = PreparedTargetWeights(
            plan=plan,
            device=torch.device("cpu"),
            dtype=dtype,
            parameter_values=parameter_values,
            buffer_values=buffer_values,
        )
        streaming_logger.opt(lazy=True).debug(
            "weights | materialized | target={} | tensors={} | bytes={} | "
            "device=cpu",
            lambda: plan.name or "<root>",
            lambda: len(parameter_values) + len(buffer_values),
            lambda: prepared.nbytes,
        )
        return prepared

    @contextmanager
    def installed(
        self, prepared: PreparedTargetWeights
    ) -> Generator[nn.Module, None, None]:
        """Install prepared values on the main thread and restore meta state."""

        plan = prepared.plan
        target = plan.target
        if plan.name in self._active_targets:
            prepared.close()
            raise RuntimeError(f"Target {plan.name!r} is already materialized")
        try:
            self._validate_plan_is_current(plan)
        except Exception:
            prepared.close()
            raise

        self._active_targets.add(plan.name)
        auxiliary_parameters = []
        installed_parameters = []
        installed_buffers = []
        runtime_buffers = []
        try:
            if plan.allow_missing_state:
                loaded_parameter_names = {
                    alias
                    for parameter, aliases in plan.parameter_groups
                    if id(parameter) in plan.parameter_sources
                    for alias in aliases
                }
                auxiliary_parameters = self._materialize_missing_parameters(
                    target,
                    device=prepared.device,
                    dtype=prepared.dtype,
                    exclude_parameters=frozenset(loaded_parameter_names),
                )
            if auxiliary_parameters:
                streaming_logger.opt(lazy=True).debug(
                    "weights | auxiliary parameters initialized | target={} | "
                    "count={} | names={}",
                    lambda: plan.name or "<root>",
                    lambda: len(auxiliary_parameters),
                    lambda: [
                        name for name, _ in auxiliary_parameters[:8]
                    ]
                    + (
                        [f"... {len(auxiliary_parameters) - 8} more"]
                        if len(auxiliary_parameters) > 8
                        else []
                    ),
                )
            installed_parameters = self._install_parameters(
                target,
                plan.parameter_groups,
                plan.parameter_sources,
                prepared.parameter_values,
            )
            installed_buffers = self._install_buffers(
                target,
                plan.buffer_groups,
                plan.buffer_sources,
                prepared.buffer_values,
            )
            # Parameters and persistent buffers now own the materialized storage.
            # Keeping the preparation dictionaries alive would retain replaced
            # full-precision weights during compression.
            prepared.release_values()
            runtime_buffers = self._move_runtime_buffers(
                target, plan.runtime_buffer_groups, prepared.device
            )
            reinitialize = getattr(
                self.model, "_reinitialize_non_persistent_buffers", None
            )
            if callable(reinitialize) and any(
                tensor.is_meta for tensor, _ in plan.runtime_buffer_groups
            ):
                reinitialize()
            streaming_logger.debug(
                "weights | installed | target={} | parameters={} | buffers={} | "
                "runtime_buffers={} | device={}",
                plan.name or "<root>",
                len(installed_parameters),
                len(installed_buffers),
                len(runtime_buffers),
                prepared.device,
            )
            yield target
        finally:
            self._restore_meta_parameters(target, installed_parameters)
            self._restore_meta_buffers(target, installed_buffers)
            self._restore_runtime_buffers(target, runtime_buffers)
            self._restore_auxiliary_parameters(target, auxiliary_parameters)
            prepared.close()
            self._active_targets.remove(plan.name)
            streaming_logger.debug(
                "weights | restored meta state | target={}",
                plan.name or "<root>",
            )

    @staticmethod
    def _validate_plan_is_current(plan: TargetLoadPlan) -> None:
        for original, aliases in plan.parameter_groups:
            for alias in aliases:
                owner, name = _owner_and_name(plan.target, alias)
                if owner._parameters.get(name) is not original:
                    raise RuntimeError(
                        f"Prepared target plan for {plan.name!r} is stale at "
                        f"parameter {alias!r}"
                    )
        for original, aliases in plan.buffer_groups:
            for alias in aliases:
                owner, name = _owner_and_name(plan.target, alias)
                if owner._buffers.get(name) is not original:
                    raise RuntimeError(
                        f"Prepared target plan for {plan.name!r} is stale at "
                        f"buffer {alias!r}"
                    )

    @staticmethod
    def _materialize_missing_parameters(
        target: nn.Module,
        *,
        device: torch.device,
        dtype: torch.dtype,
        exclude_parameters: frozenset[str] = frozenset(),
    ) -> list[tuple[str, nn.Parameter]]:
        installed = []
        for name, parameter in target.named_parameters(
            recurse=True, remove_duplicate=False
        ):
            if name in exclude_parameters or not parameter.is_meta:
                continue
            owner, local_name = _owner_and_name(target, name)
            value_dtype = (
                dtype if parameter.dtype.is_floating_point else parameter.dtype
            )
            owner._parameters[local_name] = nn.Parameter(
                torch.zeros(parameter.shape, dtype=value_dtype, device=device),
                requires_grad=False,
            )
            installed.append((name, parameter))
        return installed

    @staticmethod
    def _restore_auxiliary_parameters(
        target: nn.Module, installed: list[tuple[str, nn.Parameter]]
    ) -> None:
        for name, original in installed:
            owner, local_name = _owner_and_name(target, name)
            owner._parameters[local_name] = original

    @staticmethod
    def _group_tensors(
        target: nn.Module, *, parameters: bool
    ) -> list[tuple[torch.Tensor, list[str]]]:
        named = (
            target.named_parameters(recurse=True, remove_duplicate=False)
            if parameters
            else target.named_buffers(recurse=True, remove_duplicate=False)
        )
        groups: dict[int, tuple[torch.Tensor, list[str]]] = {}
        for name, tensor in named:
            identity = id(tensor)
            if identity not in groups:
                groups[identity] = (tensor, [])
            groups[identity][1].append(name)
        return list(groups.values())

    @staticmethod
    def _group_buffers(
        target: nn.Module,
    ) -> tuple[
        list[tuple[torch.Tensor, list[str]]],
        list[tuple[torch.Tensor, list[str]]],
    ]:
        persistent = {}
        runtime = {}
        for module_name, module in target.named_modules():
            for name, tensor in module._buffers.items():
                if tensor is None:
                    continue
                qualified = _join_name(module_name, name)
                destination = (
                    runtime
                    if name in module._non_persistent_buffers_set
                    else persistent
                )
                identity = id(tensor)
                if identity not in destination:
                    destination[identity] = (tensor, [])
                destination[identity][1].append(qualified)
        return list(persistent.values()), list(runtime.values())

    @staticmethod
    def _move_runtime_buffers(
        target: nn.Module,
        groups: list[tuple[torch.Tensor, list[str]]],
        device: torch.device,
    ) -> list[tuple[list[str], torch.Tensor]]:
        moved = []
        for original, aliases in groups:
            for alias in aliases:
                owner, name = _owner_and_name(target, alias)
                owner._buffers[name] = (
                    torch.zeros(
                        original.shape, dtype=original.dtype, device=device
                    )
                    if original.is_meta
                    else original.to(device=device)
                )
            moved.append((aliases, original))
        return moved

    @staticmethod
    def _restore_runtime_buffers(
        target: nn.Module,
        moved: list[tuple[list[str], torch.Tensor]],
    ) -> None:
        for aliases, original in moved:
            for alias in aliases:
                owner, name = _owner_and_name(target, alias)
                owner._buffers[name] = original

    @staticmethod
    def _validate_meta(
        groups: list[tuple[torch.Tensor, list[str]]], kind: str
    ) -> None:
        non_meta = [
            name
            for tensor, names in groups
            if not tensor.is_meta
            for name in names
        ]
        if non_meta:
            raise RuntimeError(
                f"Target {kind}s must be meta before loading; found real tensors: "
                f"{sorted(non_meta)}"
            )

    def _resolve_sources(
        self,
        target_name: str,
        groups: list[tuple[torch.Tensor, list[str]]],
        *,
        parameters: bool,
        allow_missing: bool = False,
        alias_cache: dict[bool, dict[int, list[str]]] | None = None,
    ) -> dict[int, str]:
        resolved = {}
        if alias_cache is None:
            alias_cache = {}
        for tensor, aliases in groups:
            candidates = [_join_name(target_name, alias) for alias in aliases]
            candidates.extend(
                self._tied_weight_sources[name]
                for name in tuple(candidates)
                if name in self._tied_weight_sources
            )
            candidates = list(dict.fromkeys(candidates))
            matches = [
                name for name in candidates if name in self._source_names
            ]
            if not matches:
                if parameters not in alias_cache:
                    alias_cache[parameters] = self._global_tensor_aliases(
                        parameters=parameters
                    )
                candidates.extend(alias_cache[parameters].get(id(tensor), ()))
                candidates = list(dict.fromkeys(candidates))
                matches = [
                    name for name in candidates if name in self._source_names
                ]
            if not matches:
                missing_checkpoint_state = [
                    name for name in candidates if name in self._initial_state_names
                ]
                if missing_checkpoint_state:
                    raise KeyError(
                        "Checkpoint is missing model state "
                        f"{missing_checkpoint_state}. A source-backed parameter "
                        "cannot be initialized implicitly. Check the checkpoint "
                        "key mapping and model configuration. Fused or renamed "
                        "checkpoint tensors require an explicit materializer "
                        "mapping."
                    )
                if allow_missing:
                    continue
                raise KeyError(
                    "No checkpoint tensor matches model tensor aliases "
                    f"{candidates}. Fused or renamed checkpoint tensors require a "
                    "custom mapping and are not supported by TargetWeightLoader."
                )
            if (
                candidates[0] not in self._source_names
                and matches[0] != candidates[0]
            ):
                streaming_logger.debug(
                    "weights | alias resolved | target={} | aliases={} | "
                    "source={}",
                    target_name or "<root>",
                    aliases,
                    matches[0],
                )
            resolved[id(tensor)] = matches[0]
        return resolved

    def _global_tensor_aliases(
        self, *, parameters: bool
    ) -> dict[int, list[str]]:
        named = (
            self.model.named_parameters(recurse=True, remove_duplicate=False)
            if parameters
            else self.model.named_buffers(recurse=True, remove_duplicate=False)
        )
        aliases: dict[int, list[str]] = {}
        for name, tensor in named:
            aliases.setdefault(id(tensor), []).append(name)
        return aliases

    def _validate_shapes(
        self,
        sources: dict[int, str],
        groups: list[tuple[torch.Tensor, list[str]]],
    ) -> None:
        for tensor, _ in groups:
            source_name = sources[id(tensor)]
            metadata = self.source.metadata(source_name)
            source_shape = self.materializer.logical_shape(
                source_name, metadata
            )
            if source_shape != tuple(tensor.shape):
                raise ValueError(
                    f"Checkpoint tensor {source_name!r} has shape {source_shape}; "
                    f"model expects {tuple(tensor.shape)}"
                )

    def _load_buffers(
        self,
        sources: dict[int, str],
        groups: list[tuple[torch.Tensor, list[str]]],
        *,
        dtype: torch.dtype,
        reservation=None,
    ) -> dict[str, torch.Tensor]:
        floating = []
        non_floating = []
        for tensor, _ in groups:
            source_name = sources[id(tensor)]
            if tensor.dtype.is_floating_point:
                floating.append(source_name)
            else:
                non_floating.append(source_name)
        values = materialize_weights(
            self.source,
            floating,
            self.materializer,
            target_dtype=dtype,
            reservation=reservation,
            dtype_policy=self.dtype_policy,
        )
        raw_values = self.source.load_tensors_cpu(non_floating)
        if reservation is not None:
            reservation.commit(
                sum(
                    value.numel() * value.element_size()
                    for value in raw_values.values()
                )
            )
        values.update(raw_values)
        for tensor, _ in groups:
            source_name = sources[id(tensor)]
            value = values[source_name]
            expected_dtype = self._resolved_dtype(
                source_name, self.source.metadata(source_name), dtype, tensor.dtype
            )
            if value.dtype != expected_dtype:
                raise ValueError(
                    f"Buffer {source_name!r} has dtype {value.dtype}; "
                    f"expected {expected_dtype}"
                )
        return values

    def _load_parameters(
        self,
        sources: dict[int, str],
        groups: list[tuple[torch.Tensor, list[str]]],
        *,
        dtype: torch.dtype,
        reservation=None,
    ) -> dict[str, torch.Tensor]:
        floating = []
        non_floating = []
        for tensor, _ in groups:
            source_name = sources[id(tensor)]
            if tensor.dtype.is_floating_point:
                floating.append(source_name)
            else:
                non_floating.append(source_name)
        values = materialize_weights(
            self.source,
            floating,
            self.materializer,
            target_dtype=dtype,
            reservation=reservation,
            dtype_policy=self.dtype_policy,
        )
        raw_values = self.source.load_tensors_cpu(non_floating)
        if reservation is not None:
            reservation.commit(
                sum(
                    value.numel() * value.element_size()
                    for value in raw_values.values()
                )
            )
        values.update(raw_values)
        for tensor, _ in groups:
            source_name = sources[id(tensor)]
            expected_dtype = self._resolved_dtype(
                source_name, self.source.metadata(source_name), dtype, tensor.dtype
            )
            if values[source_name].dtype != expected_dtype:
                raise ValueError(
                    f"Parameter {source_name!r} has dtype "
                    f"{values[source_name].dtype}; expected {expected_dtype}"
                )
        return values

    def _resolved_dtype(
        self,
        source_name: str,
        metadata,
        requested_dtype: torch.dtype,
        declared_dtype: torch.dtype,
    ) -> torch.dtype:
        if not declared_dtype.is_floating_point:
            return declared_dtype
        if self.dtype_policy is None:
            return requested_dtype
        return self.dtype_policy.resolve(
            source_name,
            metadata.dtype,
            fallback_dtype=requested_dtype,
        )

    @staticmethod
    def _install_parameters(
        target: nn.Module,
        groups: list[tuple[torch.Tensor, list[str]]],
        sources: dict[int, str],
        values: dict[str, torch.Tensor],
    ) -> list[tuple[list[str], bool, torch.dtype]]:
        installed = []
        for original, aliases in groups:
            parameter = nn.Parameter(
                values[sources[id(original)]], requires_grad=False
            )
            for alias in aliases:
                owner, name = _owner_and_name(target, alias)
                owner._parameters[name] = parameter
            installed.append(
                (
                    aliases,
                    False,
                    original.dtype,
                    tuple(original.shape),
                )
            )
        return installed

    @staticmethod
    def _install_buffers(
        target: nn.Module,
        groups: list[tuple[torch.Tensor, list[str]]],
        sources: dict[int, str],
        values: dict[str, torch.Tensor],
    ) -> list[tuple[list[str], tuple[int, ...], torch.dtype]]:
        installed = []
        for original, aliases in groups:
            value = values[sources[id(original)]]
            for alias in aliases:
                owner, name = _owner_and_name(target, alias)
                owner._buffers[name] = value
            installed.append((aliases, tuple(original.shape), original.dtype))
        return installed

    @staticmethod
    def _restore_meta_parameters(
        target: nn.Module,
        installed: list[
            tuple[list[str], bool, torch.dtype, tuple[int, ...]]
        ],
    ) -> None:
        for aliases, requires_grad, dtype, shape in installed:
            meta = nn.Parameter(
                torch.empty(shape, dtype=dtype, device="meta"),
                requires_grad=requires_grad,
            )
            for alias in aliases:
                alias_owner, alias_name = _owner_and_name(target, alias)
                alias_owner._parameters[alias_name] = meta

    @staticmethod
    def _restore_meta_buffers(
        target: nn.Module,
        installed: list[tuple[list[str], tuple[int, ...], torch.dtype]],
    ) -> None:
        for aliases, shape, dtype in installed:
            meta = torch.empty(shape, dtype=dtype, device="meta")
            for alias in aliases:
                owner, name = _owner_and_name(target, alias)
                owner._buffers[name] = meta
