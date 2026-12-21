"""Reusable execution plans for sequential model calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from loguru import logger
from torch import nn

from llmcompressor.utils.pytorch.module import infer_sequential_targets

from .helpers import (
    Subgraph,
    _match_sequential_targets,
    find_modules_outside_subgraphs,
    get_sequential_ancestors,
    trace_subgraphs,
)

__all__ = ["SequentialExecutionPlan", "trace_sequential_plan"]


@dataclass(frozen=True)
class SequentialExecutionPlan:
    """The ordered subgraphs and targets used by sequential calibration."""

    subgraphs: tuple[Subgraph, ...]
    target_names: tuple[str, ...]
    target_subgraph_indices: tuple[int, ...]
    persistent_module_names: tuple[str, ...] = ()

    def target_name(self, subgraph_index: int) -> str | None:
        try:
            target_index = self.target_subgraph_indices.index(subgraph_index)
        except ValueError:
            return None
        return self.target_names[target_index]


def trace_sequential_plan(
    model: nn.Module,
    sample_input: dict[str, Any],
    sequential_targets: str | Sequence[str] | None = None,
    tracing_ignore: Sequence[str] = (),
    targets_per_subgraph: int = 1,
) -> SequentialExecutionPlan:
    """Trace the same execution graph used by the oneshot sequential pipeline."""

    patterns = infer_sequential_targets(model, sequential_targets)
    if isinstance(patterns, str):
        patterns = [patterns]
    subgraphs = trace_subgraphs(
        model,
        sample_input,
        list(patterns),
        list(tracing_ignore),
        targets_per_subgraph,
    )
    matched_names = _match_sequential_targets(model, patterns)
    matched = set(matched_names)
    target_names = []
    target_indices = []
    covered_modules = set()
    for index, subgraph in enumerate(subgraphs):
        subgraph_targets = set()
        for node in subgraph.graph.nodes:
            if node.op != "call_module":
                continue
            module = model.get_submodule(node.target)
            covered_modules.update(module.modules())
            if module in matched and module not in subgraph_targets:
                target_names.append(matched_names[module])
                target_indices.append(index)
                subgraph_targets.add(module)

    uncovered_target_names = [
        name for module, name in matched_names.items() if module not in covered_modules
    ]
    if uncovered_target_names:
        preview_size = 10
        preview = ", ".join(uncovered_target_names[:preview_size])
        if len(uncovered_target_names) > preview_size:
            preview += f", ... (+{len(uncovered_target_names) - preview_size} more)"
        logger.warning(
            "Sequential tracing left "
            f"{len(uncovered_target_names)}/{len(matched_names)} matched target "
            "modules "
            "outside all subgraphs: "
            f"{preview}. Calls hidden inside autowrapped or data-dependent control "
            "flow are not represented as call_module nodes. Uncovered modules will "
            "not receive sequential boundary updates. "
            "Use a trace-visible parent target or pipeline='independent'."
        )

    if not target_names:
        raise ValueError("Sequential tracing did not produce any target subgraphs")
    ancestors = get_sequential_ancestors(model, matched)
    persistent_module_names = tuple(
        name
        for name, module in find_modules_outside_subgraphs(model, subgraphs).items()
        if module not in ancestors and module._parameters
    )
    return SequentialExecutionPlan(
        subgraphs=tuple(subgraphs),
        target_names=tuple(target_names),
        target_subgraph_indices=tuple(target_indices),
        persistent_module_names=persistent_module_names,
    )
