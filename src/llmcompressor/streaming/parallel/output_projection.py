"""Project independently calibrated expert outputs before host offload."""

from __future__ import annotations

import operator
from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch.fx import Graph, Node
from torch.fx.node import map_arg

from llmcompressor.modeling.moe.routing import (
    group_expert_routes,
    select_expert_routes,
)
from llmcompressor.pipelines.sequential.helpers import Subgraph

from ..activations.store import _move, _tensors
from ..admission import DeviceMemoryError
from ..loading.host_memory import HostMemoryError


@dataclass(frozen=True)
class ProjectedExpertOutput:
    values: torch.Tensor
    full_shape: tuple[int, ...] | None = None


def consume_projected_expert_output(value, rows):
    if isinstance(value, ProjectedExpertOutput):
        if value.values.shape[0] != rows.numel():
            raise RuntimeError("Projected expert output row count changed")
        return value.values
    return operator.getitem(value, rows)


_ROUTE_FUNCTIONS = {
    operator.getitem,
    operator.eq,
    torch.eq,
    torch.where,
    torch.softmax,
    functional.softmax,
    torch.topk,
    torch.sum,
    torch.ones_like,
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    operator.neg,
    getattr,
    group_expert_routes,
    select_expert_routes,
}
_ROUTE_METHODS = {
    "to",
    "float",
    "sum",
    "view",
    "reshape",
    "flatten",
    "unsqueeze",
    "squeeze",
    "transpose",
    "permute",
    "contiguous",
    "div",
    "size",
    "dim",
    "softmax",
    "topk",
    "type_as",
}


class _UnsupportedProjection(Exception):
    pass


@dataclass(frozen=True)
class OutputProjectionFrame:
    indices: torch.Tensor
    lengths: tuple[int, ...]
    positions: tuple[torch.Tensor, ...]

    def project(self, output):
        indices = self.indices.to(device=output.device)
        return output.index_select(0, indices)


class PreparedOutputProjection:
    def __init__(self, rows, reservations):
        self.rows = rows
        self.reservations = reservations
        self.names = {name for _batch, name in rows}

    def close(self):
        self.rows.clear()
        self.names.clear()
        for reservation in self.reservations:
            reservation.close()
        self.reservations.clear()

    def maximum_rows(self, name, capacity, batches, counts):
        indices = []
        offset = 0
        for batch, count in zip(batches, counts):
            indices.append(self.rows[batch, name].to(torch.int64) + offset)
            offset += count
        combined = torch.cat(indices)
        if not combined.numel():
            return 0
        dispatches = combined.div(capacity, rounding_mode="floor")
        _dispatches, sizes = torch.unique(dispatches, return_counts=True)
        return sizes.max().item()

    def frame(self, name, segments, lengths):
        indices, projected_lengths, positions = [], [], []
        output_offset = 0
        for (batch, offset), length in zip(segments, lengths):
            rows = self.rows[batch, name]
            selected = (rows >= offset) & (rows < offset + length)
            indices.append(rows[selected].to(torch.int64) - offset + output_offset)
            positions.append(torch.arange(rows.numel(), dtype=torch.int64)[selected])
            projected_lengths.append(indices[-1].numel())
            output_offset += length
        return OutputProjectionFrame(
            torch.cat(indices),
            tuple(projected_lengths),
            tuple(positions),
        )


class ExpertOutputProjection:
    def __init__(self, query, replacements):
        self.query = query
        self.replacements = replacements
        self.metadata_inputs = {
            str(node.target)
            for node in query.graph.nodes
            if (
                node.op == "placeholder"
                and node.users
                and all(
                    (
                        user.op == "call_function"
                        and user.target is getattr
                        and len(user.args) >= 2
                        and user.args[1] in ("shape", "dtype")
                    )
                    or (
                        user.op == "call_method" and str(user.target) in ("size", "dim")
                    )
                    for user in node.users
                )
            )
        }

    @classmethod
    def build(cls, producer, consumer, consumer_subgraphs):
        outputs = producer.graph.find_nodes(op="output")[0].args[0]
        calls = set(producer.calls)
        aliases = {}
        for node in consumer.nodes:
            source = outputs.get(str(node.target))
            if (
                node.op == "placeholder"
                and isinstance(source, Node)
                and source in calls
            ):
                call = outputs[str(node.target)]
                aliases.setdefault(call, []).append(node)
        query = Graph()
        copied = {}
        external = {}

        def copy_node(node):
            if node in copied:
                return copied[node]
            if node.op == "placeholder":
                name = str(node.target)
                source = outputs.get(name)
                if source is not None and source is not node:
                    result = copy_node(source)
                elif name in producer.input_names:
                    if name not in external:
                        external[name] = query.placeholder(name)
                    result = external[name]
                else:
                    raise _UnsupportedProjection()
            elif node.op == "call_function" and node.target in _ROUTE_FUNCTIONS:
                if node.target is getattr and (
                    len(node.args) < 2
                    or node.args[1] not in ("shape", "dtype", "device")
                ):
                    raise _UnsupportedProjection()
                result = query.node_copy(node, copy_node)
            elif node.op == "call_method" and str(node.target) in _ROUTE_METHODS:
                result = query.node_copy(node, copy_node)
            else:
                raise _UnsupportedProjection()
            copied[node] = result
            return result

        selected = {}
        replacements = {}
        for call in producer.calls:
            placeholders = aliases.get(call, ())
            if not placeholders:
                continue
            output_names = {name for name, value in outputs.items() if value is call}
            nested = set()
            for value in outputs.values():
                if value is not call:
                    map_arg(value, nested.add)
            if (
                call in nested
                or any(user.op != "output" for user in call.users)
                or output_names != {str(node.target) for node in placeholders}
            ):
                continue
            if len(placeholders) != 1:
                continue
            placeholder = placeholders[0]
            users = tuple(placeholder.users)
            if len(users) != 1:
                continue
            user = users[0]
            if (
                user.op != "call_function"
                or user.target is not operator.getitem
                or len(user.args) != 2
                or user.args[0] is not placeholder
                or not isinstance(user.args[1], Node)
                or user.kwargs
            ):
                continue
            originals = [
                (subgraph, node)
                for subgraph in consumer_subgraphs
                for node in subgraph.graph.nodes
                if (
                    node.name == user.name
                    and node.op == "call_function"
                    and node.target is operator.getitem
                    and len(node.args) == 2
                    and isinstance(node.args[0], Node)
                    and node.args[0].op == "placeholder"
                    and str(node.args[0].target) == str(placeholder.target)
                )
            ]
            if len(originals) != 1:
                continue
            try:
                rows = copy_node(user.args[1])
            except _UnsupportedProjection:
                continue
            name = str(call.target)
            selected[name] = rows
            replacements[name] = originals[0]
        if not selected:
            return None
        output = query.output(selected)
        required = {output}
        pending = [output]
        while pending:
            for dependency in pending.pop().all_input_nodes:
                if dependency not in required:
                    required.add(dependency)
                    pending.append(dependency)
        for node in reversed(tuple(query.nodes)):
            if node not in required:
                query.erase_node(node)
        query.lint()
        return cls(
            Subgraph(
                query,
                input_names={
                    str(node.target) for node in query.nodes if node.op == "placeholder"
                },
                consumed_names=set(),
            ),
            replacements,
        )

    def apply(self):
        for subgraph, node in self.replacements.values():
            node.target = consume_projected_expert_output
            subgraph._code = None

    def metadata(self, values):
        environment = {}
        storages = {}
        largest = 0
        index_bound = 0
        for node in self.query.graph.nodes:
            if node.op == "placeholder":
                result = values[str(node.target)]
            else:
                args, kwargs = map_arg(
                    (node.args, node.kwargs), environment.__getitem__
                )
                if node.op == "call_function":
                    result = node.target(*args, **kwargs)
                elif node.op == "call_method":
                    result = getattr(args[0], str(node.target))(*args[1:], **kwargs)
                elif node.op == "output":
                    return (args[0], sum(storages.values()) + 32 * largest, index_bound)
                else:
                    raise _UnsupportedProjection()
            environment[node] = result
            total = 0
            for tensor in _tensors(result):
                storage = tensor.untyped_storage()
                storages[storage._cdata] = storage.nbytes()
                total += tensor.nbytes
                if tensor.dtype in (torch.int32, torch.int64):
                    elements = max(
                        tensor.numel(), storage.nbytes() // tensor.element_size()
                    )
                    index_bound = max(index_bound, 8 * elements)
            largest = max(largest, total)
        raise _UnsupportedProjection()

    def prepare(
        self,
        model,
        boundaries,
        boundary,
        batches,
        profile,
        host_budget,
        device_budget,
        device,
    ):
        if not boundaries.routing_inputs_are_borrowed:
            return None
        reservations = []
        rows = {}
        disabled = set()
        names = tuple(self.replacements)
        gpu_active = False
        try:
            for position, batch in enumerate(batches):
                metadata = boundaries.execution_metadata(
                    boundary, batch, self.query.input_names
                )
                try:
                    indices_metadata, working_bytes, index_bound = self.metadata(
                        metadata.values
                    )
                except (RuntimeError, NotImplementedError, _UnsupportedProjection):
                    raise _UnsupportedProjection() from None
                supported = {
                    name: indices
                    for name, indices in indices_metadata.items()
                    if (
                        isinstance(indices, torch.Tensor)
                        and indices.ndim == 1
                        and indices.dtype in (torch.int32, torch.int64)
                    )
                }
                if not supported:
                    raise _UnsupportedProjection()
                bound = sum(
                    max(indices.untyped_storage().nbytes(), index_bound)
                    for indices in supported.values()
                )
                required = 2 * bound + 1024 * len(names)
                if torch.device(device).type == "cpu":
                    required += working_bytes + 2 * bound
                reservation = host_budget.reserve(
                    f"expert output projection routes batch {batch}", required
                )
                reservations.append(reservation)
                value = boundaries.read_for_routing(
                    boundary, batch, self.query.input_names
                )
                with (
                    device_budget.reserve(
                        "expert output projection routing",
                        working_bytes + 2 * bound,
                        device=device,
                    ),
                    torch.no_grad(),
                ):
                    gpu_active = torch.device(device).type == "cuda"
                    inputs = _move(
                        {
                            name: value[name]
                            for name in self.query.input_names
                            if name not in self.metadata_inputs
                        },
                        torch.device(device),
                    )
                    inputs.update({name: value[name] for name in self.metadata_inputs})
                    selected = self.query.forward(model, **inputs)
                    supported_names = tuple(supported)
                    lengths = tuple(selected[name].numel() for name in supported_names)
                    combined = torch.cat(
                        [
                            selected[name].to(dtype=torch.int64).reshape(-1)
                            for name in supported_names
                        ]
                    ).to("cpu")
                    selected = dict(zip(supported_names, combined.split(lengths)))
                    del inputs, combined
                    gpu_active = False
                storages = {}
                for name, indices in selected.items():
                    count = profile.batch_counts[name][position]
                    if (
                        not isinstance(indices, torch.Tensor)
                        or indices.device.type != "cpu"
                        or indices.layout != torch.strided
                        or indices.dtype not in (torch.int32, torch.int64)
                        or indices.ndim != 1
                        or (
                            indices.numel()
                            and (
                                (indices < 0).any().item()
                                or (indices >= count).any().item()
                            )
                        )
                    ):
                        disabled.add(name)
                        continue
                    rows[batch, name] = indices
                    storage = indices.untyped_storage()
                    storages[storage.data_ptr()] = storage.nbytes()
                reservation.commit(sum(storages.values()) + 1024 * len(selected))
                reservation.release_reserved(reservation.reserved_bytes)
            rows = {
                key: indices for key, indices in rows.items() if key[1] not in disabled
            }
            if not rows:
                raise _UnsupportedProjection()
            workspace = host_budget.reserve(
                "expert output projection index workspace",
                64 * sum(indices.numel() for indices in rows.values()),
            )
            reservations.append(workspace)
        except (
            HostMemoryError,
            DeviceMemoryError,
            _UnsupportedProjection,
        ):
            rows.clear()
            for reservation in reservations:
                reservation.close()
            return None
        except BaseException:
            try:
                if gpu_active:
                    torch.cuda.synchronize(device)
            finally:
                rows.clear()
                for reservation in reservations:
                    reservation.close()
            raise
        return PreparedOutputProjection(rows, reservations)
