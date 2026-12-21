import operator
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.fx import Graph

from llmcompressor.modeling.moe.routing import group_expert_routes, select_expert_routes
from llmcompressor.pipelines.sequential.helpers import Subgraph
from llmcompressor.streaming.activations import InMemoryBoundaryActivationStore
from llmcompressor.streaming.admission import DeviceMemoryBudget
from llmcompressor.streaming.loading.host_memory import HostMemoryBudget
from llmcompressor.streaming.parallel.output_projection import (
    ExpertOutputProjection,
    PreparedOutputProjection,
    ProjectedExpertOutput,
    consume_projected_expert_output,
)
from llmcompressor.streaming.parallel.region import ExpertRegionGraph
from llmcompressor.streaming.pipeline import _boundary_nbytes, _boundary_token_count


class ProjectionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList(
            [nn.Linear(3, 3, bias=False) for _index in range(4)]
        )


def make_projection(*, alias=False, logits=False):
    model = ProjectionModel()
    graph = Graph()
    hidden = graph.placeholder("hidden")
    weights = graph.placeholder("weights")
    indices = graph.placeholder("indices")
    outputs = {"hidden": hidden, "weights": weights, "indices": indices}
    for index in range(4):
        outputs[f"raw_{index}"] = graph.call_module(f"experts.{index}", (hidden,))
    graph.output(outputs)
    plan = SimpleNamespace(is_expert=lambda name: name.startswith("experts."))
    producer = ExpertRegionGraph.build(
        model, plan, (Subgraph(graph, {"hidden", "weights", "indices"}, set()),)
    )
    graph = Graph()
    hidden = graph.placeholder("hidden")
    weights = graph.placeholder("weights")
    indices = graph.placeholder("indices")
    raw = [graph.placeholder(f"raw_{index}") for index in range(4)]
    if logits:
        probabilities = graph.call_function(torch.softmax, (weights, -1))
        selected = graph.call_method("topk", (probabilities, 2), {"dim": -1})
        weights = graph.call_function(operator.getitem, (selected, 0))
        indices = graph.call_function(operator.getitem, (selected, 1))
    grouped = graph.call_function(group_expert_routes, (weights, indices, 4))
    output = graph.call_function(torch.zeros_like, (hidden,))
    for index in range(4):
        route = graph.call_function(select_expert_routes, (grouped, index))
        rows = graph.call_function(operator.getitem, (route, 0))
        scales = graph.call_function(operator.getitem, (route, 1))
        selected = graph.call_function(operator.getitem, (raw[index], rows))
        weighted = graph.call_function(operator.mul, (selected, scales))
        output = graph.call_method("index_add", (output, 0, rows, weighted))
    graph.output({"result": output, **({"alias": raw[0]} if alias else {})})
    consumer = Subgraph(
        graph,
        {"hidden", "weights", "indices", *(f"raw_{index}" for index in range(4))},
        set(),
    )
    projection = ExpertOutputProjection.build(producer, graph, (consumer,))
    return model, producer, consumer, projection


def host_budget(available=2**20):
    return HostMemoryBudget(
        safety_reserve_bytes=0,
        system_available=lambda: available,
        cgroup_available=lambda: None,
    )


def values():
    return {
        "hidden": torch.arange(24, dtype=torch.float32).reshape(8, 3) / 24,
        "indices": torch.tensor(
            [[0, 0], [1, 2], [1, 1], [3, 0], [2, 2], [3, 1], [0, 2], [3, 3]]
        ),
        "weights": torch.full((8, 2), 0.5),
    }


@pytest.mark.parametrize("logits", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_projection_matches_original_routed_outputs_and_keeps_full_forward(
    device, logits
):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    model, producer, consumer, projection = make_projection(logits=logits)
    data = values()
    if logits:
        data["weights"] = torch.arange(32, dtype=torch.float32).reshape(8, 4) / 16
    boundaries = InMemoryBoundaryActivationStore()
    boundaries.put(0, 0, data)
    profile = SimpleNamespace(
        batch_counts={f"experts.{index}": (8,) for index in range(4)}
    )
    budget = host_budget()
    cache = projection.prepare(
        model,
        boundaries,
        0,
        (0,),
        profile,
        budget,
        DeviceMemoryBudget(available_bytes=2**20, safety_reserve_fraction=0),
        device,
    )
    assert cache is not None
    model.to(device)
    inputs = {name: tensor.to(device) for name, tensor in data.items()}
    with torch.no_grad():
        output = producer.graph
        assert sum(node.op == "call_module" for node in output.nodes) == 4
        dense = {
            f"raw_{index}": expert(inputs["hidden"])
            for index, expert in enumerate(model.experts)
        }
        assert all(tensor.shape[0] == 8 for tensor in dense.values())
        expected = consumer.forward(model, **inputs, **dense)["result"]
        projected = {}
        for index in range(4):
            name = f"experts.{index}"
            frame = cache.frame(name, ((0, 0),), (8,))
            selected = frame.project(dense[f"raw_{index}"])
            projected[f"raw_{index}"] = ProjectedExpertOutput(selected)
        projection.apply()
        actual = consumer.forward(model, **inputs, **projected)["result"]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    cache.close()
    assert not budget._reservations


def test_projection_skips_expert_outputs_that_escape_as_aliases():
    _model, _producer, _consumer, projection = make_projection(alias=True)
    assert projection is not None
    assert "experts.0" not in projection.replacements
    assert len(projection.replacements) == 3


def test_projection_preserves_sparse_row_order_across_split_dispatches():
    rows = torch.tensor([6, 1, 6, 0])
    cache = PreparedOutputProjection({(0, "expert"): rows}, [])
    data = torch.arange(21).reshape(7, 3)
    frame = cache.frame("expert", ((0, 0), (0, 3)), (3, 4))
    projected = frame.project(data)
    positions = torch.cat(frame.positions)
    restored = projected.index_select(0, positions.argsort(stable=True))
    torch.testing.assert_close(restored, data[rows], rtol=0, atol=0)
    assert cache.maximum_rows("expert", 3, (0,), (7,)) == 2


def test_projection_route_cache_admission_failure_keeps_tensor_fallback():
    model, _producer, consumer, projection = make_projection()
    data = values()
    boundaries = InMemoryBoundaryActivationStore()
    boundaries.put(0, 0, data)
    budget = host_budget(1)
    cache = projection.prepare(
        model,
        boundaries,
        0,
        (0,),
        SimpleNamespace(batch_counts={f"experts.{index}": (8,) for index in range(4)}),
        budget,
        DeviceMemoryBudget(available_bytes=2**20, safety_reserve_fraction=0),
        "cpu",
    )
    assert cache is None
    assert not budget._reservations
    dense = {
        f"raw_{index}": expert(data["hidden"])
        for index, expert in enumerate(model.experts)
    }
    expected = consumer.forward(model, **data, **dense)["result"]
    projection.apply()
    torch.testing.assert_close(
        consumer.forward(model, **data, **dense)["result"], expected, rtol=0, atol=0
    )


def test_projected_output_checks_row_count_without_changing_tensor_indexing():
    tensor = torch.arange(12).reshape(4, 3)
    rows = torch.tensor([3, 0, 3])
    selected = ProjectedExpertOutput(tensor[rows])
    assert consume_projected_expert_output(selected, rows) is selected.values
    torch.testing.assert_close(
        consume_projected_expert_output(tensor, rows), tensor[rows]
    )
    with pytest.raises(RuntimeError, match="row count changed"):
        consume_projected_expert_output(selected, torch.tensor([0]))


def test_projected_output_preserves_logical_tokens_and_physical_byte_accounting():
    value = ProjectedExpertOutput(torch.ones(2, 4), (128, 4))
    assert _boundary_token_count({"expert": value}) == 128
    assert _boundary_token_count({"expert": value}, max_sequence_length=64) == 64
    assert _boundary_nbytes({"expert": value}) == 32
