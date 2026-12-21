import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.fx import Graph

from llmcompressor.pipelines.sequential.helpers import get_node_roots, partition_graph
from llmcompressor.streaming import (
    DiskBoundaryActivationStore,
    InMemoryBoundaryActivationStore,
    SafetensorsWeightSource,
    build_meta_model,
)
from llmcompressor.streaming.loading import SubgraphWeightSession


class ModuleAttributeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(4, 4)
        self.second = nn.Linear(4, 4)
        self.conv = nn.Conv1d(1, 1, 1)


def convolution(module, value):
    return module(value.unsqueeze(1)).squeeze(1)


def partitioned_graph(model):
    graph = Graph()
    value = graph.placeholder("value")
    conv = graph.get_attr("conv")
    first = graph.call_module("first", (value,))
    first_conv = graph.call_function(convolution, (conv, first))
    second = graph.call_module("second", (first_conv,))
    second_conv = graph.call_function(convolution, (conv, second))
    output = graph.output({"result": second_conv})
    return partition_graph(
        model,
        [[value, conv], [first, first_conv], [second, second_conv, output]],
    )


@pytest.mark.parametrize("storage", ["memory", "disk"])
def test_module_attributes_are_rebound_without_entering_activation_storage(
    tmp_path, storage
):
    model = ModuleAttributeModel()
    data = torch.randn(2, 4)
    expected = convolution(
        model.conv, model.second(convolution(model.conv, model.first(data)))
    )
    subgraphs = partitioned_graph(model)
    store = (
        InMemoryBoundaryActivationStore()
        if storage == "memory"
        else DiskBoundaryActivationStore(tmp_path / "boundaries")
    )
    values = {"value": data}
    for boundary, subgraph in enumerate(subgraphs):
        assert "conv" not in subgraph.input_names
        values.update(
            subgraph.forward(
                model, **{name: values[name] for name in subgraph.input_names}
            )
        )
        assert all(not isinstance(value, nn.Module) for value in values.values())
        store.put(boundary, 0, values)
        values = store.get(boundary, 0)
    torch.testing.assert_close(values["result"], expected)
    for subgraph in subgraphs[1:]:
        assert any(
            node.op == "get_attr" and node.target == "conv"
            for node in subgraph.graph.nodes
        )


def test_rebound_module_attributes_keep_checkpoint_weight_ownership(tmp_path):
    reference = ModuleAttributeModel()
    checkpoint = tmp_path / "model.safetensors"
    save_file(reference.state_dict(), checkpoint)
    model = build_meta_model(ModuleAttributeModel)
    session = SubgraphWeightSession(model, SafetensorsWeightSource(checkpoint))
    subgraphs = partitioned_graph(model)
    data = torch.randn(2, 4)
    expected = convolution(
        reference.conv,
        reference.second(convolution(reference.conv, reference.first(data))),
    )
    assert session.plan(subgraphs[0]).module_names == ()
    assert "conv" not in subgraphs[0].submodule_dict(model)
    values = {"value": data}
    for subgraph in subgraphs:
        plan = session.plan(subgraph)
        if any(node.op == "call_module" for node in subgraph.graph.nodes):
            assert "conv" in plan.module_names
            assert "conv" in subgraph.submodule_dict(model)
        with session.loaded_plan(plan, device="cpu", dtype=torch.float32):
            values.update(
                subgraph.forward(
                    model, **{name: values[name] for name in subgraph.input_names}
                )
            )
        assert all(parameter.is_meta for parameter in model.parameters())
    torch.testing.assert_close(values["result"], expected)


def test_module_attribute_roots_preserve_tensor_attribute_semantics():
    model = ModuleAttributeModel()
    graph = Graph()
    module = graph.get_attr("conv")
    weight = graph.get_attr("conv.weight")
    assert get_node_roots(module, model) == ["conv"]
    assert get_node_roots(weight, model) == []
