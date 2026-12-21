import operator
import os
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from threading import Event, current_thread
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.fx import Graph

from llmcompressor.core import LifecycleCallbacks, create_session
from llmcompressor.modeling.moe.routing import group_expert_routes, select_expert_routes
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.utils.hooks import HooksMixin
from llmcompressor.pipelines.sequential.helpers import (
    INVOKED_SUBMODULES_META_KEY,
    Subgraph,
    partition_graph,
)
from llmcompressor.pipelines.sequential.plan import SequentialExecutionPlan
from llmcompressor.recipe import Recipe
from llmcompressor.streaming.activations import (
    DiskBoundaryActivationStore,
    InMemoryBoundaryActivationStore,
)
from llmcompressor.streaming.admission import DeviceMemoryBudget, DeviceMemoryError
from llmcompressor.streaming.artifacts import ArtifactStore
from llmcompressor.streaming.checkpoint import (
    DirectSafetensorsWriter,
    SafetensorsWeightSource,
)
from llmcompressor.streaming.gptq_adapter import GPTQStreamingMemoryAdapter
from llmcompressor.streaming.loading import (
    HostMemoryBudget,
    HostMemoryError,
    SubgraphWeightSession,
    TargetWeightLoader,
    build_meta_model,
)
from llmcompressor.streaming.materialization import CastWeightMaterializer
from llmcompressor.streaming.memory_adapters import (
    get_modifier_memory_adapter,
    modifier_calibration_context,
)
from llmcompressor.streaming.parallel.expert import ExpertParallelPlan
from llmcompressor.streaming.parallel.load_balance import ResidentWindow
from llmcompressor.streaming.parallel.region import (
    ExpertRegionGraph,
    UnsupportedExpertRegion,
    _admit_runtime_window,
    _ExpertInputCache,
    _ExpertOutputBatch,
    _output_storage_bytes,
    _select_destination_output,
    coalesce_expert_regions,
    execute_expert_region,
    profile_expert_region,
)
from llmcompressor.streaming.parallel.route_cache import ExpertRouteCache
from llmcompressor.streaming.pipeline import (
    _build_expert_region_for_group,
    run_subgraph_streaming_pipeline,
)
from llmcompressor.streaming.tracing import (
    TracedBoundaryAdapter,
    _split_target_subgraph,
)
from llmcompressor.utils.helpers import DisableQuantization


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(4, 8, bias=False)
        self.down = nn.Linear(8, 4, bias=False)

    def forward(self, hidden, scales=None):
        output = self.down(self.up(hidden).relu())
        return output if scales is None else output * scales


class MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList([Expert() for _index in range(4)])


def subgraph(route_op=None, *, skip_output=False, hidden_name="hidden"):
    graph = Graph()
    hidden = graph.placeholder(hidden_name)
    indices = graph.placeholder("indices")
    input_names = {hidden_name, "indices"}
    if route_op is not None:
        weights = graph.placeholder("weights")
        grouped = graph.call_function(route_op, (weights, indices, 4))
        input_names.add("weights")
    output = graph.call_function(torch.zeros_like, (hidden,))
    for index in range(4):
        if route_op is not None:
            selected = graph.call_function(select_expert_routes, (grouped, index))
            rows = graph.call_function(operator.getitem, (selected, 0))
            scales = graph.call_function(operator.getitem, (selected, 1))
        else:
            selected = graph.call_function(operator.eq, (indices, index))
            matches = graph.call_function(torch.where, (selected,))
            rows = graph.call_function(operator.getitem, (matches, 0))
        inputs = graph.call_method("index_select", (hidden, 0, rows))
        args = (inputs, scales) if route_op is not None else (inputs,)
        result = graph.call_module(f"experts.{index}", args)
        graph.call_method("index_add_", (output, 0, rows, result))
    outputs = {"result": output}
    if skip_output:
        outputs["skip"] = graph.call_function(torch.neg, (output,))
    graph.output(outputs)
    return Subgraph(graph, input_names, input_names)


def values():
    generator = torch.Generator().manual_seed(14)
    return [
        {
            "hidden": torch.randn(10, 4, generator=generator),
            "indices": torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 2, 2]),
        },
        {
            "hidden": torch.randn(7, 4, generator=generator),
            "indices": torch.tensor([0, 0, 0, 0, 1, 1, 2]),
        },
    ]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_expert_input_cache_preserves_views_aliases_and_call_isolation(device):
    cache = _ExpertInputCache(max_bytes=128, device=torch.device(device))
    source = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    entries = [((source[:2], source[:2]), {})]
    key = cache.key(entries)
    shared = source[:2].to(device, copy=True)
    first = cache.store(key, entries, ((shared, shared), {}))
    assert first[0][0] is first[0][1]
    first[0][0].add_(10)
    equivalent = [((source[:2], source[:2]), {})]
    second = cache.get(cache.key(equivalent))
    assert second[0][0] is second[0][1]
    torch.testing.assert_close(second[0][0], source[:2].to(device))
    assert cache.key([((source[1:], source[1:]), {})]) != key
    assert cache.key([((source[:2], source[:2]), {"flag": True})]) != key
    assert cache.hits == 1
    assert cache.nbytes == shared.untyped_storage().nbytes()
    cache.close()
    assert not cache.entries
    assert cache.nbytes == 0


def test_expert_input_cache_does_not_retain_oversized_inputs():
    cache = _ExpertInputCache(max_bytes=1, device=torch.device("cpu"))
    entries = [((torch.ones(4),), {})]
    value = ((torch.ones(4),), {})
    assert cache.store(cache.key(entries), entries, value) is value
    assert cache.get(cache.key(entries)) is None
    assert not cache.entries
    assert cache.nbytes == 0


@pytest.mark.parametrize(
    "max_bytes,max_outputs,expected_flushes",
    [(128, 2, 3), (64, 32, 3), (48, 32, 5), (0, 32, 5)],
)
def test_expert_output_batches_bound_retention(
    max_bytes, max_outputs, expected_flushes
):
    received = []
    host = HostMemoryBudget(
        system_available=lambda: 2**20, cgroup_available=lambda: None
    )
    with _ExpertOutputBatch(
        max_bytes=max_bytes,
        max_outputs=max_outputs,
        host_budget=host,
        owner="test",
    ) as outputs:
        for index in range(5):
            outputs.append(torch.full((4,), index), received.append)
            assert outputs.pending_bytes <= max_bytes
            assert len(outputs.pending) < max_outputs
    assert outputs.flushes == expected_flushes
    assert not outputs.pending
    assert not host._reservations
    for index, output in enumerate(received):
        torch.testing.assert_close(output, torch.full((4,), index))


def test_expert_output_batch_discards_failed_phase():
    received = []
    with pytest.raises(RuntimeError, match="forward failed"):
        with _ExpertOutputBatch(
            max_bytes=1024, host_budget=None, owner="test"
        ) as outputs:
            outputs.append(torch.ones(4), received.append)
            raise RuntimeError("forward failed")
    assert not received
    assert not outputs.pending
    assert outputs.pending_bytes == 0


def test_expert_output_batch_falls_back_when_host_staging_is_rejected(monkeypatch):
    import llmcompressor.streaming.parallel.region as region

    def reject_staging(*args, **kwargs):
        raise HostMemoryError("staging unavailable")

    monkeypatch.setattr(region, "transfer_tree_to_cpu", reject_staging)
    received = []
    expected = [torch.randn(4), torch.randn(4)]
    with _ExpertOutputBatch(
        max_bytes=1024, host_budget=None, owner="test"
    ) as outputs:
        for value in expected:
            outputs.append(value, received.append)

    assert outputs.flushes == 1
    assert not outputs.pending
    for output, value in zip(received, expected):
        torch.testing.assert_close(output, value)


def test_expert_output_batch_grows_from_actual_output_size():
    received = []
    budget = DeviceMemoryBudget(available_bytes=64, safety_reserve_fraction=0)
    with _ExpertOutputBatch(
        host_budget=None,
        owner="test",
        device_budget=budget,
        device="cpu",
    ) as outputs:
        outputs.append(torch.ones(4), received.append)
        outputs.append(torch.ones(4), received.append)
        assert outputs.max_bytes == 32
        assert outputs.pending_bytes == 32
        outputs.append(torch.ones(4), received.append)
        assert outputs.max_bytes == 64
        assert outputs.pending_bytes == 48

    assert outputs.flushes == 1
    assert not budget._reservations
    assert len(received) == 3


def test_expert_output_batch_flushes_when_growth_exceeds_budget():
    received = []
    budget = DeviceMemoryBudget(available_bytes=48, safety_reserve_fraction=0)
    with _ExpertOutputBatch(
        host_budget=None,
        owner="test",
        device_budget=budget,
        device="cpu",
    ) as outputs:
        outputs.append(torch.ones(4), received.append)
        outputs.append(torch.ones(8), received.append)
        outputs.append(torch.ones(16), received.append)

    assert outputs.max_bytes == 48
    assert outputs.flushes == 2
    assert not budget._reservations
    assert len(received) == 3


def test_expert_output_batch_direct_copies_when_one_output_does_not_fit():
    received = []
    budget = DeviceMemoryBudget(available_bytes=8, safety_reserve_fraction=0)
    with _ExpertOutputBatch(
        host_budget=None,
        owner="test",
        device_budget=budget,
        device="cpu",
    ) as outputs:
        outputs.append(torch.ones(4), received.append)

    assert outputs.max_bytes == 0
    assert outputs.flushes == 1
    assert not budget._reservations
    torch.testing.assert_close(received[0], torch.ones(4))


def grouped_values():
    for batch in values():
        indices = batch["indices"]
        batch["indices"] = torch.stack((indices, (indices + 1) % 3), dim=1)
        batch["weights"] = torch.tensor([0.25, 0.75]).expand_as(batch["indices"])
        yield batch


def quantizer(kind="gptq"):
    config_groups = {
        "weights": {
            "targets": ["Linear"],
            "weights": {
                "num_bits": 4,
                "type": "int",
                "symmetric": True,
                "strategy": "channel",
            },
        }
    }
    if kind == "imatrix-rtn":
        config_groups["weights"]["weights"].update(
            observer="imatrix_mse",
            observer_kwargs={"grid": 3, "patience": 0},
        )
    if kind != "gptq":
        return QuantizationModifier(config_groups=config_groups)
    return GPTQModifier(
        config_groups=config_groups,
        actorder=None,
        block_size=4,
        batched_quantization=None,
    )


def make_plan(model):
    return ExpertParallelPlan.from_model(
        model,
        tuple(f"experts.{index}" for index in range(4)),
        ("cpu:0", "cpu:1"),
    )


def test_region_rejects_expert_state_read_after_window_unload():
    model = MoE()
    routed = subgraph()
    output = routed.graph.find_nodes(op="output")[0]
    with routed.graph.inserting_before(output):
        weight = routed.graph.get_attr("experts.0.up.weight")
    output.args = ({**output.args[0], "weight": weight},)
    with pytest.raises(UnsupportedExpertRegion, match="expert state outside its call"):
        ExpertRegionGraph.build(model, make_plan(model), (routed,))


@pytest.fixture
def runtime_window():
    return ResidentWindow(
        owner_rank=0,
        window_index=1,
        expert_names=("experts.0",),
        resident_bytes=100,
        route_tokens=20,
        work_units=20.0,
        max_dispatch_tokens=10,
        activation_batches=2,
    )


@pytest.mark.parametrize(
    "required_bytes,available",
    [
        (lambda tokens: 100 + 10 * tokens, 180),
        (lambda tokens: 100 + tokens**2, 164),
    ],
    ids=["linear", "nonlinear"],
)
def test_runtime_window_admission_reduces_capacity_for_live_headroom(
    runtime_window, required_bytes, available
):
    budget = DeviceMemoryBudget(available_bytes=available, safety_reserve_fraction=0)

    effective, reservation = _admit_runtime_window(
        runtime_window,
        required_bytes=required_bytes,
        device_budget=budget,
        device="cpu",
        label="test",
        route_tokens={"experts.0": 20},
    )

    try:
        assert effective.max_dispatch_tokens == 8
        assert effective.activation_batches == 3
        assert effective.expert_names == runtime_window.expert_names
        assert reservation.reserved_bytes == required_bytes(8)
    finally:
        reservation.close()
    assert not budget._reservations


def test_runtime_window_admission_keeps_an_admitted_plan(runtime_window):
    budget = DeviceMemoryBudget(available_bytes=200, safety_reserve_fraction=0)
    effective, reservation = _admit_runtime_window(
        runtime_window,
        required_bytes=lambda tokens: 100 + 10 * tokens,
        device_budget=budget,
        device="cpu",
        label="test",
        route_tokens={"experts.0": 20},
    )

    with reservation:
        assert effective is runtime_window
        assert reservation.reserved_bytes == 200
    assert not budget._reservations


@pytest.mark.parametrize("capacity", [0, 1, 10])
def test_runtime_window_admission_rejects_resident_state_that_cannot_fit(
    runtime_window, capacity
):
    window = replace(
        runtime_window,
        max_dispatch_tokens=capacity,
        route_tokens=20 if capacity else 0,
    )
    budget = DeviceMemoryBudget(available_bytes=100, safety_reserve_fraction=0.1)
    with pytest.raises(DeviceMemoryError, match="owner 0 window 1"):
        _admit_runtime_window(
            window,
            required_bytes=lambda tokens: 100 + 10 * tokens,
            device_budget=budget,
            device="cpu",
            label="test",
            route_tokens={"experts.0": window.route_tokens},
        )
    assert not budget._reservations


def test_runtime_window_admission_bounds_retries_when_headroom_keeps_changing(
    runtime_window,
):
    headroom = iter([180, 180, 170])
    budget = DeviceMemoryBudget(
        available_bytes=lambda _device: next(headroom), safety_reserve_fraction=0
    )
    with pytest.raises(DeviceMemoryError, match="runtime_capacity=8") as error:
        _admit_runtime_window(
            runtime_window,
            required_bytes=lambda tokens: 100 + 10 * tokens,
            device_budget=budget,
            device="cpu",
            label="test",
            route_tokens={"experts.0": 20},
        )
    assert isinstance(error.value.__cause__, DeviceMemoryError)
    assert not budget._reservations


def test_region_profile_reads_real_indices_without_executing_experts():
    model = MoE()
    plan = make_plan(model)
    graph = ExpertRegionGraph.build(model, plan, (subgraph(),))
    boundaries = InMemoryBoundaryActivationStore()
    for index, value in enumerate(values()):
        boundaries.put(0, index, value)
    for expert in model.experts:
        expert.register_forward_pre_hook(
            lambda *_args: pytest.fail("profiling must not execute an expert")
        )
    profile = profile_expert_region(graph, boundaries, 0, (0, 1))
    assert profile.token_counts == {
        "experts.0": 10,
        "experts.1": 4,
        "experts.2": 3,
        "experts.3": 0,
    }
    assert profile.batch_counts["experts.0"] == (6, 4)


@pytest.mark.parametrize("max_bytes", [0, 64 * 2**20])
def test_grouped_routes_reuse_is_batch_local_and_releases_budget(
    monkeypatch, max_bytes
):
    from llmcompressor.streaming.parallel import route_cache

    calls = []

    def count_routes(weights, indices, experts):
        calls.append(indices.shape[0])
        return group_expert_routes(weights, indices, experts)

    monkeypatch.setitem(
        route_cache._ROUTE_ESTIMATORS,
        count_routes,
        route_cache._ROUTE_ESTIMATORS[group_expert_routes],
    )
    model = MoE()
    graph = ExpertRegionGraph.build(model, make_plan(model), (subgraph(count_routes),))
    reference = ExpertRegionGraph.build(
        model, make_plan(model), (subgraph(group_expert_routes),)
    )
    batches = dict(zip((4, 2), grouped_values()))
    boundaries = InMemoryBoundaryActivationStore()
    for index, value in batches.items():
        boundaries.put(0, index, value)
    monkeypatch.setattr(
        boundaries,
        "execution_metadata",
        lambda *_args: pytest.fail("in-memory routing should borrow the boundary"),
    )
    budget = HostMemoryBudget(
        system_available=lambda: 2**30, cgroup_available=lambda: None
    )

    with pytest.raises(RuntimeError, match="stop owners"):
        with ExpertRouteCache(budget, "test", max_bytes=max_bytes) as cache:
            profile = profile_expert_region(
                graph, boundaries, 0, batches, route_cache=cache
            )
            assert calls == [10, 7]
            assert profile.batch_counts["experts.3"] == (0, 0)
            for index, value in batches.items():
                expected = reference.inputs(value)
                if max_bytes:
                    assert cache.batch(index) is not None
                    assert budget._reservations
                else:
                    assert cache.batch(index) is None
                for name in graph.expert_names:
                    result = graph.inputs(value, (name,), routes=cache.batch(index))
                    torch.testing.assert_close(result[name], expected[name])
            assert calls == ([10, 7] if max_bytes else [10, 7] + [10] * 4 + [7] * 4)
            raise RuntimeError("stop owners")
    assert cache.batch(4) is None
    assert not budget._reservations


def test_copied_route_boundary_is_admitted_before_read(tmp_path, monkeypatch):
    model = MoE()
    graph = ExpertRegionGraph.build(model, make_plan(model), (subgraph(),))
    boundaries = DiskBoundaryActivationStore(tmp_path)
    boundaries.put(0, 0, values()[0])
    budget = HostMemoryBudget(
        system_available=lambda: 32, cgroup_available=lambda: None
    )
    monkeypatch.setattr(
        boundaries,
        "read_for_routing",
        lambda *_args: pytest.fail("copied boundary must be admitted before reading"),
    )
    with pytest.raises(HostMemoryError, match="expert route profile batch 0"):
        profile_expert_region(graph, boundaries, 0, (0,), host_budget=budget)
    assert not budget._reservations


def test_region_rejects_experts_with_dependent_inputs():
    model = MoE()
    graph = Graph()
    hidden = graph.placeholder("hidden")
    first = graph.call_module("experts.0", (hidden,))
    second = graph.call_module("experts.1", (first,))
    graph.output({"result": second})
    with pytest.raises(UnsupportedExpertRegion, match="another expert"):
        ExpertRegionGraph.build(
            model, make_plan(model), (Subgraph(graph, {"hidden"}, set()),)
        )


def test_region_coalescing_crosses_fixed_trace_groups():
    model = MoE()
    targets = tuple(f"experts.{index}" for index in range(4))
    adapter = SimpleNamespace(
        model=model,
        targets=targets,
        target_groups=((0, 1), (2, 3)),
        target_subgraphs=_split_target_subgraph(model, subgraph(), targets),
    )
    assert coalesce_expert_regions(adapter, make_plan(model)) == ((0, 1, 2, 3),)


def calibration_statistics(model, modifier):
    if isinstance(modifier, GPTQModifier):
        return {
            modifier._module_names[module]: (
                hessian.clone(),
                modifier._num_samples[module].clone(),
            )
            for module, hessian in modifier._hessians.items()
        }
    return {
        name: (observer._imatrix_sum.clone(), observer._imatrix_count.clone())
        for name, module in model.named_modules()
        if (observer := getattr(module, "weight_observer", None)) is not None
        and getattr(observer, "_imatrix_sum", None) is not None
    }


def reference_quantization(
    model, batches, routed=None, kind="gptq", reuse_calibration_outputs=False
):
    routed = subgraph() if routed is None else routed
    with create_session() as session:
        session.state.layerwise_calibration = True
        session.initialize(
            model=model, recipe=[quantizer(kind)], start=-1, copy_data=False
        )
        modifier = session.lifecycle.recipe.modifiers[0]
        LifecycleCallbacks.calibration_start()
        modules = tuple(model.modules())
        modifier.start_layerwise_calibration(model, list(modules))
        with torch.no_grad(), DisableQuantization(model):
            calibration_outputs = []
            for value in batches:
                calibration_outputs.append(
                    routed.forward(model, **value)["result"].clone()
                )
        statistics = calibration_statistics(model, modifier)
        LifecycleCallbacks.sequential_epoch_end(dict(model.named_modules()))
        modifier.end_layerwise_calibration(list(modules))
        with (
            torch.no_grad(),
            DisableQuantization(model),
            HooksMixin.disable_hooks_local(),
        ):
            outputs = (
                calibration_outputs
                if reuse_calibration_outputs
                else [routed.forward(model, **value)["result"] for value in batches]
            )
        tensors = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        LifecycleCallbacks.calibration_end()
        session.finalize()
    return statistics, tensors, outputs


@pytest.mark.parametrize(
    "token_budget,memory_bytes,runtime_memory_bytes,routing,combine_memory_bytes",
    [
        ("auto", 2**20, None, "where", None),
        (2, 2**20, None, "grouped", None),
        (4, 2**20, None, "where", None),
        ("auto", 5000, None, "where", None),
        ("auto", 10_000, 5000, "where", None),
        pytest.param(
            "auto", 2**20, None, "where", 2048, id="combine-prefetch-fallback"
        ),
        pytest.param(2, 2**20, None, "pre-routed", None, id="borrowed-expert-inputs"),
        pytest.param(
            2, 2**20, None, "pre-routed-passthrough", None, id="cpu-only-combine"
        ),
        pytest.param(
            2, 2**20, None, "combine-parameter", None,
            id="checkpoint-parameter-in-combine",
        ),
        pytest.param(
            2, 2**20, None, "pre-routed-parameter", None,
            id="cpu-passthrough-with-checkpoint-parameter",
        ),
    ],
)
@pytest.mark.parametrize("kind", ["gptq", "rtn", "imatrix-rtn"])
@pytest.mark.parametrize("reuse_calibration_outputs", [False, True])
def test_region_matches_serial_quantization_statistics_weights_and_propagation(
    tmp_path,
    monkeypatch,
    token_budget,
    memory_bytes,
    runtime_memory_bytes,
    routing,
    combine_memory_bytes,
    kind,
    reuse_calibration_outputs,
):
    torch.manual_seed(19)
    def make_model():
        model = MoE()
        if routing.endswith("parameter"):
            model.register_parameter(
                "combine_bias", nn.Parameter(torch.arange(4, dtype=torch.float32))
            )
        return model

    source = make_model().eval()
    grouped = routing != "where"
    batches = list(grouped_values()) if grouped else values()
    routed = subgraph(group_expert_routes if grouped else None)
    if routing.endswith("parameter"):
        output_node = routed.graph.find_nodes(op="output")[0]
        with routed.graph.inserting_before(output_node):
            bias = routed.graph.get_attr("combine_bias")
        output_node.args = ({**output_node.args[0], "bias": bias},)
    expected_statistics, expected_tensors, expected_outputs = reference_quantization(
        deepcopy(source), deepcopy(batches), routed, kind, reuse_calibration_outputs
    )
    expected_tensors.pop("combine_bias", None)
    save_file(source.state_dict(), tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text("{}")
    model = build_meta_model(make_model).eval()
    plan = make_plan(model)
    graph = ExpertRegionGraph.build(model, plan, (routed,))
    suffix = None
    if routing.startswith("pre-routed"):
        input_nodes = set().union(*graph.required.values())
        prefix_nodes = [node for node in graph.graph.nodes if node in input_nodes]
        remaining_nodes = [
            node for node in graph.graph.nodes if node not in input_nodes
        ]
        if routing in {"pre-routed-passthrough", "pre-routed-parameter"}:
            import llmcompressor.streaming.parallel.region as region

            expert_nodes = [
                node for node in remaining_nodes
                if node in graph.calls or node.op == "get_attr"
            ]
            prefix, experts, suffix = partition_graph(
                model,
                [
                    prefix_nodes,
                    expert_nodes,
                    [node for node in remaining_nodes if node not in expert_nodes],
                ],
            )
            with experts.graph.inserting_before(next(iter(experts.graph.nodes))):
                carried = experts.graph.placeholder("hidden")
            experts.input_names.add("hidden")
            expert_output = experts.graph.find_nodes(op="output")[0]
            expert_output.args = (
                {
                    **expert_output.args[0],
                    "forwarded_hidden": carried,
                    "unused_hidden": carried,
                },
            )
            experts.graph.lint()

            def unexpected_transfer(*args, **kwargs):
                pytest.fail("a passthrough combine must not stage activations")

            monkeypatch.setattr(region, "transfer_tree", unexpected_transfer)
            monkeypatch.setattr(region, "transfer_tree_to_cpu", unexpected_transfer)
        else:
            prefix, experts = partition_graph(model, [prefix_nodes, remaining_nodes])
        graph = ExpertRegionGraph.build(model, plan, (experts,))
        assert graph.direct_input_experts == set(graph.expert_names)
        assert not graph.route_nodes
        batches = [prefix.forward(model, **value) for value in batches]
    boundaries = InMemoryBoundaryActivationStore()
    for index, value in enumerate(batches):
        boundaries.put(0, index, value)
    adapter = SimpleNamespace(
        model=model,
        weight_session=SubgraphWeightSession(model, SafetensorsWeightSource(tmp_path)),
    )
    statistics, tensors = {}, {}
    dispatches = []
    model.experts[0].register_forward_pre_hook(
        lambda _module, args: dispatches.append(args[0].shape[0])
    )
    device_budget = DeviceMemoryBudget(available_bytes=memory_bytes)
    host_budget = HostMemoryBudget(
        system_available=lambda: 2**30, cgroup_available=lambda: None
    )
    planned_windows = {}
    saved_windows = {}
    rejected_combines = []
    if combine_memory_bytes is not None:
        original_reserve = device_budget.reserve

        def reserve(owner, required_bytes, *, device):
            if " combine batch " not in owner:
                return original_reserve(owner, required_bytes, device=device)
            with monkeypatch.context() as context:
                context.setattr(
                    device_budget,
                    "_available_bytes",
                    lambda _device: combine_memory_bytes,
                )
                try:
                    return original_reserve(owner, required_bytes, device=device)
                except DeviceMemoryError:
                    rejected_combines.append(owner)
                    raise

        monkeypatch.setattr(device_budget, "reserve", reserve)
    if runtime_memory_bytes is not None:
        import llmcompressor.streaming.parallel.region as region

        original_admit = region._admit_runtime_window

        def admit(window, **kwargs):
            planned_windows[window.owner_rank, window.window_index] = window
            device_budget._available_bytes = lambda device: (
                runtime_memory_bytes if device.index == 0 else memory_bytes
            )
            return original_admit(window, **kwargs)

        monkeypatch.setattr(region, "_admit_runtime_window", admit)
    with create_session() as session, ExitStack() as stack:
        cache = stack.enter_context(ExpertRouteCache(host_budget, "test"))
        profile = profile_expert_region(
            graph, boundaries, 0, (0, 1), host_budget=host_budget, route_cache=cache
        )
        if routing == "grouped":
            assert cache.batch(0) and cache.batch(1)
        session.state.layerwise_calibration = True
        session.initialize(
            model=model, recipe=[quantizer(kind)], start=-1, copy_data=False
        )
        modifier = session.lifecycle.recipe.modifiers[0]
        stack.enter_context(modifier_calibration_context([modifier]))
        LifecycleCallbacks.calibration_start()
        memory_adapter = get_modifier_memory_adapter(modifier)
        original_update = memory_adapter.update_owner
        update_groups = []

        def update(owner, modules, *, available_bytes):
            assert 0 < available_bytes < memory_bytes
            update_groups.append((owner, tuple(modules)))
            owner_names = {module: name for name, module in model.named_modules()}
            if isinstance(modifier, GPTQModifier):
                for module in modules:
                    if module in modifier._hessians:
                        statistics[modifier._module_names[module]] = (
                            modifier._hessians[module].clone(),
                            modifier._num_samples[module].clone(),
                        )
            else:
                for module in modules:
                    observer = getattr(module, "weight_observer", None)
                    if getattr(observer, "_imatrix_sum", None) is not None:
                        statistics[owner_names[module]] = (
                            observer._imatrix_sum.clone(),
                            observer._imatrix_count.clone(),
                        )
            return original_update(owner, modules, available_bytes=available_bytes)

        memory_adapter.update_owner = update

        def save(window, loaded, _modules):
            saved_windows[window.owner_rank, window.window_index] = window
            for name, tensor in loaded.state_tensors():
                tensors[name] = tensor.clone()

        routing_reads = []
        host_reservations = []
        if routing == "pre-routed":
            original_read = boundaries.read_for_routing
            original_host_reserve = host_budget.reserve

            def read_for_routing(boundary, batch, names):
                routing_reads.append(batch)
                return original_read(boundary, batch, names)

            def reserve_host(owner, required_bytes):
                host_reservations.append(owner)
                return original_host_reserve(owner, required_bytes)

            monkeypatch.setattr(boundaries, "read_for_routing", read_for_routing)
            monkeypatch.setattr(host_budget, "reserve", reserve_host)

        result = execute_expert_region(
            graph=graph,
            profile=profile,
            adapter=adapter,
            parallel=plan,
            modifier_adapter=memory_adapter,
            modifiers=(modifier,),
            boundaries=boundaries,
            boundary_index=0,
            destination_boundary=4,
            batches=(0, 1),
            device_budget=device_budget,
            host_budget=host_budget,
            target_dtype=torch.float32,
            token_budget=token_budget,
            label="test",
            save_window=save,
            route_cache=cache,
            reuse_calibration_outputs=reuse_calibration_outputs,
            destination_input_names=(
                suffix.input_names | {"forwarded_hidden"}
                if suffix is not None
                else None
            ),
        )
        if routing == "pre-routed":
            assert routing_reads == [0, 1, 0, 1]
            assert not any(" expert inputs " in owner for owner in host_reservations)
            assert any(" expert dispatch " in owner for owner in host_reservations)
            assert any(" expert output " in owner for owner in host_reservations)
        expected_policy = (
            "activation-aware-v1"
            if kind == "gptq" and memory_bytes == 5000
            else "fixed-owner-v1"
        )
        assert result["placement"]["policy"] == expected_policy
        if kind == "gptq" and memory_bytes == 5000:
            assert len(result["windows"]) >= 4
        if memory_bytes == 10_000:
            assert {window["owner_rank"] for window in result["windows"]} == {0, 1}
            assert len(update_groups) == len(result["windows"])
            updated = [
                module for _owner, modules in update_groups for module in modules
            ]
            assert len(updated) == len(set(updated))
            assert set(updated) == {
                module for expert in model.experts for module in expert.modules()
            }
        if runtime_memory_bytes is not None:
            assert any(
                window.max_dispatch_tokens < planned_windows[key].max_dispatch_tokens
                for key, window in saved_windows.items()
            )
            assert result["windows"] == [
                window.to_dict() for _key, window in sorted(saved_windows.items())
            ]
            capacity = saved_windows[plan._owners["experts.0"], 0].max_dispatch_tokens
            assert max(dispatches) <= capacity
        assert not device_budget._reservations
        if isinstance(modifier, GPTQModifier):
            assert not modifier._hessians
            assert not modifier._num_samples
        assert all(parameter.is_meta for parameter in model.parameters())
        LifecycleCallbacks.calibration_end()
        session.finalize()
    assert not host_budget._reservations
    assert statistics.keys() == expected_statistics.keys()
    for name, (hessian, count) in expected_statistics.items():
        torch.testing.assert_close(statistics[name][0], hessian, msg=name)
        torch.testing.assert_close(statistics[name][1], count, msg=name)
    assert tensors.keys() == expected_tensors.keys()
    for name, expected in expected_tensors.items():
        torch.testing.assert_close(tensors[name], expected, msg=name)
    for index, expected in enumerate(expected_outputs):
        propagated = boundaries.get(4, index)
        if suffix is not None:
            torch.testing.assert_close(
                propagated["forwarded_hidden"], batches[index]["hidden"]
            )
            assert "unused_hidden" not in propagated
            propagated = suffix.forward(
                model, **{name: propagated[name] for name in suffix.input_names}
            )
        if routing.endswith("parameter"):
            torch.testing.assert_close(propagated["bias"], source.combine_bias)
        torch.testing.assert_close(propagated["result"], expected)
    if token_budget == 4:
        assert dispatches == (
            [4, 4, 2] if reuse_calibration_outputs else [4, 4, 2, 4, 4, 2]
        )
    if combine_memory_bytes is not None:
        assert rejected_combines == ["test combine batch 1"]


class PipelineMoE(MoE):
    def __init__(self, *, skip=False, pre=False):
        super().__init__()
        self.post = nn.Linear(4, 4, bias=False)
        if skip:
            self.post_skip = nn.Linear(4, 4, bias=False)
        if pre:
            self.pre = nn.Linear(4, 4, bias=False)


@pytest.mark.parametrize("invoked_persistent", [False, True])
def test_region_eligibility_checks_persistent_execution(tmp_path, invoked_persistent):
    model = build_meta_model(lambda: PipelineMoE()).eval()
    checkpoint = tmp_path / "model.safetensors"
    save_file(PipelineMoE().state_dict(), checkpoint)
    expert_targets = tuple(f"experts.{index}" for index in range(4))
    routed = subgraph()
    if invoked_persistent:
        node = next(node for node in routed.graph.nodes if node.op == "call_function")
        node.meta[INVOKED_SUBMODULES_META_KEY] = ["post"]
    target_subgraphs = tuple(_split_target_subgraph(model, routed, expert_targets))
    adapter = TracedBoundaryAdapter(
        model=model,
        plan=SequentialExecutionPlan(
            subgraphs=target_subgraphs,
            target_names=expert_targets,
            target_subgraph_indices=tuple(range(4)),
        ),
        loader=TargetWeightLoader(model, SafetensorsWeightSource(checkpoint)),
        weight_session=SubgraphWeightSession(
            model, SafetensorsWeightSource(checkpoint)
        ),
        device=torch.device("cpu"),
        dtype=torch.float32,
        _target_subgraphs=target_subgraphs,
        persistent_modules=("post",),
    )
    parallel = ExpertParallelPlan.from_model(
        model, expert_targets, ("cpu:0", "cpu:1")
    )

    region = _build_expert_region_for_group(
        adapter,
        SimpleNamespace(supports_independent_expert_windows=True),
        parallel,
        tuple(range(4)),
    )

    if invoked_persistent:
        assert region is None
    else:
        assert region is not None
        assert region.expert_names == expert_targets


@pytest.mark.parametrize(
    "devices,grouped,memory_bytes,skip,defer_prefetch",
    [
        (("cpu:0", "cpu:1"), False, 2**22, False, False),
        (("cpu:0", "cpu:1"), True, 2**22, False, False),
        pytest.param(
            ("cpu:0", "cpu:1"), True, 2**22, False, True, id="prefetch-host-pressure"
        ),
        pytest.param(
            ("cpu:0", "cpu:1"), True, 2**22, True, False, id="cross-group-skip"
        ),
        pytest.param(
            ("cuda:0", "cuda:1", "cuda:2", "cuda:3"),
            True,
            2**22,
            False,
            False,
            marks=pytest.mark.multi_gpu,
        ),
        pytest.param(
            ("cuda:0", "cuda:1"),
            False,
            5000,
            False,
            False,
            marks=pytest.mark.multi_gpu,
        ),
    ],
)
@pytest.mark.parametrize("kind", ["gptq", "rtn", "imatrix-rtn"])
@pytest.mark.parametrize("propagate_error", [None, False, True])
def test_pipeline_uses_routed_windows_and_preserves_downstream_quantization(
    tmp_path, monkeypatch, devices, grouped, memory_bytes, skip, defer_prefetch, kind,
    propagate_error,
):
    import llmcompressor.streaming.pipeline as pipeline
    from llmcompressor.streaming.loading.session import PreparedSubgraphWeights

    hardware = devices[0].startswith("cuda")
    if hardware and (
        not os.environ.get("CUDA_VISIBLE_DEVICES")
        or not torch.cuda.is_available()
        or torch.cuda.device_count() < len(devices)
    ):
        pytest.skip(
            "This pipeline validation requires explicitly selected CUDA devices"
        )
    with_upstream = grouped and not skip
    check_overlap = with_upstream and not defer_prefetch
    update_threads = {}
    if kind == "gptq":
        original_update = GPTQStreamingMemoryAdapter.update_owner

        def track_owner(self, owner, modules, **kwargs):
            update_threads.setdefault(owner, []).append(current_thread())
            return original_update(self, owner, modules, **kwargs)

        monkeypatch.setattr(GPTQStreamingMemoryAdapter, "update_owner", track_owner)
    torch.manual_seed(29)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    save_file(
        PipelineMoE(skip=skip, pre=with_upstream).state_dict(),
        checkpoint / "model.safetensors",
    )
    (checkpoint / "config.json").write_text("{}")
    monkeypatch.setattr(
        pipeline,
        "DeviceMemoryBudget",
        lambda: DeviceMemoryBudget(available_bytes=memory_bytes),
    )
    staged = []
    staged_streams = {}
    original_transfer = PreparedSubgraphWeights.move_to_async

    def transfer(prepared, device, **kwargs):
        if prepared.plan.module_names[0].startswith("experts."):
            staged.append(prepared.plan.module_names)
            stream = kwargs.get("transfer_stream")
            if torch.device(device).type == "cuda":
                assert stream is not None
            if stream is not None:
                previous = staged_streams.setdefault(torch.device(device), stream)
                assert previous is stream
        return original_transfer(prepared, device, **kwargs)

    monkeypatch.setattr(PreparedSubgraphWeights, "move_to_async", transfer)
    monkeypatch.setenv("LLMCOMPRESSOR_STREAMING_ASYNC_H2D", "1")
    parallel_model = None
    expert_targets = tuple(f"experts.{index}" for index in range(4))
    denied = []
    if defer_prefetch:
        original_reserve = HostMemoryBudget.reserve

        def reserve(budget, owner, required_bytes):
            if owner.endswith(" current group headroom"):
                denied.append(owner)
                raise HostMemoryError("injected prefetch pressure")
            return original_reserve(budget, owner, required_bytes)

        monkeypatch.setattr(HostMemoryBudget, "reserve", reserve)

    if check_overlap:
        write_started = Event()
        combine_started = Event()
        post_prepared = Event()
        expert_prepare_threads = []
        original_write = DirectSafetensorsWriter.write_shard
        original_combine = ExpertRegionGraph.combine_subgraph
        original_prepare = SubgraphWeightSession.prepare
        original_commit = InMemoryBoundaryActivationStore.commit_propagated_batch

        def block_owner_write(writer, shard_id, tensors, **kwargs):
            if shard_id.startswith("subgraph-00001-r"):
                assert all(tensor.device.type == "cpu" for tensor in tensors.values())
                write_started.set()
                assert combine_started.wait(timeout=10)
            return original_write(writer, shard_id, tensors, **kwargs)

        def start_combine(graph):
            try:
                assert write_started.wait(timeout=10)
                publish_dir = tmp_path / "parallel" / "publish"
                assert not list(publish_dir.glob("*-r*.safetensors"))
            finally:
                combine_started.set()
            return original_combine(graph)

        def track_prepare(session, plan, **kwargs):
            prepared = original_prepare(session, plan, **kwargs)
            if session.model is parallel_model:
                if set(plan.module_names) == set(expert_targets):
                    expert_prepare_threads.append(current_thread().name)
                elif plan.module_names == ("post",):
                    assert current_thread().name.startswith("streaming-weight-prefetch")
                    post_prepared.set()
            return prepared

        def commit_boundary(store, source, destination, batch, value, **kwargs):
            if parallel_model is not None and source == 1 and destination == 5:
                assert post_prepared.wait(timeout=10)
            return original_commit(store, source, destination, batch, value, **kwargs)

        monkeypatch.setattr(DirectSafetensorsWriter, "write_shard", block_owner_write)
        monkeypatch.setattr(ExpertRegionGraph, "combine_subgraph", start_combine)
        monkeypatch.setattr(SubgraphWeightSession, "prepare", track_prepare)
        monkeypatch.setattr(
            InMemoryBoundaryActivationStore, "commit_propagated_batch", commit_boundary
        )
    targets = (*expert_targets, "post")
    prefix = Graph()
    hidden = prefix.placeholder("hidden")
    indices = prefix.placeholder("indices")
    prefix_outputs = {"hidden": hidden, "indices": indices}
    if grouped:
        prefix_outputs["weights"] = prefix.placeholder("weights")
    prefix.output(prefix_outputs)
    prefix = Subgraph(prefix, set(prefix_outputs), set())
    upstream = ()
    if with_upstream:
        targets = ("pre", *targets)
        pre = Graph()
        pre_input = pre.placeholder("hidden")
        pre.output({"prepared_hidden": pre.call_module("pre", (pre_input,))})
        upstream = (Subgraph(pre, {"hidden"}, {"hidden"}),)
    tail = Graph()
    result = tail.placeholder("result")
    final = tail.call_module("post", (result,))
    tail.output({"final": final})
    tail = Subgraph(tail, {"result"}, {"result"})
    downstream = (tail,)
    if skip:
        targets = (*targets, "post_skip")
        skip_graph = Graph()
        skip_input = skip_graph.placeholder("skip")
        post_output = skip_graph.placeholder("final")
        combined = skip_graph.call_function(operator.add, (post_output, skip_input))
        model_output = skip_graph.call_module("post_skip", (combined,))
        skip_graph.output({"model_output": model_output})
        skip_inputs = {"skip", "final"}
        downstream = (*downstream, Subgraph(skip_graph, skip_inputs, skip_inputs))
    outputs = []
    for parallel in (False, True):
        execution_device = torch.device(devices[0] if parallel else "cpu")
        model = build_meta_model(
            lambda: PipelineMoE(skip=skip, pre=with_upstream)
        ).eval()
        if parallel:
            parallel_model = model
        source = SafetensorsWeightSource(checkpoint)
        routed = subgraph(
            group_expert_routes if grouped else None,
            skip_output=skip,
            hidden_name="prepared_hidden" if with_upstream else "hidden",
        )
        slices = (
            *upstream,
            *_split_target_subgraph(model, routed, expert_targets),
            *downstream,
        )
        adapter = TracedBoundaryAdapter(
            model=model,
            plan=SequentialExecutionPlan(
                (prefix, *slices), targets, tuple(range(1, len(targets) + 1))
            ),
            loader=TargetWeightLoader(model, source),
            weight_session=SubgraphWeightSession(model, source),
            device=execution_device,
            dtype=torch.float32,
            _target_subgraphs=slices,
        )
        artifacts, output, _fingerprint = run_subgraph_streaming_pipeline(
            adapter=adapter,
            checkpoint=checkpoint,
            work_dir=tmp_path / ("parallel" if parallel else "serial"),
            calibration_batches=list(grouped_values()) if grouped else values(),
            recipe=Recipe.create_instance(quantizer(kind)),
            dataset_fingerprint="synthetic-routes",
            materializer=CastWeightMaterializer(),
            device=execution_device,
            target_dtype=torch.float32,
            num_samples=2,
            max_seq_length=None,
            seed=29,
            pack_to_int8=False,
            expert_parallel=(
                ExpertParallelPlan.from_model(model, targets, devices)
                if parallel
                else None
            ),
            expert_parallel_token_budget="auto",
            propagate_error=propagate_error,
        )
        outputs.append(
            {
                name: tensor
                for shard in output.glob("*.safetensors")
                for name, tensor in load_file(shard).items()
            }
        )
        assert all(parameter.is_meta for parameter in model.parameters())
        if parallel:
            assert (
                ArtifactStore(artifacts).load_ep_token_plan(int(with_upstream))["policy"]
                == "routed-resident-windows-v1"
            )
            if check_overlap:
                assert combine_started.is_set()
                assert post_prepared.is_set()
                assert len(expert_prepare_threads) == 1
                assert expert_prepare_threads[0].startswith("streaming-weight-prefetch")
                assert len(list(output.glob("*-r*.safetensors"))) == len(devices)
    assert outputs[0].keys() == outputs[1].keys()
    if kind == "gptq":
        primary = update_threads[torch.device(devices[0])]
        assert len(primary) >= 2
        assert len(set(primary)) == 1
        assert not primary[0].is_alive()
    for name in outputs[0]:
        torch.testing.assert_close(outputs[1][name], outputs[0][name], msg=name)
    assert bool(staged) == (hardware and memory_bytes == 5000 and kind == "gptq")
    assert len(denied) == (2 if defer_prefetch else 0)


@pytest.mark.parametrize("dynamic,expected", [(False, False), (True, True)])
def test_window_capability_preserves_activation_observer_semantics(dynamic, expected):
    modifier = quantizer()
    from compressed_tensors.quantization import QuantizationArgs

    modifier.resolved_config.config_groups[
        "weights"
    ].input_activations = QuantizationArgs(
        num_bits=8,
        type="int",
        strategy="token" if dynamic else "tensor",
        dynamic=dynamic,
    )
    assert (
        GPTQStreamingMemoryAdapter(modifier).supports_independent_expert_windows
        is expected
    )


def test_failed_expert_window_releases_its_own_hessians_and_hooks():
    model = MoE().eval()
    with create_session() as session:
        session.state.layerwise_calibration = True
        session.initialize(model=model, recipe=[quantizer()], start=-1, copy_data=False)
        LifecycleCallbacks.calibration_start()
        modifier = session.lifecycle.recipe.modifiers[0]
        adapter = GPTQStreamingMemoryAdapter(modifier)
        other_modules = tuple(model.experts[1].modules())
        failed_modules = tuple(model.experts[0].modules())
        with adapter.expert_window(model, other_modules), torch.no_grad():
            model.experts[1](torch.randn(3, 4))
            other_hooks = set(modifier._calibration_hooks)
            with pytest.raises(RuntimeError, match="injected failure"):
                with adapter.expert_window(model, failed_modules):
                    model.experts[0](torch.randn(2, 4))
                    raise RuntimeError("injected failure")
            assert modifier._calibration_hooks == other_hooks
            assert not any(module in modifier._hessians for module in failed_modules)
            assert not any(module in modifier._num_rows for module in failed_modules)
            assert all(
                module in modifier._hessians
                for module in other_modules
                if isinstance(module, nn.Linear)
            )
            adapter.update_owner(torch.device("cpu"), other_modules)
        assert not modifier._hessians
        assert not modifier._num_samples
        LifecycleCallbacks.calibration_end()
        session.finalize()


def test_destination_output_keeps_only_live_inputs():
    first = torch.tensor([1])
    second = torch.tensor([2])
    output = {"needed": first, "expert_scratch": second}

    filtered = _select_destination_output(output, {"needed", "carried_elsewhere"})

    assert filtered == {"needed": first}
    assert _select_destination_output(output, None) is output


@pytest.mark.parametrize("devices", [("cpu:0", "cpu:1"), ("cuda:0", "cuda:1")])
def test_pipeline_projects_full_calibration_outputs_before_offload(
    tmp_path, monkeypatch, devices
):
    import sys

    from llmcompressor.pipelines.sequential.helpers import trace_consumed_names
    from llmcompressor.streaming.parallel.output_projection import (
        ExpertOutputProjection,
    )

    original_initialize = PipelineMoE.__init__
    original_split = _split_target_subgraph

    def initialize(model, **kwargs):
        original_initialize(model, **kwargs)
        model.norm = nn.Identity()

    def split(model, graph, targets):
        slices = original_split(model, graph, targets)
        trace_consumed_names(slices)
        return slices

    def full_calibration_subgraph(
        _route_op=None, *, skip_output=False, hidden_name="hidden"
    ):
        graph = Graph()
        hidden = graph.placeholder(hidden_name)
        indices = graph.placeholder("indices")
        full_outputs = [
            graph.call_module(f"experts.{index}", (hidden,)) for index in range(4)
        ]
        weights = graph.call_function(
            torch.ones_like, (indices,), {"dtype": torch.float32}
        )
        grouped = graph.call_function(
            group_expert_routes,
            (
                graph.call_method("unsqueeze", (weights, -1)),
                graph.call_method("unsqueeze", (indices, -1)),
                4,
            ),
        )
        output = graph.call_function(torch.zeros_like, (hidden,))
        for index, full_output in enumerate(full_outputs):
            route = graph.call_function(select_expert_routes, (grouped, index))
            rows = graph.call_function(operator.getitem, (route, 0))
            scales = graph.call_function(operator.getitem, (route, 1))
            selected = graph.call_function(operator.getitem, (full_output, rows))
            weighted = graph.call_function(operator.mul, (selected, scales))
            output = graph.call_method("index_add_", (output, 0, rows, weighted))
        output = graph.call_module("norm", (output,))
        graph.output({"result": output})
        names = {hidden_name, "indices"}
        return Subgraph(graph, names, names)

    projected = []
    captured_rows = []
    original_apply = ExpertOutputProjection.apply
    original_append = _ExpertOutputBatch.append

    def apply(projection):
        projected.extend(projection.replacements)
        return original_apply(projection)

    def append(batch, value, consume):
        captured_rows.append(value.shape[0])
        return original_append(batch, value, consume)

    monkeypatch.setattr(PipelineMoE, "__init__", initialize)
    monkeypatch.setattr(sys.modules[__name__], "subgraph", full_calibration_subgraph)
    monkeypatch.setattr(sys.modules[__name__], "_split_target_subgraph", split)
    monkeypatch.setattr(ExpertOutputProjection, "apply", apply)
    monkeypatch.setattr(_ExpertOutputBatch, "append", append)
    test_pipeline_uses_routed_windows_and_preserves_downstream_quantization(
        tmp_path, monkeypatch, devices, False, 2**24, False, False, "gptq", False
    )
    assert projected == ["experts.0", "experts.1", "experts.2"]
    assert sorted(captured_rows) == (
        [3, 4, 10] if devices[0].startswith("cuda") else [17, 17, 17]
    )


def test_output_storage_bytes_counts_shared_backing_storage_once():
    storage = torch.empty(4096, dtype=torch.uint8)
    assert _output_storage_bytes({"views": [storage[:1], storage[1:2]]}) == 4096
