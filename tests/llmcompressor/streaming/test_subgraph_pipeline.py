from __future__ import annotations

import json
import os
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch
import yaml
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from safetensors import safe_open
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.quantization.quantization.mixin import QuantizationMixin
from llmcompressor.modifiers.transform import AWQModifier, SmoothQuantModifier
from llmcompressor.pipelines.sequential.helpers import Subgraph
from llmcompressor.recipe import Recipe
from llmcompressor.streaming import (
    ArtifactCompatibilityError,
    CastWeightMaterializer,
    InMemoryBoundaryActivationStore,
    streaming_oneshot,
)
from llmcompressor.streaming._logging import streaming_logger
from llmcompressor.streaming.loading import (
    SubgraphPrefetcher,
    SubgraphWeightSession,
)
from llmcompressor.streaming.output import prepare_quantized_tensor_for_save
from llmcompressor.streaming.pipeline import (
    _async_h2d_enabled,
    _boundary_token_count,
    _can_reuse_calibration_outputs,
    _debug_boundary,
    _debug_value_summary,
    _empty_device_cache,
    _initialize_run,
    _iter_execution_batches,
    _reusable_runtime_workspace,
    _stage_logger,
    _write_loaded_target_direct,
)


def test_reusable_runtime_workspace_excludes_boundary_and_transfer():
    assert (
        _reusable_runtime_workspace(
            1_000,
            capacity=10,
            transfer_bytes_per_token=3,
            boundary_bytes_per_token=7,
            extra_bytes=200,
        )
        == 1_100
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, True), ("1", True), ("true", True), ("0", False), ("off", False)],
)
def test_async_h2d_env_switch(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("LLMCOMPRESSOR_STREAMING_ASYNC_H2D", raising=False)
    else:
        monkeypatch.setenv("LLMCOMPRESSOR_STREAMING_ASYNC_H2D", value)
    assert _async_h2d_enabled() is expected


@pytest.mark.parametrize(
    "capacity,input_bytes_capacity,expected",
    [
        (None, None, [(0,), (1,), (2,)]),
        (7, None, [(0, 1), (2,)]),
        (7, 256, [(0,), (1,), (2,)]),
        (None, 256, [(0,), (1,), (2,)]),
    ],
)
def test_execution_batches_keep_pipeline_boundaries_and_limit_device_loading(
    capacity, input_bytes_capacity, expected,
):
    class Boundaries:
        def __init__(self):
            self.loads = []

        def get(self, _boundary, index, *, device):
            return {
                "hidden_states": torch.empty(1, [3, 4, 5][index], 8, device=device),
                "cache": torch.empty(1, 8, device=device),
            }

        def get_for_execution(self, _boundary, index, _names, *, device):
            self.loads.append(index)
            return {"hidden": torch.empty(1, [3, 4, 5][index], 8)}

    boundaries = Boundaries()
    batches = _iter_execution_batches(
        boundaries, 0, [0, 1, 2], {"hidden_states", "cache"},
        device=torch.device("cpu"), token_capacity=capacity,
        input_bytes_capacity=input_bytes_capacity,
    )
    for indices in expected:
        batch_indices, values = next(batches)
        assert batch_indices == indices
        assert len(values) == len(indices)
        assert boundaries.loads[-1] == indices[-1]
    with pytest.raises(StopIteration):
        next(batches)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (
            {
                "hidden_states": torch.empty(1, 4747, 2, 8),
                "topk": torch.empty(1, 4747, 512, dtype=torch.int32),
                "attention_mask": torch.empty(1, 4747, dtype=torch.bool),
            },
            4747,
        ),
        (
            {
                "input_ids": torch.empty(1, 2602, dtype=torch.long),
                "image_patches": torch.empty(1530, 3, 14, 14),
            },
            2602,
        ),
        ({"hidden_states": torch.empty(1024, 8)}, 1024),
    ],
)
def test_boundary_token_count_ignores_routing_and_feature_dimensions(
    value, expected
):
    assert _boundary_token_count(value) == expected


def test_calibration_output_reuse_requires_each_modifier_to_opt_in():
    class CustomQuantizer(QuantizationModifier):
        pass

    assert _can_reuse_calibration_outputs(Recipe.create_instance(_imatrix_recipe()))
    assert not _can_reuse_calibration_outputs(Recipe())
    assert not _can_reuse_calibration_outputs(
        Recipe.create_instance(CustomQuantizer(scheme="W8A8"))
    )
    assert not _can_reuse_calibration_outputs(
        Recipe.create_instance(
            [SmoothQuantModifier(), QuantizationModifier(scheme="W8A8")]
        )
    )
    assert not _can_reuse_calibration_outputs(
        Recipe.create_instance(GPTQModifier(scheme="W8A8"))
    )


def _checkpoint_tensors(path):
    tensors = {}
    for shard in path.glob("*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as file:
            tensors.update(
                {name: file.get_tensor(name) for name in file.keys()}
            )
    return tensors


def _calibration_data():
    return DataLoader(
        [
            {
                "input_ids": torch.tensor([1, 2, 3, 4]),
                "attention_mask": torch.ones(4, dtype=torch.long),
            },
            {
                "input_ids": torch.tensor([4, 3, 2, 1]),
                "attention_mask": torch.ones(4, dtype=torch.long),
            },
        ],
        batch_size=1,
    )


@pytest.mark.parametrize("failure_kind", ["device", "disk", "modifier"])
def test_admission_failure_does_not_prepare_target(
    tmp_path, monkeypatch, failure_kind
):
    from llmcompressor.streaming.admission import (
        DeviceMemoryBudget,
        DeviceMemoryError,
        DiskSpaceBudget,
        DiskSpaceError,
    )
    from llmcompressor.streaming.modifier_contract import ModifierContractError

    config = Qwen3Config(
        vocab_size=32, hidden_size=8, intermediate_size=16,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=4, max_position_embeddings=32, tie_word_embeddings=True,
    )
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(checkpoint, safe_serialization=True)
    prepared_roots = []
    original_prepare = SubgraphWeightSession.prepare

    def record_prepare(weight_session, plan, **kwargs):
        prepared_roots.extend(plan.module_names)
        return original_prepare(weight_session, plan, **kwargs)

    monkeypatch.setattr(SubgraphWeightSession, "prepare", record_prepare)
    recipe = _imatrix_recipe()
    if failure_kind == "device":
        monkeypatch.setattr(
            "llmcompressor.streaming.pipeline.DeviceMemoryBudget",
            lambda: DeviceMemoryBudget(available_bytes=0),
        )
        exception = DeviceMemoryError
    elif failure_kind == "disk":
        monkeypatch.setattr(
            "llmcompressor.streaming.pipeline.DiskSpaceBudget",
            lambda root: DiskSpaceBudget(root, available_bytes=lambda _root: 0),
        )
        exception = DiskSpaceError
    else:
        class UnknownMemoryQuantizer(QuantizationModifier):
            def estimate_sequential_memory(self, _module, _num_tokens):
                return None

        recipe = [UnknownMemoryQuantizer(scheme="W8A8", ignore=["lm_head"])]
        exception = ModifierContractError
    with pytest.raises(exception):
        streaming_oneshot(
            model=checkpoint, dataset=_calibration_data(),
            dataset_fingerprint="admission-failure", recipe=recipe,
            output_dir=tmp_path / "output", work_dir=tmp_path / "work",
            num_calibration_samples=2, max_seq_length=4,
            target_dtype=torch.float32, device="cpu",
        )

    assert all(not name.startswith("model.layers.") for name in prepared_roots)
    assert not (tmp_path / "output" / "FINALIZED").exists()


def test_prefetch_defers_when_current_writer_needs_host_capacity(tmp_path, monkeypatch):
    from llmcompressor.streaming.loading import HostMemoryBudget, HostMemoryError

    config = Qwen3Config(
        vocab_size=32, hidden_size=8, intermediate_size=16,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=4, max_position_embeddings=32, tie_word_embeddings=True,
    )
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(checkpoint, safe_serialization=True)
    deferred = []

    class Budget(HostMemoryBudget):
        def reserve(self, owner, required_bytes):
            if owner.endswith("completion headroom"):
                deferred.append(owner)
                raise HostMemoryError("capacity needed for current checkpoint")
            return super().reserve(owner, required_bytes)

    def unexpected_prefetch(*_args, **_kwargs):
        raise AssertionError("prefetch must defer when completion headroom is missing")

    monkeypatch.setattr("llmcompressor.streaming.pipeline.HostMemoryBudget", Budget)
    monkeypatch.setattr(SubgraphPrefetcher, "submit", unexpected_prefetch)
    output = streaming_oneshot(
        model=checkpoint, dataset=_calibration_data(),
        dataset_fingerprint="prefetch-admission", recipe=_imatrix_recipe(),
        output_dir=tmp_path / "output", work_dir=tmp_path / "work",
        num_calibration_samples=2, max_seq_length=4,
        target_dtype=torch.float32, device="cpu", async_save=True,
    )

    assert deferred
    assert (output / "FINALIZED").exists()


@pytest.mark.parametrize("allow_growth", [False, True])
def test_prefetch_rechecks_working_set_when_target_estimate_grows(
    tmp_path, monkeypatch, allow_growth
):
    from llmcompressor.streaming import pipeline
    from llmcompressor.streaming.admission import DeviceMemoryBudget, DeviceMemoryError

    config = Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(checkpoint, safe_serialization=True)
    estimates = {}
    growth_reservations = []
    budget = DeviceMemoryBudget(available_bytes=1 << 30, safety_reserve_fraction=0)
    original_reserve = budget.reserve
    original_estimate = pipeline.estimate_modifier_memory

    def growing_estimate(modifiers, modules, **kwargs):
        modules = tuple(modules)
        estimate = original_estimate(modifiers, modules, **kwargs)
        previous = estimates.get(modules, 0)
        estimates[modules] = previous + 1
        return replace(
            estimate, scratch_bytes=estimate.scratch_bytes + previous * (1 << 20)
        )

    def reserve(owner, required_bytes, **kwargs):
        if owner.endswith("additional device working set"):
            growth_reservations.append(required_bytes)
            if not allow_growth:
                raise DeviceMemoryError("injected capacity limit")
        return original_reserve(owner, required_bytes, **kwargs)

    monkeypatch.setattr(budget, "reserve", reserve)
    monkeypatch.setattr(pipeline, "DeviceMemoryBudget", lambda: budget)
    monkeypatch.setattr(pipeline, "estimate_modifier_memory", growing_estimate)
    arguments = {
        "model": checkpoint,
        "dataset": _calibration_data(),
        "dataset_fingerprint": "growing-prefetch-estimate",
        "recipe": _imatrix_recipe(),
        "output_dir": tmp_path / "output",
        "work_dir": tmp_path / "work",
        "num_calibration_samples": 2,
        "max_seq_length": 4,
        "target_dtype": torch.float32,
        "device": "cpu",
    }
    if allow_growth:
        output = streaming_oneshot(**arguments)
        assert (output / "FINALIZED").is_file()
        assert len(growth_reservations) == 2
    else:
        with pytest.raises(DeviceMemoryError, match="injected capacity limit"):
            streaming_oneshot(**arguments)
        assert not (tmp_path / "output" / "FINALIZED").exists()
    assert growth_reservations
    assert all(required > 0 for required in growth_reservations)
    assert not budget._reservations


@pytest.mark.parametrize("quantizer_class", [QuantizationModifier, GPTQModifier])
@pytest.mark.parametrize("fail_initialization", [False, True])
def test_streaming_scopes_observers_to_resident_group_and_cleans_up(
    tmp_path, monkeypatch, quantizer_class, fail_initialization
):
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(checkpoint, safe_serialization=True)
    groups = []
    captured = {}
    original_start = QuantizationMixin.start_layerwise_calibration

    def check_residency(modifier, model, modules):
        captured.update(model=model, modifier=modifier)
        assert not modifier._calibration_hooks
        assert not any(hasattr(module, "weight_observer") for module in model.modules())
        current = set(modules)
        for module in modules:
            weight = getattr(module, "weight", None)
            if weight is not None:
                assert not weight.is_meta
        original_start(modifier, model, modules)
        observers = [
            module for module in model.modules() if hasattr(module, "weight_observer")
        ]
        assert observers
        assert set(observers).issubset(current)
        groups.append(observers)
        if fail_initialization:
            raise RuntimeError("injected group initialization failure")

    monkeypatch.setattr(
        QuantizationMixin, "start_layerwise_calibration", check_residency
    )
    quantizer = quantizer_class(
        scheme="W8A8", ignore=["lm_head"], weight_observer="imatrix_mse"
    )
    arguments = {
        "model": checkpoint,
        "dataset": _calibration_data(),
        "dataset_fingerprint": "a" * 64,
        "recipe": quantizer,
        "output_dir": tmp_path / "output",
        "work_dir": tmp_path / "work",
        "num_calibration_samples": 2,
        "max_seq_length": 4,
        "target_dtype": torch.float32,
    }
    if fail_initialization:
        with pytest.raises(RuntimeError, match="injected group initialization failure"):
            streaming_oneshot(**arguments)
        assert len(groups) == 1
    else:
        streaming_oneshot(**arguments)
        assert len(groups) == 2

    assert not captured["modifier"]._calibration_hooks
    assert not captured["modifier"]._hooks
    assert not any(
        hasattr(module, "weight_observer") for module in captured["model"].modules()
    )
    assert all(parameter.is_meta for parameter in captured["model"].parameters())


def _imatrix_recipe():
    return [
        QuantizationModifier(
            scheme="W8A8",
            targets=["Linear"],
            weight_observer="imatrix_mse",
            ignore=["lm_head"],
        ),
    ]


def _imatrix_recipe_with_scale_dtype(scale_dtype: torch.dtype | None):
    scheme = QuantizationScheme(
        targets=["Linear"],
        weights=QuantizationArgs(
            num_bits=8,
            type="int",
            strategy="channel",
            symmetric=True,
            observer="imatrix_mse",
            scale_dtype=scale_dtype,
        ),
        input_activations=QuantizationArgs(
            num_bits=8,
            type="int",
            strategy="token",
            dynamic=True,
        ),
    )
    return [
        QuantizationModifier(config_groups={"group_0": scheme}, ignore=["lm_head"]),
    ]


def _seed_incompatible_run_metadata(
    checkpoint, work_dir, *, replace_existing=False
):
    _initialize_run(
        checkpoint=checkpoint,
        artifact_dir=work_dir / "artifacts",
        recipe=Recipe.create_instance(_imatrix_recipe()),
        dataset_fingerprint="stale-dataset",
        targets=("stale.target",),
        materializer=CastWeightMaterializer(),
        target_dtype=torch.float32,
        num_samples=7,
        max_seq_length=17,
        seed=11,
        pack_to_int8=False,
        replace_existing=replace_existing,
    )


def test_direct_target_write_does_not_retain_tensor(tmp_path):
    import gc
    import weakref

    class Loaded:
        model = torch.nn.Module()

        def state_tensors_under(self, _module_names):
            tensor = torch.ones(8)
            references.append(weakref.ref(tensor))
            yield "layer.weight", tensor

    class Writer:
        def write_shard(self, _shard_id, tensors, **_kwargs):
            assert set(tensors) == {"layer.weight"}

    references = []
    written = _write_loaded_target_direct(Writer(), Loaded(), "layer", "target-0")
    gc.collect()

    assert written == {"layer.weight"}
    assert references[0]() is None


def test_direct_target_write_reserves_before_w4a8_cpu_snapshot(monkeypatch):
    class Loaded:
        model = torch.nn.Module()
        model.layer = torch.nn.Linear(4, 2, bias=False)
        model.layer.quantization_scheme = QuantizationScheme(
            targets=["layer"],
            weights=QuantizationArgs(
                num_bits=4,
                type="int",
                strategy="channel",
                symmetric=True,
            ),
            input_activations=QuantizationArgs(
                num_bits=8,
                type="int",
                strategy="token",
                dynamic=True,
            ),
        )

        def state_tensors_under(self, _module_names):
            yield "layer.weight", torch.tensor(
                [[-8, -1, 0, 7], [1, 2, 3, 4]], dtype=torch.int8
            )

    class Writer:
        @staticmethod
        def estimate_snapshot_bytes(tensors):
            return sum(tensor.nbytes for tensor in tensors.values())

        def write_shard(self, _shard_id, tensors, **kwargs):
            assert tensors["layer.weight"].device.type == "cpu"
            assert kwargs["owned_cpu_tensors"] == {"layer.weight"}
            assert kwargs["reservation"] is reservation
            captured.update(
                {name: value.clone() for name, value in tensors.items()}
            )
            assert kwargs["quantized_modules"] == {"layer": "int-quantized"}

    class Reservation:
        def close(self):
            pass

    class Budget:
        def reserve(self, owner, required):
            assert owner == "checkpoint shard target-0"
            assert required == 12
            events.append("reserve")
            return reservation

    captured = {}
    events = []
    reservation = Reservation()
    original_prepare = prepare_quantized_tensor_for_save

    def record_prepare(*args, **kwargs):
        assert events == ["reserve"]
        events.append("pack")
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(
        "llmcompressor.streaming.pipeline.prepare_quantized_tensor_for_save",
        record_prepare,
    )
    written = _write_loaded_target_direct(
        Writer(),
        Loaded(),
        "layer",
        "target-0",
        host_budget=Budget(),
    )

    assert written == {"layer.weight"}
    assert events == ["reserve", "pack"]
    assert captured["layer.weight"].shape == (2, 2)
    assert captured["layer.weight"].tolist() == [[-8, 112], [33, 67]]


@pytest.mark.parametrize("async_save", [False, True])
def test_pretrained_streaming_packs_w4a8_final_shard(tmp_path, async_save):
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(
        checkpoint, safe_serialization=True
    )
    scheme = QuantizationScheme(
        targets=["Linear"],
        weights=QuantizationArgs(
            num_bits=4,
            type="int",
            strategy="channel",
            symmetric=True,
            observer="imatrix_mse",
        ),
        input_activations=QuantizationArgs(
            num_bits=8,
            type="int",
            strategy="token",
            dynamic=True,
        ),
    )

    output = streaming_oneshot(
        model=checkpoint,
        dataset=_calibration_data(),
        dataset_fingerprint="7" * 64,
        recipe=[
            QuantizationModifier(
                config_groups={"group_0": scheme}, ignore=["lm_head"]
            ),
        ],
        output_dir=tmp_path / "output",
        work_dir=tmp_path / "work",
        num_calibration_samples=2,
        max_seq_length=4,
        target_dtype=torch.float32,
        async_save=async_save,
    )

    tensors = _checkpoint_tensors(output)
    weight = tensors["model.layers.0.self_attn.q_proj.weight"]
    assert weight.dtype is torch.int8
    assert weight.shape == (8, 4)
    saved_config = json.loads((output / "config.json").read_text())
    assert saved_config["quantization_config"]["format"] == "int-quantized"
    assert not (tmp_path / "work/staging/transactions").exists()


def test_empty_device_cache_dispatches_to_execution_backend(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("cuda"))

    _empty_device_cache(torch.device("cuda:0"))
    _empty_device_cache(torch.device("cpu"))

    assert calls == ["cuda"]


def test_stage_logger_only_monitors_execution_device():
    model = torch.nn.Module()

    assert _stage_logger(model, "cuda-stage", torch.device("cuda:3")).device_ids == (
        3,
    )
    assert _stage_logger(model, "cpu-stage", torch.device("cpu")).device_ids == ()


def test_debug_value_summary_reports_zero_and_nonfinite_tensors():
    summary = _debug_value_summary(
        {
            "zeros": torch.zeros(2, 3),
            "empty": torch.empty(0),
            "nonfinite": torch.tensor([1.0, float("nan")]),
            "tokens": torch.tensor([[1, 2]]),
        }
    )

    assert summary["zeros"]["all_zero"] is True
    assert summary["zeros"]["finite"] is True
    assert summary["zeros"]["abs_max"] == 0.0
    assert summary["empty"]["empty"] is True
    assert "all_zero" not in summary["empty"]
    assert summary["nonfinite"]["finite"] is False
    assert summary["tokens"]["all_zero"] is False


def test_debug_boundary_identifies_producer_and_consumer():
    records = []
    sink = streaming_logger.add(
        lambda message: records.append(message.record["message"]), level="DEBUG"
    )
    try:
        _debug_boundary(
            "propagated",
            boundary=2,
            batch=0,
            producer="model.layers.1",
            consumer="model.mtp.0",
            value={"hidden": torch.ones(1, 2, 3)},
        )
    finally:
        streaming_logger.remove(sink)

    assert len(records) == 1
    assert "producer=model.layers.1" in records[0]
    assert "consumer=model.mtp.0" in records[0]
    assert "'all_zero': False" in records[0]


def test_pretrained_streaming_writes_each_subgraph_as_final_shard(
    tmp_path, monkeypatch
):
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    torch.manual_seed(7)
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(
        checkpoint, safe_serialization=True
    )
    dataset = DataLoader(
        [
            {
                "input_ids": torch.tensor([1, 2, 3, 4]),
                "attention_mask": torch.ones(4, dtype=torch.long),
            }
        ],
        batch_size=1,
    )
    monkeypatch.setattr(
        "llmcompressor.streaming.pipeline.StreamingCheckpointWriter."
        "assemble_shards",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("default streaming path must not assemble shards")
        ),
    )
    active_installation = False
    installed_devices = []
    original_installed = SubgraphWeightSession.installed

    @contextmanager
    def record_installation(session, prepared):
        nonlocal active_installation
        assert not active_installation
        with original_installed(session, prepared) as loaded:
            active_installation = True
            try:
                if loaded.module_names:
                    installed_devices.append(prepared.device)
                yield loaded
            finally:
                active_installation = False

    monkeypatch.setattr(SubgraphWeightSession, "installed", record_installation)
    output = streaming_oneshot(
        model=checkpoint,
        dataset=dataset,
        dataset_fingerprint="d" * 64,
        recipe=[
            QuantizationModifier(
                scheme="W8A8",
                targets=["Linear"],
                weight_observer="imatrix_mse",
                ignore=["lm_head"],
            ),
        ],
        output_dir=tmp_path / "output",
        work_dir=tmp_path / "work",
        num_calibration_samples=1,
        max_seq_length=4,
        target_dtype=torch.float32,
        async_save=True,
        device="cpu",
    )

    assert (output / "FINALIZED").is_file()
    saved_recipe = yaml.safe_load((output / "recipe.yaml").read_text())
    saved_modifiers = saved_recipe["default_stage"]["default_modifiers"]
    assert set(saved_modifiers) == {"QuantizationModifier"}
    staging = tmp_path / "work" / "staging"
    assert not (staging / "transactions").exists()
    assert not list(staging.rglob("*.bin"))
    output_shards = {path.name for path in output.glob("*.safetensors")}
    assert "model-subgraph-00000.safetensors" in output_shards
    assert "model-subgraph-00001.safetensors" in output_shards
    assert not list(
        (tmp_path / "work" / "artifacts" / "statistics").glob(
            "target-*"
        )
    )
    assert not (tmp_path / "work" / "boundaries").exists()
    assert not staging.exists()
    assert not (tmp_path / "work" / "publish").exists()
    assert installed_devices
    assert set(installed_devices) == {torch.device("cpu")}

    resumed = streaming_oneshot(
        model=checkpoint,
        dataset=dataset,
        dataset_fingerprint="d" * 64,
        recipe=[
            QuantizationModifier(
                scheme="W8A8",
                targets=["Linear"],
                weight_observer="imatrix_mse",
                ignore=["lm_head"],
            ),
        ],
        output_dir=output,
        work_dir=tmp_path / "work",
        num_calibration_samples=1,
        max_seq_length=4,
        target_dtype=torch.float32,
    )
    assert resumed == output


def test_pretrained_streaming_overwrites_output_only_when_requested(tmp_path):
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(
        checkpoint, safe_serialization=True
    )
    output = tmp_path / "output"
    output.mkdir()
    (output / "old-file").write_text("old")

    result = streaming_oneshot(
        model=checkpoint,
        dataset=_calibration_data(),
        dataset_fingerprint="8" * 64,
        recipe=_imatrix_recipe(),
        output_dir=output,
        work_dir=tmp_path / "work",
        num_calibration_samples=1,
        max_seq_length=4,
        target_dtype=torch.float32,
        overwrite_output=True,
    )

    assert result == output
    assert (output / "FINALIZED").is_file()
    assert not (output / "old-file").exists()
    assert not (tmp_path / "work" / "publish").exists()
    assert not (tmp_path / "work" / "replaced-output").exists()


def test_normal_mode_replaces_incompatible_metadata_then_cleans_work(tmp_path):
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(
        checkpoint, safe_serialization=True
    )
    work = tmp_path / "work"
    _seed_incompatible_run_metadata(checkpoint, work)
    # A failed direct write may have left the first shard in the publish directory.
    publish = work / "publish"
    publish.mkdir()
    (publish / "model-subgraph-00000.safetensors").write_bytes(b"stale")

    output = streaming_oneshot(
        model=checkpoint,
        dataset=_calibration_data(),
        dataset_fingerprint="current-dataset",
        recipe=_imatrix_recipe(),
        output_dir=tmp_path / "output",
        work_dir=work,
        num_calibration_samples=1,
        max_seq_length=4,
        target_dtype=torch.float32,
    )

    assert (output / "FINALIZED").is_file()
    assert not work.exists()


def test_checkpoint_progress_rejects_incompatible_run_metadata(tmp_path):
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(
        checkpoint, safe_serialization=True
    )
    work = tmp_path / "work"
    _seed_incompatible_run_metadata(checkpoint, work)

    with pytest.raises(ArtifactCompatibilityError, match="changed sections"):
        streaming_oneshot(
            model=checkpoint,
            dataset=_calibration_data(),
            dataset_fingerprint="current-dataset",
            recipe=_imatrix_recipe(),
            output_dir=tmp_path / "output",
            work_dir=work,
            num_calibration_samples=1,
            max_seq_length=4,
            target_dtype=torch.float32,
            checkpoint_progress=True,
        )


def test_finalize_only_publishes_completed_direct_writer_shards(
    tmp_path, monkeypatch
):
    from llmcompressor.streaming.finalize import finalize_streaming_checkpoint

    config = Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(
        checkpoint, safe_serialization=True
    )
    work = tmp_path / "work"
    output = tmp_path / "output"
    kwargs = {
        "model": checkpoint,
        "dataset_fingerprint": "current-dataset",
        "recipe": _imatrix_recipe_with_scale_dtype(None),
        "output_dir": output,
        "work_dir": work,
        "num_calibration_samples": 1,
        "max_seq_length": 4,
        "target_dtype": torch.float32,
    }

    def fail_finalize(**_kwargs):
        raise RuntimeError("injected finalization failure")

    monkeypatch.setattr(
        "llmcompressor.streaming.pretrained.finalize_streaming_checkpoint",
        fail_finalize,
    )
    with pytest.raises(RuntimeError, match="injected finalization failure"):
        streaming_oneshot(dataset=_calibration_data(), **kwargs)
    assert (work / "publish/.streaming-state").is_dir()
    for shard in (work / "publish").glob("model-static-*.safetensors"):
        shard.unlink()
    for state in (work / "publish/.streaming-state").glob(
        "model-static-*.safetensors.json"
    ):
        state.unlink()
    assert not list((work / "publish").glob("model-static-*.safetensors"))

    _seed_incompatible_run_metadata(
        checkpoint, work, replace_existing=True
    )
    run_pipeline = Mock(side_effect=AssertionError("pipeline must not run"))
    monkeypatch.setattr(
        "llmcompressor.streaming.pretrained.run_subgraph_streaming_pipeline",
        run_pipeline,
    )
    monkeypatch.setattr(
        "llmcompressor.streaming.pretrained.finalize_streaming_checkpoint",
        finalize_streaming_checkpoint,
    )

    incompatible_kwargs = {
        **kwargs,
        "recipe": _imatrix_recipe_with_scale_dtype(torch.float32),
    }
    with pytest.raises(
        ArtifactCompatibilityError, match="belongs to a different run"
    ):
        streaming_oneshot(
            dataset=_calibration_data(),
            finalize_only=True,
            **incompatible_kwargs,
        )

    recovery_kwargs = {
        **kwargs,
        "recipe": _imatrix_recipe_with_scale_dtype(None),
    }
    result = streaming_oneshot(
        dataset=_calibration_data(), finalize_only=True, **recovery_kwargs
    )

    assert result == output
    assert (output / "FINALIZED").is_file()
    assert list(output.glob("model-static-*.safetensors"))
    assert not run_pipeline.called
    assert not work.exists()


def test_checkpoint_progress_persists_boundaries_and_prefetches(tmp_path, monkeypatch):
    from llmcompressor.streaming.finalize import finalize_streaming_checkpoint

    config = Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(
        checkpoint, safe_serialization=True
    )
    submitted = []
    original_submit = SubgraphPrefetcher.submit

    def record_submit(prefetcher, plan, **kwargs):
        submitted.append(plan.module_names)
        return original_submit(prefetcher, plan, **kwargs)

    monkeypatch.setattr(SubgraphPrefetcher, "submit", record_submit)

    work = tmp_path / "output.work"
    arguments = {
        "model": checkpoint,
        "dataset_fingerprint": "9" * 64,
        "output_dir": tmp_path / "output",
        "work_dir": work,
        "num_calibration_samples": 2,
        "max_seq_length": 4,
        "target_dtype": torch.float32,
        "checkpoint_progress": True,
        "device": "cpu",
    }

    def fail_finalize(**_kwargs):
        raise RuntimeError("injected finalization failure")

    monkeypatch.setattr(
        "llmcompressor.streaming.pretrained.finalize_streaming_checkpoint",
        fail_finalize,
    )
    with pytest.raises(RuntimeError, match="injected finalization failure"):
        streaming_oneshot(
            dataset=_calibration_data(), recipe=_imatrix_recipe(), **arguments
        )

    assert submitted
    transaction = work / "staging/transactions/subgraph-00000/metadata.json"
    assert '"boundary": {' in transaction.read_text()

    monkeypatch.setattr(
        "llmcompressor.streaming.pretrained.finalize_streaming_checkpoint",
        finalize_streaming_checkpoint,
    )
    result = streaming_oneshot(
        dataset=_calibration_data(), recipe=_imatrix_recipe(), **arguments
    )

    assert (result / "FINALIZED").is_file()
    assert not work.exists()


@pytest.mark.parametrize("targets_per_subgraph", [1, 2])
def test_streaming_gptq_matches_sequential_oneshot(
    tmp_path, monkeypatch, targets_per_subgraph
):
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    torch.manual_seed(11)
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(
        checkpoint, safe_serialization=True
    )
    recipe = GPTQModifier(
        config_groups={
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": 8,
                },
            }
        },
        ignore=["lm_head"],
        actorder=None,
        block_size=8,
    )

    baseline = tmp_path / "baseline"
    oneshot(
        model=str(checkpoint),
        dataset=_calibration_data(),
        recipe=recipe,
        output_dir=baseline,
        num_calibration_samples=2,
        max_seq_length=4,
        precision="float32",
        pipeline="sequential",
        sequential_targets=["Qwen3DecoderLayer"],
        sequential_targets_per_subgraph=targets_per_subgraph,
    )

    remaining_statistics = []
    sample_counts = []
    metadata_reads = []
    original = GPTQModifier.compress_module_list
    original_get = InMemoryBoundaryActivationStore.get

    def record_get(store, boundary, batch, *, device="cpu"):
        if torch.device(device).type == "meta":
            metadata_reads.append((boundary, batch))
        return original_get(store, boundary, batch, device=device)

    def record_release(self, modules, *, batch_size_cap=None):
        sample_counts.extend(count.item() for count in self._num_samples.values())
        result = original(self, modules, batch_size_cap=batch_size_cap)
        remaining_statistics.append(
            (len(self._hessians), len(self._num_samples))
        )
        return result

    monkeypatch.setattr(GPTQModifier, "compress_module_list", record_release)
    monkeypatch.setattr(InMemoryBoundaryActivationStore, "get", record_get)
    streamed = streaming_oneshot(
        model=checkpoint,
        dataset=_calibration_data(),
        dataset_fingerprint="e" * 64,
        recipe=GPTQModifier(
            config_groups={
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4,
                        "type": "int",
                        "symmetric": True,
                        "strategy": "group",
                        "group_size": 8,
                    },
                }
            },
            ignore=["lm_head"],
            actorder=None,
            block_size=8,
        ),
        output_dir=tmp_path / "streamed",
        work_dir=tmp_path / "work",
        num_calibration_samples=2,
        max_seq_length=4,
        target_dtype=torch.float32,
        sequential_targets_per_subgraph=targets_per_subgraph,
    )

    expected = _checkpoint_tensors(baseline)
    actual = _checkpoint_tensors(streamed)
    assert set(actual) == set(expected)
    for name in expected:
        assert torch.equal(actual[name], expected[name]), name
    assert remaining_statistics
    assert all(counts == (0, 0) for counts in remaining_statistics)
    assert sample_counts
    assert set(sample_counts) == {2}
    assert metadata_reads == [
        (boundary, batch)
        for boundary in range(0, 2, targets_per_subgraph)
        for batch in range(2)
    ]


@pytest.mark.parametrize("use_imatrix", [False, True])
def test_streaming_imatrix_rtn_matches_sequential_oneshot(
    tmp_path, monkeypatch, use_imatrix
):
    def recipe():
        return _imatrix_recipe() if use_imatrix else [
            QuantizationModifier(scheme="W8A8", ignore=["lm_head"])
        ]

    config = Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    torch.manual_seed(13)
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(
        checkpoint, safe_serialization=True
    )

    baseline = tmp_path / "baseline"
    oneshot(
        model=str(checkpoint),
        dataset=_calibration_data(),
        recipe=recipe(),
        output_dir=baseline,
        num_calibration_samples=2,
        max_seq_length=4,
        precision="float32",
        pipeline="sequential",
        sequential_targets=["Qwen3DecoderLayer"],
    )

    quantization_states = []
    original_forward = Subgraph.forward

    def record_quantization_state(subgraph, model, *args, **kwargs):
        states = tuple(
            module.quantization_enabled
            for module in subgraph.submodules(model)
            if hasattr(module, "quantization_scheme")
        )
        if states:
            quantization_states.append(states)
        return original_forward(subgraph, model, *args, **kwargs)

    monkeypatch.setattr(Subgraph, "forward", record_quantization_state)
    streamed = streaming_oneshot(
        model=checkpoint,
        dataset=_calibration_data(),
        dataset_fingerprint="f" * 64,
        recipe=recipe(),
        output_dir=tmp_path / "streamed",
        work_dir=tmp_path / "work",
        num_calibration_samples=2,
        max_seq_length=4,
        target_dtype=torch.float32,
    )

    # Calibration and propagation should both bypass fake-quant QDQ, matching
    # the ordinary sequential pipeline. The latter propagates algorithmic
    # in-place weight changes (for example GPTQ), not simulated RTN outputs.
    assert quantization_states
    assert all(
        enabled is False
        for states in quantization_states
        for enabled in states
    )

    expected = _checkpoint_tensors(baseline)
    actual = _checkpoint_tensors(streamed)
    assert set(actual) == set(expected)
    for name in expected:
        assert torch.equal(actual[name], expected[name]), name


@pytest.mark.parametrize("checkpoint_progress", [False, True])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            os.environ.get("LLMCOMPRESSOR_TEST_CUDA_DEVICE", "cuda:0"),
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA is unavailable"
            ),
        ),
    ],
)
def test_rtn_reuses_calibration_forward_and_preserves_quantized_checkpoint(
    tmp_path, monkeypatch, checkpoint_progress, device
):
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    torch.manual_seed(13)
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).to(dtype).save_pretrained(
        checkpoint, safe_serialization=True
    )
    calls = []
    original_forward = Subgraph.forward

    def record_forward(subgraph, model, *args, **kwargs):
        if any(
            hasattr(module, "quantization_scheme")
            for module in subgraph.submodules(model)
        ):
            calls.append(1)
        return original_forward(subgraph, model, *args, **kwargs)

    monkeypatch.setattr(Subgraph, "forward", record_forward)

    def run(name, propagate_error=None):
        return streaming_oneshot(
            model=checkpoint,
            dataset=_calibration_data(),
            dataset_fingerprint="d" * 64,
            recipe=_imatrix_recipe(),
            output_dir=tmp_path / name,
            work_dir=tmp_path / f"{name}-work",
            num_calibration_samples=2,
            max_seq_length=4,
            target_dtype=dtype,
            device=device,
            checkpoint_progress=checkpoint_progress,
            propagate_error=propagate_error,
        )

    reused = run("reused")
    assert len(calls) == 4  # Two layers, two batches, one calibration pass.
    calls.clear()
    with pytest.warns(UserWarning, match="has no effect for QuantizationModifier"):
        recomputed = run("recomputed", propagate_error=True)
    # RTN compression follows propagation, so an explicit True is downgraded.
    assert len(calls) == 4
    actual = _checkpoint_tensors(reused)
    expected = _checkpoint_tensors(recomputed)
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


def _assert_streaming_matches_oneshot(
    tmp_path, *, transform, quantizer, fingerprint, targets_per_subgraph=1,
    propagate_error=None,
):
    transform_instance = transform() if transform is not None else None
    transform_name = (
        type(transform_instance).__name__ if transform_instance is not None else ""
    )
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    torch.manual_seed(17)
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(
        checkpoint, safe_serialization=True
    )

    baseline = tmp_path / "baseline"
    oneshot(
        model=str(checkpoint),
        dataset=_calibration_data(),
        recipe=(
            [quantizer()]
            if transform_instance is None
            else [transform_instance, quantizer()]
        ),
        output_dir=baseline,
        num_calibration_samples=2,
        max_seq_length=4,
        precision="float32",
        pipeline="sequential",
        sequential_targets=["Qwen3DecoderLayer"],
        sequential_targets_per_subgraph=targets_per_subgraph,
        **({"propagate_error": propagate_error} if propagate_error is not None else {}),
    )
    streamed = streaming_oneshot(
        model=checkpoint,
        dataset=_calibration_data(),
        dataset_fingerprint=fingerprint * 64,
        recipe=(
            [quantizer()]
            if transform_instance is None
            else [transform(), quantizer()]
        ),
        output_dir=tmp_path / "streamed",
        work_dir=tmp_path / "work",
        num_calibration_samples=2,
        max_seq_length=4,
        target_dtype=torch.float32,
        sequential_targets_per_subgraph=targets_per_subgraph,
        propagate_error=propagate_error,
    )

    expected = _checkpoint_tensors(baseline)
    actual = _checkpoint_tensors(streamed)
    assert set(actual) == set(expected)
    for name in expected:
        assert actual[name].shape == expected[name].shape, name
        assert actual[name].dtype == expected[name].dtype, name
        if (
            expected[name].dtype.is_floating_point
            and transform_name != "AWQModifier"
        ):
            torch.testing.assert_close(
                actual[name],
                expected[name],
                rtol=3e-3,
                atol=3e-5,
                msg=lambda message: f"{name}: {message}",
            )

    sample = next(iter(_calibration_data()))
    expected_model = AutoModelForCausalLM.from_pretrained(
        baseline, local_files_only=True, dtype=torch.float32
    ).eval()
    actual_model = AutoModelForCausalLM.from_pretrained(
        streamed, local_files_only=True, dtype=torch.float32
    ).eval()
    with torch.no_grad():
        expected_logits = expected_model(**sample).logits
        actual_logits = actual_model(**sample).logits
    torch.testing.assert_close(
        actual_logits, expected_logits, rtol=2e-2, atol=2e-3
    )


@pytest.mark.parametrize(
    "quantizer_type,propagate_error",
    [
        (QuantizationModifier, False),
        (GPTQModifier, False),
        (GPTQModifier, True),
    ],
)
def test_streaming_propagation_switch_matches_sequential_oneshot(
    tmp_path, propagate_error, quantizer_type
):
    _assert_streaming_matches_oneshot(
        tmp_path,
        transform=lambda: None,
        quantizer=lambda: quantizer_type(
            scheme="W8A8", ignore=["lm_head"]
        ),
        fingerprint="9",
        propagate_error=propagate_error,
    )


def test_streaming_smoothquant_matches_sequential_oneshot(tmp_path):
    _assert_streaming_matches_oneshot(
        tmp_path,
        transform=lambda: SmoothQuantModifier(smoothing_strength=0.5),
        quantizer=lambda: QuantizationModifier(
            scheme="W8A8", ignore=["lm_head"]
        ),
        fingerprint="6",
    )


def test_streaming_grouped_targets_match_sequential_oneshot(tmp_path):
    _assert_streaming_matches_oneshot(
        tmp_path,
        transform=lambda: None,
        quantizer=lambda: QuantizationModifier(
            scheme="W8A8", ignore=["lm_head"]
        ),
        fingerprint="8",
        targets_per_subgraph=2,
    )


def test_streaming_awq_matches_sequential_oneshot(tmp_path):
    _assert_streaming_matches_oneshot(
        tmp_path,
        transform=lambda: AWQModifier(n_grid=3, duo_scaling=False),
        quantizer=lambda: QuantizationModifier(
            config_groups={
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8,
                        "type": "int",
                        "symmetric": True,
                        "strategy": "group",
                        "group_size": 8,
                    },
                }
            },
            ignore=["lm_head"],
        ),
        fingerprint="7",
    )


@pytest.mark.parametrize("checkpoint_progress", [False, True])
def test_pretrained_output_checks_inputs_and_shards(
    tmp_path, monkeypatch, checkpoint_progress
):
    config = Qwen3Config(
        vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=4,
        max_position_embeddings=32, tie_word_embeddings=True,
    )
    checkpoint = tmp_path / "checkpoint"
    Qwen3ForCausalLM(config).save_pretrained(checkpoint, safe_serialization=True)
    work = tmp_path / "work"

    def run(**changes):
        kwargs = dict(
            model=checkpoint,
            dataset=_calibration_data(),
            dataset_fingerprint="same",
            recipe=_imatrix_recipe(),
            output_dir=tmp_path / "output",
            work_dir=work,
            num_calibration_samples=2,
            max_seq_length=4,
            target_dtype=torch.float32,
            checkpoint_progress=checkpoint_progress,
            device="cpu",
        )
        return streaming_oneshot(**{**kwargs, **changes})

    output = run()
    monkeypatch.setattr(
        "llmcompressor.streaming.pretrained.run_subgraph_streaming_pipeline",
        Mock(side_effect=AssertionError("must not requantize")),
    )
    assert run() == output
    assert not work.exists()
    changed = _calibration_data()
    changed.dataset[0]["input_ids"][0] = 7
    for change in (
        {"dataset": changed},
        {"recipe": [QuantizationModifier(scheme="W8A8", ignore=["lm_head"])]},
        {"processor_identity": {"version": 2}},
    ):
        with pytest.raises(ArtifactCompatibilityError, match="different run"):
            run(**change)
    next(output.glob("*.safetensors")).unlink()
    with pytest.raises(ArtifactCompatibilityError, match="changed published"):
        run()
    assert not work.exists()
