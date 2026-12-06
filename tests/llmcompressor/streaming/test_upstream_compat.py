import gc
import weakref
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from llmcompressor.core import Data, State
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.streaming.calibration import named_calibration_modules
from llmcompressor.streaming.loading.target import build_meta_model
from llmcompressor.utils.dev import _disable_hub_kernels_on_load
from llmcompressor.utils.helpers import disable_hf_kernels


@pytest.mark.parametrize("explicit", [None, False, True])
def test_load_context_disables_hub_kernels_without_overriding_caller(explicit):
    class Model:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return kwargs

    kwargs = {} if explicit is None else {"use_kernels": explicit}
    with _disable_hub_kernels_on_load(Model):
        result = Model.from_pretrained("unused", **kwargs)

    assert result["use_kernels"] is (False if explicit is None else explicit)
    assert Model.from_pretrained("unused") == {}


def test_meta_factory_disables_hf_kernels_before_residency(monkeypatch):
    events = []

    def factory():
        events.append("factory")
        return nn.Linear(4, 4)

    def disable(model):
        assert model.weight.is_meta
        events.append("disable")

    monkeypatch.setattr(
        "llmcompressor.streaming.loading.target.disable_hf_kernels", disable
    )
    model = build_meta_model(factory)

    assert model.weight.is_meta
    assert events == ["factory", "disable"]


def test_disable_hf_kernels_resets_loaded_model_once(monkeypatch):
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
    )
    model._use_kernels = True

    def reset(enabled):
        model._use_kernels = enabled

    reset_mock = Mock(side_effect=reset)
    monkeypatch.setattr(model, "set_use_kernels", reset_mock, raising=False)

    disable_hf_kernels(model)
    disable_hf_kernels(model)

    reset_mock.assert_called_once_with(False)
    assert model.config.disable_custom_kernels is True


def test_named_window_reuses_topology_without_full_model_scan(monkeypatch):
    model = nn.ModuleDict({"layers": nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])})
    assert named_calibration_modules(model, [model["layers"][0]]) == {
        "layers.0": model["layers"][0]
    }

    def unexpected_scan(*args, **kwargs):
        raise AssertionError("Later windows must not rescan the model")

    monkeypatch.setattr(model, "named_modules", unexpected_scan)
    assert named_calibration_modules(model, [model["layers"][1]]) == {
        "layers.1": model["layers"][1]
    }


def test_named_window_does_not_keep_model_or_weights_alive():
    model = nn.Sequential(nn.Linear(4, 4))
    reference = weakref.ref(model)
    weight_reference = weakref.ref(model[0].weight)
    assert tuple(named_calibration_modules(model, [model[0]])) == ("0",)
    del model
    gc.collect()

    assert reference() is None
    assert weight_reference() is None


@pytest.mark.parametrize("has_data", [False, True])
def test_upstream_state_controls_default_observer_in_scoped_window(has_data):
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    state = State(
        model=model,
        data=Data(calib=[torch.ones(1, 4)] if has_data else None),
    )
    modifier = QuantizationModifier(targets="Linear", scheme="W8A16")

    modifier.start_layerwise_calibration(state, model, {"0": model[0]})

    expected = "imatrix_mse" if has_data else "memoryless_minmax"
    assert model[0].quantization_scheme.weights.observer == expected
    assert (
        modifier.resolved_config.config_groups["group_0"].weights.observer == expected
    )
    assert not hasattr(model[1], "quantization_scheme")
    modifier.end_layerwise_calibration([model[0]])
