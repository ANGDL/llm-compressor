from copy import deepcopy

import pytest
import torch
from compressed_tensors.compressors import compress_module
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    QuantizationStatus,
)
from compressed_tensors.quantization.lifecycle.initialize import (
    initialize_module_for_quantization,
)
from compressed_tensors.utils import get_direct_state_dict

import llmcompressor.streaming.pipeline as pipeline
from llmcompressor.streaming.loading.host_memory import (
    HostMemoryBudget,
    HostMemoryError,
)
from llmcompressor.streaming.pipeline import _compress_integer_module_on_cpu


def make_module(bits, strategy, symmetric, device="cpu"):
    module = torch.nn.Linear(7, 3, bias=False, device=device)
    module.requires_grad_(False)
    kwargs = {"block_structure": [2, 4]} if strategy == "block" else {}
    scheme = QuantizationScheme(
        targets=["Linear"],
        format="int-quantized",
        weights=QuantizationArgs(
            num_bits=bits,
            strategy=strategy,
            symmetric=symmetric,
            scale_dtype=torch.float32,
            **kwargs,
        ),
        input_activations=QuantizationArgs(
            num_bits=8, strategy="token", symmetric=True, dynamic=True
        ),
    )
    initialize_module_for_quantization(module, scheme)
    with torch.no_grad():
        module.weight.copy_(
            torch.arange(21, device=device).reshape(3, 7).float() / 8 - 1
        )
        module.weight_scale.fill_(0.125)
        module.weight_zero_point.fill_(0 if symmetric else 2)
    module.quantization_status = QuantizationStatus.FROZEN
    return module


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("strategy", ["channel", "block"])
@pytest.mark.parametrize("symmetric", [False, True])
def test_cpu_integer_compression_matches_original_compressor(bits, strategy, symmetric):
    module = make_module(bits, strategy, symmetric)
    reference = deepcopy(module)
    scale = module.weight_scale
    compress_module(reference)
    budget = HostMemoryBudget(
        safety_reserve_bytes=0,
        system_available=lambda: 2**20,
        cgroup_available=lambda: None,
    )

    _compress_integer_module_on_cpu(module, budget)

    actual = get_direct_state_dict(module)
    expected = get_direct_state_dict(reference)
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(actual[name], value, rtol=0, atol=0)
        else:
            assert actual[name] is value
    assert module.weight.dtype == torch.int8
    assert module.weight_scale.data_ptr() == scale.data_ptr()
    assert module.quantization_status == QuantizationStatus.COMPRESSED
    assert not budget._reservations


def test_cpu_integer_compression_admits_workspace_before_mutation():
    module = make_module(4, "channel", True)
    original = module.weight
    budget = HostMemoryBudget(
        safety_reserve_bytes=0,
        system_available=lambda: 1,
        cgroup_available=lambda: None,
    )

    with pytest.raises(HostMemoryError):
        _compress_integer_module_on_cpu(module, budget)

    assert module.weight is original
    assert module.weight.dtype == torch.float32
    assert module.quantization_status == QuantizationStatus.FROZEN
    assert not budget._reservations


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_device_integer_compression_bypasses_device_dtype_cast(monkeypatch):
    module = make_module(4, "channel", True, "cuda:0")
    reference = make_module(4, "channel", True)
    compress_module(reference)

    def reject_device_compressor(module):
        raise AssertionError("device-side integer compressor was called")

    monkeypatch.setattr(pipeline, "compress_module", reject_device_compressor)
    budget = HostMemoryBudget(
        safety_reserve_bytes=0,
        system_available=lambda: 2**20,
        cgroup_available=lambda: None,
    )

    pipeline._compress_modules((module,), host_budget=budget)

    assert module.weight.device == torch.device("cuda:0")
    assert module.weight.dtype == torch.int8
    torch.testing.assert_close(module.weight.cpu(), reference.weight, rtol=0, atol=0)
    assert module.weight_scale.device == torch.device("cuda:0")
    assert module.quantization_status == QuantizationStatus.COMPRESSED
    assert not hasattr(module, "weight_zero_point")
    assert not budget._reservations
