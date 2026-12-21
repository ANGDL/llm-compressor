import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from llmcompressor.modeling.qwen4 import adapter
from llmcompressor.modeling.qwen4.attention import (
    grouped_gated_delta_rule,
    install_grouped_gated_delta_rule,
)


@pytest.mark.parametrize("key_heads,value_heads", [(2, 2), (2, 4), (2, 6)])
@pytest.mark.parametrize("sequence_length", [1, 7])
def test_grouped_gated_delta_rule_matches_native_reference(
    key_heads, value_heads, sequence_length
):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        torch_recurrent_gated_delta_rule,
    )

    reference = inspect.unwrap(torch_recurrent_gated_delta_rule)
    generator = torch.Generator().manual_seed(42)
    query = torch.randn(1, sequence_length, key_heads, 4, generator=generator)
    key = torch.randn(1, sequence_length, key_heads, 4, generator=generator)
    value = torch.randn(1, sequence_length, value_heads, 3, generator=generator)
    decay = -torch.rand(1, sequence_length, value_heads, generator=generator)
    beta = torch.rand(1, sequence_length, value_heads, generator=generator)
    initial_state = torch.randn(1, value_heads, 4, 3, generator=generator)
    kwargs = {
        "g": decay,
        "beta": beta,
        "initial_state": initial_state,
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": True,
    }
    expected = reference(query, key, value, **kwargs)

    def equal_heads_kernel(query, key, value, **kwargs):
        assert query.shape[-2] == key.shape[-2] == value.shape[-2]
        return reference(query, key, value, **kwargs)

    actual = grouped_gated_delta_rule(equal_heads_kernel)(query, key, value, **kwargs)
    for tensor, expected_tensor in zip(actual, expected):
        torch.testing.assert_close(tensor, expected_tensor)


def test_grouped_gated_delta_rule_preserves_equal_head_tensor_identity():
    query, key, value = [torch.randn(1, 3, 2, 4) for _ in range(3)]
    kernel = Mock(return_value=(value, None))
    state = torch.randn(1, 2, 4, 4)
    assert grouped_gated_delta_rule(kernel)(query, key, value, initial_state=state) == (
        value,
        None,
    )
    args, kwargs = kernel.call_args
    assert all(
        actual is expected for actual, expected in zip(args, (query, key, value))
    )
    assert kwargs["initial_state"] is state


@pytest.mark.parametrize("query_heads,key_heads,value_heads", [(3, 2, 4), (2, 2, 3)])
def test_grouped_gated_delta_rule_rejects_invalid_head_groups(
    query_heads, key_heads, value_heads
):
    kernel = Mock()
    with pytest.raises(ValueError, match="head"):
        grouped_gated_delta_rule(kernel)(
            torch.empty(1, 3, query_heads, 4),
            torch.empty(1, 3, key_heads, 4),
            torch.empty(1, 3, value_heads, 4),
        )
    kernel.assert_not_called()


def test_install_grouped_attention_adapts_chunk_and_recurrent_once():
    namespace = {
        "torch_chunk_gated_delta_rule": lambda *args, **kwargs: args,
        "torch_recurrent_gated_delta_rule": lambda *args, **kwargs: args,
    }
    exec("def forward(self, value): return value", namespace)
    layer_type = type(
        "Qwen4MoeTextGatedDeltaNet", (nn.Module,), {"forward": namespace["forward"]}
    )
    model = nn.Sequential(layer_type(), layer_type())
    install_grouped_gated_delta_rule(model)
    installed = (
        namespace["torch_chunk_gated_delta_rule"],
        namespace["torch_recurrent_gated_delta_rule"],
    )
    install_grouped_gated_delta_rule(model)
    assert installed == (
        namespace["torch_chunk_gated_delta_rule"],
        namespace["torch_recurrent_gated_delta_rule"],
    )
    for kernel in installed:
        query = torch.randn(1, 3, 2, 4)
        key = torch.randn(1, 3, 2, 4)
        value = torch.randn(1, 3, 4, 4)
        actual_query, actual_key, actual_value = kernel(query, key, value)
        torch.testing.assert_close(actual_query, query.repeat_interleave(2, dim=-2))
        torch.testing.assert_close(actual_key, key.repeat_interleave(2, dim=-2))
        assert actual_value is value


def test_cpu_allocation_avoids_pinned_memory_without_cuda(monkeypatch):
    tensor = torch.empty(4, 3)
    empty = Mock(return_value=tensor)
    monkeypatch.setattr(
        adapter,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), empty=empty),
    )
    assert adapter._allocate_cpu_tensor((4, 3), torch.float32) is tensor
    empty.assert_called_once_with((4, 3), dtype=torch.float32, device="cpu")


def test_cpu_allocation_falls_back_when_pinning_fails(monkeypatch):
    tensor = torch.empty(4, 3)
    empty = Mock(side_effect=[RuntimeError("pinned memory unavailable"), tensor])
    monkeypatch.setattr(
        adapter,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True), empty=empty),
    )
    assert adapter._allocate_cpu_tensor((4, 3), torch.float32) is tensor
    assert empty.call_count == 2
    assert empty.call_args_list[0].kwargs["pin_memory"] is True
    assert "pin_memory" not in empty.call_args_list[1].kwargs
