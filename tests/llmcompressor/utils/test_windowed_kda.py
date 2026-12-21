import inspect

import torch

from llmcompressor.utils.fusion_backend import (
    KDA_WINDOW_TOKENS_ENV,
    available_attention_runtime_bytes,
    kda_workspace_limit,
    native_kda_workspace_bytes,
    runtime_workspace_limit,
    windowed_native_kda_adapter,
)


def test_native_kda_workspace_scales_with_model_shape():
    small = native_kda_workspace_bytes(1024, 8, 64, 64)
    long = native_kda_workspace_bytes(2048, 8, 64, 64)
    wide = native_kda_workspace_bytes(1024, 16, 128, 128)

    assert long == 2 * small
    assert wide > small


def test_windowed_native_kda_preserves_state_and_outputs(monkeypatch):
    calls = []

    def native(query, key, value, g, beta, initial_state, output_final_state, **_):
        del key, g, beta
        calls.append(query.shape[1])
        state = initial_state + query.float().sum(dim=1).unsqueeze(-1)
        output = value + state.transpose(-1, -2).mean(dim=-2).unsqueeze(1)
        return output, state if output_final_state else None

    monkeypatch.setenv(KDA_WINDOW_TOKENS_ENV, "64")
    adapted = windowed_native_kda_adapter(native)
    query = torch.arange(1 * 128 * 2 * 4, dtype=torch.float32).reshape(1, 128, 2, 4)
    value = torch.ones_like(query)
    beta = torch.ones(1, 128, 2)

    output, state = adapted(
        query,
        query,
        value,
        query,
        beta,
        output_final_state=True,
    )

    initial_state = torch.zeros(1, 2, 4, 4)
    first_state = initial_state + query[:, :64].sum(dim=1).unsqueeze(-1)
    second_state = first_state + query[:, 64:].sum(dim=1).unsqueeze(-1)
    expected = torch.cat(
        (
            value[:, :64] + first_state.transpose(-1, -2).mean(dim=-2).unsqueeze(1),
            value[:, 64:] + second_state.transpose(-1, -2).mean(dim=-2).unsqueeze(1),
        ),
        dim=1,
    )
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(state, second_state)
    assert calls == [64, 64]


def test_windowed_native_kda_honors_admission_workspace(monkeypatch):
    calls = []

    def native(query, key, value, g, beta, initial_state, output_final_state, **_):
        del key, g, beta
        calls.append(query.shape[1])
        return value, initial_state if output_final_state else None

    monkeypatch.delenv(KDA_WINDOW_TOKENS_ENV, raising=False)
    monkeypatch.setattr(
        "llmcompressor.utils.fusion_backend._allocatable_device_bytes",
        lambda _tensor: 2**60,
    )
    query = torch.ones(1, 128, 2, 4)
    beta = torch.ones(1, 128, 2)
    per_chunk = native_kda_workspace_bytes(64, 2, 4, 4)

    with kda_workspace_limit(2 * per_chunk - 1):
        windowed_native_kda_adapter(native)(
            query,
            query,
            query,
            query,
            beta,
            output_final_state=True,
        )

    assert calls == [64, 64]


def test_attention_workspace_bounds_live_runtime(monkeypatch):
    monkeypatch.setattr(
        "llmcompressor.utils.fusion_backend._allocatable_device_bytes",
        lambda _tensor: 4096,
    )

    with runtime_workspace_limit(1024):
        assert available_attention_runtime_bytes(torch.ones(1)) == 1024


def test_windowed_native_kda_matches_transformers_reference(monkeypatch):
    from transformers.models.glm5_next.modeling_glm5_next import (
        chunk_kimi_delta_attention,
    )

    torch.manual_seed(7)
    native = inspect.unwrap(chunk_kimi_delta_attention)
    query = torch.randn(1, 128, 2, 4)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    gate = -torch.rand_like(query)
    beta = torch.rand(1, 128, 2)

    expected, expected_state = native(
        query,
        key,
        value,
        gate,
        beta,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    monkeypatch.setenv(KDA_WINDOW_TOKENS_ENV, "64")
    actual, actual_state = windowed_native_kda_adapter(native)(
        query,
        key,
        value,
        gate,
        beta,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual_state, expected_state, atol=1e-5, rtol=1e-5)
