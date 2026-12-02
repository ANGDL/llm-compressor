import torch

from llmcompressor.utils.fusion_backend import (
    KDA_WINDOW_TOKENS_ENV,
    native_kda_workspace_bytes,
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
