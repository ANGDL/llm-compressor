import copy
import inspect
import types
from functools import wraps
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers.models.glm5_next import modeling_glm5_next
from transformers.models.glm5_next.configuration_glm5_next import (
    Glm5NextConfig,
    Glm5NextTextConfig,
)
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextForConditionalGeneration,
    Glm5NextTextAttention,
    Glm5NextTextExperts,
    Glm5NextTextHyperConnection,
)

import llmcompressor.modeling.glm5_next as glm5_next
from llmcompressor.modeling.moe.context import moe_calibration_context
from llmcompressor.modeling.moe.linear_experts import LinearExperts2D
from llmcompressor.modeling.moe.linearize import linearize_moe
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.pipelines.sequential.helpers import trace_graph
from llmcompressor.streaming import WeightMap, streaming_oneshot
from llmcompressor.streaming.loading.target import build_meta_model
from llmcompressor.utils.fusion_backend import native_kda_workspace_bytes


class _Model(torch.nn.Module):
    def __init__(self, config, experts):
        super().__init__()
        self.config = config
        self.experts = experts


def test_native_kda_reference_unwraps_plain_decorators():
    def reference(value):
        return value + 1

    @wraps(reference)
    def external(value):
        raise AssertionError("External backend must not execute")

    assert glm5_next._native_kda_reference(external) is reference


def test_native_kda_reference_bypasses_hub_module_dispatch():
    def reference(value):
        return value + 1

    @wraps(reference)
    def external(value):
        raise AssertionError("External backend must not execute")

    def create_module(func):
        class Kernel(torch.nn.Module):
            def forward(self, value):
                return func(value)

        return Kernel()

    kernel = create_module(external)
    kernel.forward = Mock(side_effect=AssertionError("Hub override must not execute"))
    resolved = glm5_next._native_kda_reference(kernel)
    assert resolved is reference
    assert resolved(3) == 4
    kernel.forward.assert_not_called()


def test_native_kda_reference_rejects_unknown_modules():
    with pytest.raises(RuntimeError, match="Cannot resolve the native GLM KDA"):
        glm5_next._native_kda_reference(torch.nn.Linear(2, 2))


def test_glm_torch_kda_binding_does_not_retain_hub_dispatch():
    if glm5_next._BOUND_KDA_BACKEND != "torch":
        pytest.skip("Requires the explicit native Torch backend")
    for name in ("chunk_kimi_delta_attention", "recurrent_kimi_delta_attention"):
        reference = inspect.unwrap(getattr(modeling_glm5_next, name))
        assert inspect.isfunction(reference)
        assert not isinstance(reference, torch.nn.Module)


def test_linearize_glm5_meta_experts():
    config = Glm5NextTextConfig(
        hidden_size=16,
        moe_intermediate_size=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        linear_num_heads=2,
        linear_head_dim=4,
    )
    with torch.device("meta"):
        model = _Model(config, Glm5NextTextExperts(config))

    linearize_moe(model)

    assert isinstance(model.experts, LinearExperts2D)
    assert model.experts.num_experts == config.n_routed_experts
    assert all(parameter.is_meta for parameter in model.experts.parameters())


def test_linearize_glm5_preserves_expert_outputs():
    config = Glm5NextTextConfig(
        hidden_size=16,
        moe_intermediate_size=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        linear_num_heads=2,
        linear_head_dim=4,
    )
    experts = Glm5NextTextExperts(config)
    model = _Model(config, experts)
    torch.nn.init.normal_(experts.gate_up_proj)
    torch.nn.init.normal_(experts.down_proj)
    hidden_states = torch.randn(6, config.hidden_size)
    top_k_index = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3]])
    top_k_weights = torch.rand(6, config.num_experts_per_tok)
    expected = experts(hidden_states, top_k_index, top_k_weights)

    linearize_moe(model)
    actual = model.experts(hidden_states, top_k_index, top_k_weights)
    with moe_calibration_context():
        calibrated = model.experts(hidden_states, top_k_index, top_k_weights)

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(calibrated, expected)


def test_kda_backend_choice_honors_env(monkeypatch):
    monkeypatch.setenv("LLMCOMPRESSOR_DISABLE_TRITON", "0")
    monkeypatch.setenv("LLMCOMPRESSOR_KDA_BACKEND", "torch")
    assert glm5_next._kda_backend_choice() == "torch"
    monkeypatch.setenv("LLMCOMPRESSOR_KDA_BACKEND", "triton")
    assert glm5_next._kda_backend_choice() == "fla"


def test_global_triton_switch_forces_fla_reference_kda(monkeypatch):
    monkeypatch.setenv("LLMCOMPRESSOR_DISABLE_TRITON", "1")
    monkeypatch.setenv("LLMCOMPRESSOR_KDA_BACKEND", "triton")
    import pytest

    with pytest.raises(RuntimeError, match="backend 'fla'.*Triton is disabled"):
        glm5_next._kda_backend_choice()


def test_kda_backend_choice_auto_follows_xpu(monkeypatch):
    import importlib.util

    monkeypatch.setenv("LLMCOMPRESSOR_DISABLE_TRITON", "0")
    monkeypatch.delenv("LLMCOMPRESSOR_KDA_BACKEND", raising=False)
    importlib.util.find_spec("torch_xmlir")
    assert glm5_next._kda_backend_choice() == "default"


def test_kda_backend_choice_auto_falls_back_to_torch_when_triton_disabled(monkeypatch):
    monkeypatch.setenv("LLMCOMPRESSOR_DISABLE_TRITON", "1")
    monkeypatch.delenv("LLMCOMPRESSOR_KDA_BACKEND", raising=False)
    assert glm5_next._kda_backend_choice() == "torch"


def test_force_fla_reference_kda_backend_replaces_fla_entrypoints(monkeypatch):
    import sys
    from types import ModuleType

    kda = ModuleType("fla.ops.kda")
    kda.chunk_kda = lambda *a, **k: None
    kda.fused_recurrent_kda = lambda *a, **k: None
    fla = ModuleType("fla")
    ops = ModuleType("fla.ops")
    monkeypatch.setitem(sys.modules, "fla", fla)
    monkeypatch.setitem(sys.modules, "fla.ops", ops)
    monkeypatch.setitem(sys.modules, "fla.ops.kda", kda)

    glm5_next._force_fla_reference_kda_backend()

    assert callable(kda.chunk_kda)
    assert callable(kda.fused_recurrent_kda)


@pytest.mark.parametrize("linear_config_as_dict", [False, True])
def test_prepare_streaming_moe_marks_bounded_kda_runtime(
    monkeypatch, linear_config_as_dict
):
    class Config:
        linear_attn_config = (
            {"kda_layers": [0]}
            if linear_config_as_dict
            else type("LinearConfig", (), {"kda_layers": [0]})()
        )

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type(
                "RootConfig",
                (),
                {"get_text_config": lambda self: Config()},
            )()
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            layer = torch.nn.Module()
            layer.self_attn = torch.nn.Sequential(
                torch.nn.Linear(4, 8, bias=False),
                torch.nn.Linear(8, 4, bias=False),
            )
            layer.self_attn.num_heads = 2
            layer.self_attn.head_dim = 4
            layer.mlp = torch.nn.Identity()
            self.model.language_model.layers = torch.nn.ModuleList([layer])

    monkeypatch.setattr(glm5_next, "_BOUND_KDA_BACKEND", "torch")
    model = Model()
    glm5_next.prepare_streaming_moe(model)
    attention = model.model.language_model.layers[0].self_attn

    assert attention._streaming_runtime_policy == "glm5-kda-windowed-native-v1"
    assert attention.estimate_streaming_runtime_bytes_per_token(
        tuple(
            module
            for module in attention.modules()
            if isinstance(module, torch.nn.Linear)
        )
    ) == 8 * (4 + 8)
    assert attention.estimate_streaming_runtime_fixed_bytes(()) == (
        2 * 4 * 4 * torch.float32.itemsize + native_kda_workspace_bytes(64, 2, 4, 4)
    )
    assert model.config._streaming_kda_backend == "torch"


def _tiny_dsa_config():
    return Glm5NextTextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=0,
        v_head_dim=8,
        index_head_dim=8,
        index_n_heads=2,
        index_topk=4,
        index_kpool=2,
        layer_types=["deepseek_sparse_attention"] * 2,
        mlp_layer_types=["sparse"] * 2,
        indexer_types=["full", "shared"],
    )


def _native_dsa_mask(attention, hidden_states, padding_mask):
    factory = getattr(modeling_glm5_next, "create_compression_mask", None)
    if factory is None:
        return (
            torch.ones(
                hidden_states.shape[:2],
                dtype=torch.bool,
                device=hidden_states.device,
            )
            if padding_mask is None
            else padding_mask.bool()
        )
    return factory(
        config=attention.config,
        inputs_embeds=hidden_states,
        attention_mask=padding_mask,
        cache=None,
        layer_idx=attention.layer_idx,
    )


@torch.no_grad()
def test_windowed_dsa_matches_full_attention(monkeypatch):
    torch.manual_seed(11)
    config = _tiny_dsa_config()
    config._attn_implementation = "sdpa"
    expected_attention = Glm5NextTextAttention(config, layer_idx=0).eval()
    actual_attention = copy.deepcopy(expected_attention)
    calls = []
    original_forward = actual_attention.forward

    def recording_forward(**kwargs):
        calls.append(kwargs["hidden_states"].shape[1])
        return original_forward(**kwargs)

    actual_attention._streaming_dsa_forward = recording_forward
    actual_attention.forward = types.MethodType(
        glm5_next._windowed_dsa_forward, actual_attention
    )
    monkeypatch.setenv(glm5_next.DSA_WINDOW_TOKENS_ENV, "4")
    hidden_states = torch.randn(1, 12, config.hidden_size)
    attention_mask = _native_dsa_mask(
        expected_attention, hidden_states, torch.ones(1, 12, dtype=torch.bool)
    )

    expected, _, expected_topk = expected_attention(hidden_states, attention_mask)
    actual, actual_weights, actual_topk = actual_attention(
        hidden_states, attention_mask
    )

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual_topk, expected_topk)
    assert actual_weights is None
    assert calls == [4, 4, 4]


@torch.no_grad()
def test_windowed_dsa_preserves_shared_topk(monkeypatch):
    torch.manual_seed(13)
    config = _tiny_dsa_config()
    config._attn_implementation = "sdpa"
    full_attention = Glm5NextTextAttention(config, layer_idx=0).eval()
    expected_attention = Glm5NextTextAttention(config, layer_idx=1).eval()
    actual_attention = copy.deepcopy(expected_attention)
    original_forward = actual_attention.forward
    calls = []

    def recording_forward(**kwargs):
        calls.append(kwargs["hidden_states"].shape[1])
        return original_forward(**kwargs)

    actual_attention._streaming_dsa_forward = recording_forward
    actual_attention.forward = types.MethodType(
        glm5_next._windowed_dsa_forward, actual_attention
    )
    monkeypatch.setenv(glm5_next.DSA_WINDOW_TOKENS_ENV, "4")
    hidden_states = torch.randn(1, 12, config.hidden_size)
    attention_mask = _native_dsa_mask(
        full_attention, hidden_states, torch.ones(1, 12, dtype=torch.bool)
    )
    _, _, topk_indices = full_attention(hidden_states, attention_mask)

    expected, _, _ = expected_attention(
        hidden_states,
        attention_mask,
        prev_topk_indices=topk_indices,
    )
    actual, actual_weights, actual_topk = actual_attention(
        hidden_states,
        attention_mask,
        prev_topk_indices=topk_indices,
    )

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert actual_weights is None
    assert actual_topk is None
    assert calls == [4, 4, 4]


@pytest.mark.skipif(
    glm5_next._COMPRESSION_MASK_FACTORY is None,
    reason="Requires native cumulative compression-mask support",
)
@pytest.mark.parametrize("window_tokens", [3, 5])
@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_modern_dsa_windows_preserve_compression_boundaries(
    monkeypatch, window_tokens, padded
):
    torch.manual_seed(17)
    config = _tiny_dsa_config()
    config._attn_implementation = "sdpa"
    expected_attention = Glm5NextTextAttention(config, layer_idx=0).eval()
    actual_attention = copy.deepcopy(expected_attention)
    actual_attention._streaming_dsa_forward = actual_attention.forward
    actual_attention.forward = types.MethodType(
        glm5_next._windowed_dsa_forward, actual_attention
    )
    hidden_states = torch.randn(1, 12, config.hidden_size)
    padding_mask = torch.ones(1, 12, dtype=torch.bool)
    if padded:
        padding_mask[:, :2] = False
    attention_mask = _native_dsa_mask(expected_attention, hidden_states, padding_mask)
    monkeypatch.setenv(glm5_next.DSA_WINDOW_TOKENS_ENV, str(window_tokens))
    expected, _, expected_topk = expected_attention(
        hidden_states, attention_mask, cache=None
    )
    actual, _, actual_topk = actual_attention(hidden_states, attention_mask, cache=None)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual_topk, expected_topk)


def test_prepare_streaming_moe_marks_bounded_dsa_runtime(monkeypatch):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            text_config = _tiny_dsa_config()
            self.config = type(
                "RootConfig",
                (),
                {"get_text_config": lambda self: text_config},
            )()
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            layer = torch.nn.Module()
            layer.attn_hc = Glm5NextTextHyperConnection(text_config)
            layer.ffn_hc = Glm5NextTextHyperConnection(text_config)
            layer.self_attn = Glm5NextTextAttention(text_config, layer_idx=0)
            layer.mlp = torch.nn.Identity()
            self.model.language_model.layers = torch.nn.ModuleList([layer])

    monkeypatch.setattr(glm5_next, "_BOUND_KDA_BACKEND", "torch")
    model = Model()
    glm5_next.prepare_streaming_moe(model)
    attention = model.model.language_model.layers[0].self_attn

    assert attention._streaming_runtime_policy == "glm5-dsa-windowed-static-v1"
    assert attention.estimate_streaming_runtime_bytes_per_token(()) > 0
    assert attention.estimate_streaming_runtime_fixed_bytes(()) >= 1 << 20
    assert attention.forward.__func__ is glm5_next._windowed_dsa_forward
    hyper_connection = model.model.language_model.layers[0].attn_hc
    assert hyper_connection._streaming_runtime_policy == "glm5-hc-windowed-v1"
    assert hyper_connection.estimate_streaming_runtime_bytes_per_token(()) > 0
    assert hyper_connection.forward.__func__ is glm5_next._windowed_hc_forward


def test_dsa_runtime_estimate_scales_with_query_window():
    attention = Glm5NextTextAttention(_tiny_dsa_config(), layer_idx=0)
    assert glm5_next._dsa_cross_bytes_per_query_key(attention) >= (
        3
        * attention.indexer.n_heads
        * torch.float32.itemsize
        // attention.indexer.index_kpool
    )
    short = glm5_next._dsa_runtime_bytes(
        attention,
        total_tokens=128,
        sequence_length=128,
        window_tokens=4,
        batch_size=1,
    )
    long = glm5_next._dsa_runtime_bytes(
        attention,
        total_tokens=128,
        sequence_length=128,
        window_tokens=64,
        batch_size=1,
    )

    assert long > short
    assert (
        glm5_next._dsa_window_tokens(
            attention,
            total_tokens=128,
            sequence_length=128,
            batch_size=1,
            available_bytes=short,
        )
        <= 4
    )


@torch.no_grad()
def test_windowed_hyper_connection_matches_full(monkeypatch):
    torch.manual_seed(17)
    config = _tiny_dsa_config()
    config.hc_mult = 2
    config.hc_sinkhorn_iters = 2
    config.hc_eps = 1.0e-6
    expected_hc = Glm5NextTextHyperConnection(config).eval()
    torch.nn.init.normal_(expected_hc.fn, std=0.02)
    torch.nn.init.zeros_(expected_hc.base)
    torch.nn.init.ones_(expected_hc.scale)
    actual_hc = copy.deepcopy(expected_hc)
    calls = []
    original_forward = actual_hc.forward

    def recording_forward(hidden_streams):
        calls.append(hidden_streams.shape[1])
        return original_forward(hidden_streams)

    actual_hc._streaming_hc_forward = recording_forward
    actual_hc.forward = types.MethodType(glm5_next._windowed_hc_forward, actual_hc)
    monkeypatch.setenv(glm5_next.HC_WINDOW_TOKENS_ENV, "4")
    hidden_streams = torch.randn(1, 12, config.hc_mult, config.hidden_size)

    expected = expected_hc(hidden_streams)
    actual = actual_hc(hidden_streams)

    for actual_value, expected_value in zip(actual, expected):
        torch.testing.assert_close(actual_value, expected_value)
    assert calls == [4, 4, 4]


def test_hyper_connection_window_scales_with_model_shape():
    config = _tiny_dsa_config()
    config.hc_mult = 2
    config.hc_sinkhorn_iters = 2
    config.hc_eps = 1.0e-6
    hyper_connection = Glm5NextTextHyperConnection(config)
    small = glm5_next._hc_window_workspace_bytes(
        hyper_connection,
        64,
        batch_size=1,
    )
    long = glm5_next._hc_window_workspace_bytes(
        hyper_connection,
        128,
        batch_size=1,
    )

    assert long == 2 * small
    assert (
        glm5_next._hc_window_tokens(
            hyper_connection,
            total_tokens=128,
            sequence_length=128,
            batch_size=1,
            available_bytes=(
                128 * glm5_next._hc_runtime_bytes_per_token(hyper_connection) + small
            ),
        )
        <= 64
    )


@pytest.fixture
def glm5_mtp_config():
    return Glm5NextConfig(
        image_token_id=3,
        video_start_token_id=4,
        video_end_token_id=5,
        text_config=dict(
            vocab_size=32,
            pad_token_id=0,
            hidden_size=16,
            intermediate_size=32,
            moe_intermediate_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_nextn_predict_layers=1,
            n_routed_experts=4,
            num_experts_per_tok=2,
            q_lora_rank=8,
            kv_lora_rank=8,
            qk_nope_head_dim=8,
            v_head_dim=8,
            index_head_dim=8,
            index_n_heads=2,
            index_topk=4,
            index_kpool=2,
            layer_types=["deepseek_sparse_attention"],
        ),
        vision_config=dict(
            depth=1,
            hidden_size=16,
            num_heads=2,
            intermediate_size=32,
            projection_intermediate_size=32,
            out_hidden_size=16,
            patch_size=2,
            spatial_merge_size=2,
            temporal_patch_size=1,
        ),
    )


@pytest.fixture
def glm5_image_batch():
    return {
        "input_ids": torch.tensor([[1, 3, 2, 6]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "pixel_values": torch.randn(4, 12),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
    }


def _create_glm5_with_mtp(config):
    model = Glm5NextForConditionalGeneration(config)
    glm5_next.attach_mtp_layer(model)
    glm5_next.prepare_streaming_moe(model)
    return model


@torch.no_grad()
def test_glm5_mtp_uses_shifted_fused_embeddings(glm5_mtp_config, glm5_image_batch):
    model = _create_glm5_with_mtp(glm5_mtp_config).eval()
    layer = model.model.language_model.layers[1]
    record = Mock(return_value=None)
    target = Mock(return_value=None)
    base = Mock(return_value=None)
    with (
        model.model.language_model.register_forward_hook(target, with_kwargs=True),
        model.model.register_forward_hook(base, with_kwargs=True),
        layer.register_forward_pre_hook(record, with_kwargs=True),
    ):
        target_output = model(**glm5_image_batch, use_cache=False)

    target_kwargs = target.call_args.args[2]
    target_hidden = target.call_args.args[3].last_hidden_state
    mtp_kwargs = record.call_args.args[2]
    torch.testing.assert_close(
        mtp_kwargs["input_embeds"], target_kwargs["inputs_embeds"][:, 1:]
    )
    placeholder_embeds = model.get_input_embeddings()(glm5_image_batch["input_ids"])
    assert not torch.equal(mtp_kwargs["input_embeds"][:, 0], placeholder_embeds[:, 1])
    torch.testing.assert_close(
        mtp_kwargs["previous_hidden_states"], target_hidden[:, :-1]
    )
    torch.testing.assert_close(mtp_kwargs["position_ids"], torch.tensor([[0, 1, 2]]))
    torch.testing.assert_close(target_output.logits, model.lm_head(target_hidden))
    assert type(target_output) is glm5_next._GLM5_OUTPUT_TYPE
    for name in glm5_next._GLM5_OUTPUT_FIELDS:
        expected = getattr(base.call_args.args[3], name, None)
        actual = getattr(target_output, name)
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected)
        else:
            assert actual is expected


@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.long, None])
@torch.no_grad()
def test_glm5_mtp_builds_native_padding_mask(glm5_mtp_config, mask_dtype):
    model = _create_glm5_with_mtp(glm5_mtp_config).eval()
    mtp = model.model.language_model.layers[1]
    record = Mock(return_value=None)
    padding_mask = (
        None if mask_dtype is None else torch.tensor([[0, 1, 1, 1]], dtype=mask_dtype)
    )
    with mtp.self_attn.register_forward_pre_hook(record, with_kwargs=True):
        mtp(
            previous_hidden_states=torch.randn(1, 4, 16),
            input_embeds=torch.randn(1, 4, 16),
            attention_mask=padding_mask,
        )
    kwargs = record.call_args.args[2]
    expected = _native_dsa_mask(mtp.self_attn, kwargs["hidden_states"], padding_mask)
    torch.testing.assert_close(kwargs["attention_mask"], expected)
    assert mtp.self_attn.config.layer_types[1] == "indexed_attention"


def test_streaming_glm5_traces_multimodal_mtp_from_meta(
    glm5_mtp_config, glm5_image_batch, monkeypatch
):
    read_weights = Mock(side_effect=AssertionError("unexpected eager weight read"))
    monkeypatch.setattr(glm5_next, "_load_mtp_tensors", read_weights)
    model = build_meta_model(
        _create_glm5_with_mtp, glm5_mtp_config, keep_nonpersistent_buffers=True
    ).eval()
    mtp_path = "model.language_model.layers.1"
    mtp = model.get_submodule(mtp_path)
    assert all(parameter.is_meta for parameter in mtp.parameters())
    graph, _ = trace_graph(
        model,
        glm5_image_batch,
        ["model.language_model.layers.0", mtp_path],
        [],
    )
    mtp_calls = [
        node
        for node in graph.graph.nodes
        if node.op == "call_module" and node.target == mtp_path
    ]
    assert len(mtp_calls) == 1
    read_weights.assert_not_called()


@pytest.mark.parametrize("modifier", [QuantizationModifier, GPTQModifier])
def test_streaming_glm5_exports_quantized_mtp(
    glm5_mtp_config, glm5_image_batch, tmp_path, modifier
):
    model = _create_glm5_with_mtp(glm5_mtp_config).eval()
    mtp_path = "model.language_model.layers.1"
    mtp = model.get_submodule(mtp_path)
    mtp.apply(model.model.language_model._init_weights)
    linearize_moe(model)
    checkpoint = tmp_path / "source"
    checkpoint.mkdir()
    glm5_mtp_config.save_pretrained(checkpoint)
    save_file(model.state_dict(), checkpoint / "model.safetensors")
    recipe = modifier(
        targets=[
            "model.language_model.layers.0.mlp.up_proj",
            f"{mtp_path}.self_attn.o_proj",
            *(
                f"{mtp_path}.mlp.experts.0.{projection}_proj"
                for projection in ("gate", "up", "down")
            ),
        ],
        scheme="W8A8",
        weight_observer="imatrix_mse",
    )
    output = streaming_oneshot(
        model=checkpoint,
        model_factory=_create_glm5_with_mtp,
        model_config=glm5_mtp_config,
        dataset=DataLoader([glm5_image_batch], batch_size=None),
        dataset_fingerprint="a" * 64,
        recipe=[recipe],
        output_dir=tmp_path / "output",
        device="cpu",
        target_dtype=torch.float32,
        num_calibration_samples=1,
        moe_calibrate_all_experts=True,
    )
    weights = set(WeightMap.from_checkpoint(output))
    assert f"{mtp_path}.self_attn.o_proj.weight_scale" in weights
    assert f"{mtp_path}.mlp.experts.0.up_proj.weight_scale" in weights
    assert f"{mtp_path}.eh_proj.weight" in weights
