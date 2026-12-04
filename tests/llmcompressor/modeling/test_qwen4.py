import json
import re
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from llmcompressor.modeling.qwen4 import (
    Qwen4FusedExpertMaterializer,
    Qwen4FusedExpertSource,
    Qwen4HostOffloadEmbedding,
    adapter,
    create_qwen4_model,
    quantize_ple_embeddings,
    qwen4_mixed_w4a8_schemes,
    qwen4_quantization_ignores,
    restore_tokenizer_files,
    update_ple_embedding_dtype,
    update_w4a8_runtime_config,
    validate_qwen4_config,
    verify_mtp_preserved,
    verify_ple_quantized,
)
from llmcompressor.streaming.loading import build_meta_model

LAYER = "model.language_model.layers.0"
EXPERTS = f"{LAYER}.mlp.experts"
PLE = f"{LAYER}.ple.ple_embedding"
EMBEDDING = f"{PLE}.ngram_embedding.shard_0.weight"
LINEAR = f"{LAYER}.ple.key_proj.weight"
MTP = "mtp.layers.0.mlp.experts.gate_up_proj"


def write_checkpoint(path, shards):
    path.mkdir(exist_ok=True)
    weight_map = {}
    total_size = 0
    for shard, tensors in shards.items():
        save_file(tensors, path / shard)
        weight_map.update(dict.fromkeys(tensors, shard))
        total_size += sum(
            tensor.numel() * tensor.element_size() for tensor in tensors.values()
        )
    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return index


@pytest.mark.parametrize("skip_ple", [False, True])
def test_fused_source_exposes_expert_slices_and_preserves_mtp(tmp_path, skip_ple):
    gate_up = torch.arange(48, dtype=torch.float32).reshape(2, 6, 4)
    down = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    tensors = {
        f"{EXPERTS}.gate_up_proj": gate_up,
        f"{EXPERTS}.down_proj": down,
        EMBEDDING: torch.ones(4, 3),
        MTP: gate_up.clone(),
        f"{LAYER}.self_attn.q_proj.weight": torch.eye(4),
    }
    write_checkpoint(tmp_path, {"model.safetensors": tensors})
    materializer = Qwen4FusedExpertMaterializer(skip_ple_embeddings=skip_ple)
    source = materializer.create_source(str(tmp_path))
    assert isinstance(source, Qwen4FusedExpertSource)
    expected = {
        f"{EXPERTS}.{expert}.{projection}.weight": weight
        for expert in range(2)
        for projection, weight in (
            ("gate_proj", gate_up[expert, :3]),
            ("up_proj", gate_up[expert, 3:]),
            ("down_proj", down[expert]),
        )
    }
    expected[MTP] = tensors[MTP]
    expected[f"{LAYER}.self_attn.q_proj.weight"] = torch.eye(4)
    if not skip_ple:
        expected[EMBEDDING] = tensors[EMBEDDING]
    assert set(source.tensor_names()) == set(expected)

    actual = source.load_tensors_cpu([*expected, *expected])
    assert set(actual) == set(expected)
    groups = list(source.iter_tensor_groups_cpu([[name] for name in expected]))
    for (name, weight), group in zip(expected.items(), groups):
        torch.testing.assert_close(actual[name], weight)
        torch.testing.assert_close(group[name], weight)
        metadata = source.metadata(name)
        assert metadata.name == name
        assert metadata.shape == tuple(weight.shape)
        assert metadata.dtype == weight.dtype
        assert metadata.shard == tmp_path / "model.safetensors"
    name = f"{EXPERTS}.1.up_proj.weight"
    cast = materializer.materialize_cpu(name, actual, target_dtype=torch.bfloat16)
    torch.testing.assert_close(cast, expected[name].bfloat16())
    assert cast.device.type == "cpu"


def test_fused_source_rejects_odd_gate_up_rows(tmp_path):
    write_checkpoint(
        tmp_path,
        {"model.safetensors": {f"{EXPERTS}.gate_up_proj": torch.ones(2, 5, 4)}},
    )
    with pytest.raises(ValueError, match="odd row count"):
        Qwen4FusedExpertSource(tmp_path)


def model_with_ple(type_name):
    model = nn.Module()
    model.projection = nn.Linear(3, 3)
    model.model = nn.Module()
    model.model.language_model = nn.Module()
    layer = nn.Module()
    layer.ple = nn.Module()
    layer.ple.ple_embedding = type(type_name, (nn.Module,), {})()
    layer.ple.ple_embedding.ngram_embedding = nn.Embedding(4, 3)
    model.model.language_model.layers = nn.ModuleList([layer])
    return model


@pytest.fixture
def unpinned_allocator(monkeypatch):
    monkeypatch.setattr(
        adapter,
        "_allocate_cpu_tensor",
        lambda shape, dtype: torch.empty(shape, dtype=dtype, device="cpu"),
    )


@pytest.mark.parametrize(
    "model_type,embedding_type",
    [
        ("qwen4_exp", "Qwen4ExpTextNGramEmbedding"),
        ("qwen4_moe", "Qwen4MoeTextNGramEmbedding"),
    ],
)
@pytest.mark.parametrize("cpu_ple", [False, True])
def test_model_factory_preserves_meta_init_and_cpu_ple(
    tmp_path, monkeypatch, unpinned_allocator, model_type, embedding_type, cpu_ple
):
    first = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    last = first + 6
    write_checkpoint(
        tmp_path,
        {
            "model.safetensors": {
                f"{PLE}.ngram_embedding.shard_10.weight": last,
                f"{PLE}.ngram_embedding.shard_2.weight": first,
            }
        },
    )
    config = SimpleNamespace(model_type=model_type)
    from_config = Mock(side_effect=lambda config: model_with_ple(embedding_type))
    monkeypatch.setattr(adapter.AutoModelForImageTextToText, "from_config", from_config)
    model = build_meta_model(
        partial(
            create_qwen4_model,
            checkpoint=tmp_path,
            cpu_ple_embeddings=cpu_ple,
        ),
        config,
    )
    from_config.assert_called_once_with(config)
    assert all(parameter.is_meta for parameter in model.parameters())
    embedding = model.get_submodule(f"{PLE}.ngram_embedding")
    if cpu_ple:
        assert isinstance(embedding, Qwen4HostOffloadEmbedding)
        assert embedding.state_dict() == {}
        embedding.to(dtype=torch.float32)
        input_ids = torch.tensor([[3, 0], [2, 3]])
        expected = torch.cat([first, last])[input_ids]
        torch.testing.assert_close(embedding(input_ids), expected)
        assert embedding._host_weight.device.type == "cpu"
    else:
        assert isinstance(embedding, nn.Embedding)


def test_model_factory_rejects_unsupported_config_before_allocation(monkeypatch):
    from_config = Mock()
    monkeypatch.setattr(adapter.AutoModelForImageTextToText, "from_config", from_config)
    with pytest.raises(ValueError, match="expected.*qwen4_exp.*qwen4_moe.*llama"):
        create_qwen4_model(SimpleNamespace(model_type="llama"))
    with pytest.raises(ValueError, match="source checkpoint"):
        create_qwen4_model(
            SimpleNamespace(model_type="qwen4_exp"), cpu_ple_embeddings=True
        )
    from_config.assert_not_called()
    validate_qwen4_config(SimpleNamespace(model_type="qwen4_moe"))


def matches(patterns, name):
    return any(
        re.fullmatch(pattern.removeprefix("re:"), name) is not None
        for pattern in patterns
    )


@pytest.mark.parametrize("same_as_klx", [False, True])
@pytest.mark.parametrize("quantize_ple", [False, True])
def test_quantization_rules_keep_routed_experts_at_w4a8(same_as_klx, quantize_ple):
    ignores = qwen4_quantization_ignores(same_as_klx, quantize_ple)
    assert matches(ignores, "lm_head")
    assert matches(ignores, f"{LAYER}.mlp.gate")
    assert matches(ignores, f"{LAYER}.ple.conv1d")
    assert matches(ignores, "mtp.layers.0.self_attn.q_proj")
    assert matches(ignores, f"{LAYER}.ple.key_proj") == (not quantize_ple)
    assert matches(ignores, f"{LAYER}.linear_attn.in_proj_qkvzba") == (not same_as_klx)
    assert not matches(ignores, f"{EXPERTS}.1.gate_proj")

    schemes = qwen4_mixed_w4a8_schemes(same_as_klx, quantize_ple)
    routed = schemes["experts_w4a8"]
    assert matches(routed.targets, f"{EXPERTS}.1.gate_proj")
    assert not matches(routed.targets, f"{LAYER}.mlp.shared_expert.gate_proj")
    assert routed.weights.num_bits == 4
    assert routed.weights.strategy == "channel"
    assert routed.weights.observer == "imatrix_mse"
    assert routed.weights.scale_dtype == torch.float32
    assert routed.input_activations.num_bits == 8
    assert routed.input_activations.dynamic is True
    assert ("other_w8a8" in schemes) == (same_as_klx or quantize_ple)
    if same_as_klx or quantize_ple:
        other = schemes["other_w8a8"]
        assert other.weights.num_bits == 8
        assert matches(other.targets, f"{LAYER}.ple.value_proj") == quantize_ple
        assert matches(other.targets, f"{LAYER}.self_attn.qkv_proj") == same_as_klx
        assert (
            matches(other.targets, f"{LAYER}.mlp.shared_expert.gate_up_proj")
            == same_as_klx
        )
        assert not matches(other.targets, f"{EXPERTS}.1.up_proj")


@pytest.mark.parametrize("existing_embedding", ["absent", "exclusive", "shared"])
def test_ple_quantization_updates_index_and_preserves_other_tensors(
    tmp_path, existing_embedding
):
    source = tmp_path / "source"
    output = tmp_path / "output"
    weight = torch.tensor([[0.0, 0.0, 0.0], [-1.0, 0.0, 2.0]])
    write_checkpoint(source, {"original.safetensors": {EMBEDDING: weight}})
    linear_scale = LINEAR.removesuffix(".weight") + ".weight_scale"
    shards = {
        "linear.safetensors": {
            LINEAR: torch.ones(3, 3, dtype=torch.int8),
            linear_scale: torch.ones(3, 1, dtype=torch.float32),
            MTP: torch.arange(6, dtype=torch.float32),
        }
    }
    if existing_embedding != "absent":
        shards["embedding.safetensors"] = {EMBEDDING: weight}
        if existing_embedding == "shared":
            shards["embedding.safetensors"]["model.norm.weight"] = torch.ones(3)
    write_checkpoint(output, shards)

    assert quantize_ple_embeddings(source, output) == 1
    verify_ple_quantized(output)
    index = json.loads((output / "model.safetensors.index.json").read_text())
    output_source = Qwen4FusedExpertSource(output)
    tensors = output_source.load_tensors_cpu(index["weight_map"])
    scale_name = EMBEDDING.removesuffix(".weight") + ".weight_scale"
    assert tensors[EMBEDDING].dtype == torch.int8
    assert tensors[scale_name].dtype == torch.float32
    assert tensors[scale_name].shape == (2, 1)
    assert torch.all(tensors[scale_name] > 0)
    reconstructed = tensors[EMBEDDING].float() * tensors[scale_name]
    assert torch.all((reconstructed - weight).abs() <= tensors[scale_name] / 2)
    torch.testing.assert_close(tensors[MTP], shards["linear.safetensors"][MTP])
    assert index["metadata"]["total_size"] == sum(
        tensor.numel() * tensor.element_size() for tensor in tensors.values()
    )
    assert (output / "embedding.safetensors").exists() == (
        existing_embedding == "shared"
    )
    with pytest.raises(RuntimeError, match="already quantized"):
        quantize_ple_embeddings(source, output)


def test_ple_verifier_rejects_missing_linear_scale(tmp_path):
    write_checkpoint(
        tmp_path, {"model.safetensors": {LINEAR: torch.ones(3, 3, dtype=torch.int8)}}
    )
    with pytest.raises(RuntimeError, match="missing PLE linear scale"):
        verify_ple_quantized(tmp_path)


def test_checkpoint_config_flags_can_be_enabled_and_removed(tmp_path):
    config_path = tmp_path / "config.json"
    original = {
        "model_type": "qwen4_moe",
        "text_config": {"hidden_size": 3},
        "quantization_config": {"format": "int-quantized"},
    }
    config_path.write_text(json.dumps(original))
    update_ple_embedding_dtype(tmp_path, True)
    update_w4a8_runtime_config(tmp_path, True)
    config = json.loads(config_path.read_text())
    assert config["ple_embedding_dtype"] == "int8"
    assert config["text_config"]["ple_embedding_dtype"] == "int8"
    runtime = config["quantization_config"]
    assert runtime["self_describing"] is True
    assert matches(
        runtime["modules_to_not_convert"], f"{LAYER}.mlp.shared_expert.gate_proj"
    )
    assert not matches(runtime["modules_to_not_convert"], f"{EXPERTS}.0.up_proj")
    update_ple_embedding_dtype(tmp_path, False)
    update_w4a8_runtime_config(tmp_path, False)
    assert json.loads(config_path.read_text()) == original


@pytest.mark.parametrize("change", ["none", "missing", "modified"])
def test_mtp_verification_checks_names_and_exact_values(tmp_path, change):
    source = tmp_path / "source"
    output = tmp_path / "output"
    tensor = torch.arange(6, dtype=torch.float32)
    write_checkpoint(source, {"source.safetensors": {MTP: tensor}})
    output_tensors = {MTP: tensor.clone(), "model.norm.weight": torch.ones(3)}
    if change == "missing":
        output_tensors.pop(MTP)
    elif change == "modified":
        output_tensors[MTP][0] += 1
    write_checkpoint(output, {"output.safetensors": output_tensors})
    if change == "none":
        verify_mtp_preserved(source, output)
    else:
        with pytest.raises(RuntimeError, match="MTP"):
            verify_mtp_preserved(source, output)


def test_restore_tokenizer_uses_source_and_removes_stale_files(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    output.mkdir()
    (source / "tokenizer_config.json").write_text('{"source": true}')
    (source / "tokens.tiktoken").write_text("source tokens")
    (output / "tokenizer_config.json").write_text('{"source": false}')
    (output / "tokens.tiktoken").write_text("stale tokens")
    (output / "stale.tiktoken").write_text("stale tokens")
    (output / "chat_template.jinja").write_text("stale template")
    (output / "config.json").write_text('{"model_type": "qwen4_moe"}')

    restore_tokenizer_files(source, output)

    assert (output / "tokenizer_config.json").read_bytes() == (
        source / "tokenizer_config.json"
    ).read_bytes()
    assert (output / "tokens.tiktoken").read_text() == "source tokens"
    assert not (output / "stale.tiktoken").exists()
    assert not (output / "chat_template.jinja").exists()
    assert json.loads((output / "config.json").read_text())["model_type"] == "qwen4_moe"
