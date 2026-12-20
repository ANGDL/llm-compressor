import json
import weakref
from copy import deepcopy
from typing import Mapping

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers.conversion_mapping import Concatenate
from transformers.core_model_loading import WeightConverter, WeightRenaming

from llmcompressor.streaming.checkpoint import (
    DirectSafetensorsWriter,
    SafetensorsWeightSource,
    TensorMetadata,
)
from llmcompressor.streaming.loading import TargetWeightLoader
from llmcompressor.streaming.materialization import (
    CastWeightMaterializer,
    DeepSeekV4WeightMaterializer,
    DeepSeekV41WeightMaterializer,
    KimiK3WeightMaterializer,
    KimiK3WeightSource,
    StreamingDTypePolicy,
    TransformersWeightMaterializer,
    WeightMaterializer,
    materialize_weights,
)
from llmcompressor.streaming.pipeline import _write_remaining_direct_shards


def test_target_install_freezes_parameters():
    target = torch.nn.Linear(4, 3)
    assert target.weight.requires_grad
    groups = TargetWeightLoader._group_tensors(target, parameters=True)
    sources = {id(original): aliases[0] for original, aliases in groups}
    values = {
        aliases[0]: original.detach().clone() for original, aliases in groups
    }

    installed = TargetWeightLoader._install_parameters(
        target, groups, sources, values
    )

    assert target.weight.requires_grad is False
    assert target.bias.requires_grad is False
    assert all(requires_grad is False for _, requires_grad, _, _ in installed)


def test_streaming_dtype_policy_preserves_control_state_by_default():
    policy = StreamingDTypePolicy.for_quantized_modules(torch.bfloat16, ("layer.proj",))

    assert policy.resolve("layer.proj.weight", torch.float32) == torch.bfloat16
    assert policy.resolve("layer.proj.bias", torch.float32) == torch.bfloat16
    assert policy.resolve("layer.attn_sink", torch.float32) == torch.float32
    assert policy.resolve("layer.norm.weight", torch.bfloat16) == torch.bfloat16
    assert policy.resolve("layer.experts.weight", torch.int8) == torch.bfloat16


def test_streaming_dtype_policy_allows_model_adapter_override():
    policy = StreamingDTypePolicy.for_quantized_modules(
        torch.bfloat16,
        ("layer.proj",),
        overrides=((r".*\.attention_sink_bias", torch.float32),),
    )

    assert policy.resolve("layer.attention_sink_bias", torch.bfloat16) == torch.float32


class ScaledIntMaterializer(WeightMaterializer):
    def dependencies(self, tensor_name: str, metadata: TensorMetadata) -> list[str]:
        return [tensor_name.replace(".weight", ".scale")]

    def materialize_cpu(
        self,
        tensor_name: str,
        tensors: Mapping[str, torch.Tensor],
        *,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        scale_name = tensor_name.replace(".weight", ".scale")
        return (tensors[tensor_name] * tensors[scale_name]).to(dtype=target_dtype)


class InvalidMaterializer(WeightMaterializer):
    def __init__(self, result):
        self.result = result

    def materialize_cpu(self, tensor_name, tensors, *, target_dtype) -> torch.Tensor:
        return self.result


class RawLifetimeMaterializer(ScaledIntMaterializer):
    def __init__(self):
        self.previous_raw = []

    def materialize_cpu(self, tensor_name, tensors, *, target_dtype):
        assert all(reference() is None for reference in self.previous_raw)
        self.previous_raw = [weakref.ref(value) for value in tensors.values()]
        return super().materialize_cpu(
            tensor_name,
            tensors,
            target_dtype=target_dtype,
        )


@pytest.fixture
def sharded_checkpoint(tmp_path):
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    shard_1 = checkpoint / "model-00001-of-00002.safetensors"
    shard_2 = checkpoint / "model-00002-of-00002.safetensors"
    save_file(
        {"layer0.weight": torch.arange(6, dtype=torch.float16).reshape(2, 3)},
        shard_1,
    )
    save_file(
        {
            "layer1.scale": torch.full((2, 1), 0.5),
            "layer1.weight": torch.arange(6, dtype=torch.int8).reshape(2, 3),
        },
        shard_2,
    )
    weight_map = {
        "layer0.weight": shard_1.name,
        "layer1.scale": shard_2.name,
        "layer1.weight": shard_2.name,
    }
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    return checkpoint


@pytest.mark.parametrize("source_dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_default_materializer_casts_supported_floats(tmp_path, source_dtype):
    path = tmp_path / "model.safetensors"
    save_file({"weight": torch.ones(2, 3, dtype=source_dtype)}, path)
    source = SafetensorsWeightSource(path)
    materializer = CastWeightMaterializer()

    result = materialize_weights(
        source,
        ["weight"],
        materializer,
        target_dtype=torch.bfloat16,
    )

    assert not hasattr(materializer, "materialize")
    assert result["weight"].dtype == torch.bfloat16
    assert result["weight"].device.type == "cpu"


def test_custom_materializer_loads_declared_dependency(sharded_checkpoint):
    source = SafetensorsWeightSource(sharded_checkpoint)

    result = materialize_weights(
        source,
        ["layer1.weight"],
        ScaledIntMaterializer(),
        target_dtype=torch.bfloat16,
    )

    expected = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3) * 0.5
    assert torch.equal(result["layer1.weight"], expected)


def test_materializer_releases_each_raw_group_before_loading_next(tmp_path):
    path = tmp_path / "model.safetensors"
    save_file(
        {
            "layer0.scale": torch.full((2, 1), 0.5),
            "layer0.weight": torch.arange(6, dtype=torch.int8).reshape(2, 3),
            "layer1.scale": torch.full((2, 1), 0.25),
            "layer1.weight": torch.arange(6, dtype=torch.int8).reshape(2, 3),
        },
        path,
    )
    materializer = RawLifetimeMaterializer()

    result = materialize_weights(
        SafetensorsWeightSource(path),
        ["layer0.weight", "layer1.weight"],
        materializer,
        target_dtype=torch.bfloat16,
    )

    assert set(result) == {"layer0.weight", "layer1.weight"}


def test_materializer_supports_legacy_source_without_group_iterator(
    sharded_checkpoint,
):
    source = SafetensorsWeightSource(sharded_checkpoint)

    class LegacySource:
        metadata = source.metadata
        load_tensors_cpu = source.load_tensors_cpu

    result = materialize_weights(
        LegacySource(),
        ["layer1.weight"],
        ScaledIntMaterializer(),
        target_dtype=torch.bfloat16,
    )

    assert result["layer1.weight"].dtype == torch.bfloat16


def test_large_materialization_reports_debug_progress(tmp_path, monkeypatch):
    from llmcompressor.streaming.materialization import base

    path = tmp_path / "model.safetensors"
    save_file(
        {f"layer{index}.weight": torch.ones(1) for index in range(65)},
        path,
    )
    messages = []
    monkeypatch.setattr(base.streaming_logger, "debug", messages.append)

    result = materialize_weights(
        SafetensorsWeightSource(path),
        [f"layer{index}.weight" for index in range(65)],
        CastWeightMaterializer(),
        target_dtype=torch.bfloat16,
    )

    assert len(result) == 65
    assert any("tensors=1-64/65" in message for message in messages)
    assert any("progress=64/65" in message for message in messages)
    assert any("progress=65/65" in message for message in messages)


def test_materializer_reads_tensors_in_physical_storage_order(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    save_file(
        {
            "layer.1.weight": torch.ones(1),
            "layer.10.weight": torch.ones(1),
            "layer.2.weight": torch.ones(1),
        },
        path,
    )
    source = SafetensorsWeightSource(path)
    requested = list(reversed(source.tensor_names()))
    expected = sorted(
        requested,
        key=lambda name: source.metadata(name).storage_index,
    )
    observed = []
    original_iter = source.iter_tensor_groups_cpu

    def recording_iter(groups):
        groups = tuple(tuple(group) for group in groups)
        observed.extend(group[0] for group in groups)
        return original_iter(groups)

    monkeypatch.setattr(source, "iter_tensor_groups_cpu", recording_iter)

    materialize_weights(
        source,
        requested,
        CastWeightMaterializer(),
        target_dtype=torch.bfloat16,
    )

    assert observed == expected


def test_missing_materializer_dependency_reports_name(sharded_checkpoint):
    source = SafetensorsWeightSource(sharded_checkpoint)

    with pytest.raises(KeyError, match="layer0.scale"):
        materialize_weights(
            source,
            ["layer0.weight"],
            ScaledIntMaterializer(),
            target_dtype=torch.bfloat16,
        )


def test_default_materializer_rejects_integer_source(sharded_checkpoint):
    source = SafetensorsWeightSource(sharded_checkpoint)

    with pytest.raises(TypeError, match="source dtype"):
        materialize_weights(
            source,
            ["layer1.weight"],
            CastWeightMaterializer(),
            target_dtype=torch.bfloat16,
        )


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (torch.ones(2, 3, dtype=torch.int8), "non-floating dtype"),
        (torch.ones(3, 2), "returned shape"),
        (torch.ones(2, 3, dtype=torch.float16), "returned dtype"),
    ],
)
def test_rejects_invalid_materializer_output(sharded_checkpoint, result, message):
    source = SafetensorsWeightSource(sharded_checkpoint)

    with pytest.raises((TypeError, ValueError), match=message):
        materialize_weights(
            source,
            ["layer0.weight"],
            InvalidMaterializer(result),
            target_dtype=torch.float32,
        )


def test_materializer_manifest_identity_is_stable_and_dtype_sensitive():
    materializer = CastWeightMaterializer()
    policy = StreamingDTypePolicy.for_quantized_modules(torch.bfloat16, ("layer.proj",))

    first = materializer.manifest_info(target_dtype=torch.bfloat16)
    second = materializer.manifest_info(target_dtype=torch.bfloat16)
    fp32 = materializer.manifest_info(target_dtype=torch.float32)
    policy_first = materializer.manifest_info(
        target_dtype=torch.bfloat16, dtype_policy=policy
    )
    policy_second = materializer.manifest_info(
        target_dtype=torch.bfloat16, dtype_policy=policy
    )

    assert first == second
    assert first.identifier.endswith("CastWeightMaterializer")
    assert first.config_sha256 != fp32.config_sha256
    assert policy_first == policy_second
    assert policy_first.config_sha256 != first.config_sha256


def test_deepseek_v4_materializer_unpacks_fp4_blocks(tmp_path):
    materializer = DeepSeekV4WeightMaterializer(fp4_block_size=32)
    name = "model.layers.0.ffn.experts.0.w1.weight"
    metadata = TensorMetadata(
        name=name,
        shape=(2, 2),
        dtype=torch.int8,
        shard=tmp_path / "model.safetensors",
    )
    packed = torch.tensor([[0x01, 0x29], [-0x6D, -0x0C]], dtype=torch.int8)
    scale = torch.full((2, 1), 127, dtype=torch.uint8)

    result = materializer.materialize_cpu(
        name,
        {name: packed, "model.layers.0.ffn.experts.0.w1.scale": scale},
        target_dtype=torch.bfloat16,
    )

    assert materializer.logical_shape(name, metadata) == (2, 4)
    assert torch.equal(
        result,
        torch.tensor(
            [[0.5, 0.0, -0.5, 1.0], [1.5, -0.5, 2.0, -6.0]],
            dtype=torch.bfloat16,
        ),
    )

@pytest.mark.parametrize("materializer_type", [
    DeepSeekV4WeightMaterializer, DeepSeekV41WeightMaterializer,
])
@pytest.mark.parametrize("block_size", [3, 32, 512])
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8])
def test_fp4_cpu_decoding_matches_all_codes_scales_and_partial_blocks(
    materializer_type, block_size, dtype, monkeypatch
):
    materializer = materializer_type()
    materializer.fp4_block_size = block_size
    packed = torch.arange(256, dtype=torch.int64).to(torch.uint8).reshape(2, 128)
    packed = packed.view(dtype)
    scale_count = (256 + block_size - 1) // block_size
    scales = torch.arange(2 * scale_count).reshape(2, scale_count)
    scales = (scales % 9 + 123).to(torch.uint8)
    table = torch.tensor(materializer._FP4_TABLE)
    expected = torch.empty(2, 256)
    raw = packed.to(torch.uint8)
    expected[:, 0::2] = table[(raw & 15).long()]
    expected[:, 1::2] = table[(raw >> 4).long()]
    columns = torch.arange(256) // block_size
    expected *= materializer._decode_e8m0(scales)[:, columns]

    def unexpected_expansion(*args, **kwargs):
        raise AssertionError("CPU FP4 scales must not expand to the full weight")

    monkeypatch.setattr(torch.Tensor, "repeat_interleave", unexpected_expansion)
    actual = materializer._dequantize_fp4(packed, scales)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("materializer_type", [
    DeepSeekV4WeightMaterializer, DeepSeekV41WeightMaterializer,
])
def test_fp4_cpu_decoder_preserves_scale_endpoints_and_noncontiguous_inputs(
    materializer_type
):
    materializer = materializer_type()
    materializer.fp4_block_size = 2
    packed = torch.tensor([[0x01, 0x29], [0xF4, 0x98]], dtype=torch.uint8).t()
    scales = torch.tensor([[0, 255], [127, 128]], dtype=torch.uint8)
    raw = packed.to(torch.uint8)
    table = torch.tensor(materializer._FP4_TABLE)
    expected = torch.empty(2, 4)
    expected[:, 0::2] = table[(raw & 15).long()]
    expected[:, 1::2] = table[(raw >> 4).long()]
    expected *= materializer._decode_e8m0(scales).repeat_interleave(2, -1)
    actual = materializer._dequantize_fp4(packed, scales)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("shape", [(0, 4), (2, 0)])
def test_fp4_cpu_decoder_accepts_empty_weights(shape):
    materializer = DeepSeekV4WeightMaterializer()
    actual = materializer._dequantize_fp4(
        torch.empty(shape, dtype=torch.uint8),
        torch.empty((shape[0], (shape[1] * 2 + 31) // 32), dtype=torch.uint8),
    )
    assert actual.shape == (shape[0], shape[1] * 2)
    assert actual.dtype == torch.float32


def test_fp4_invalid_scale_shape_fails_before_allocating_decode_storage(monkeypatch):
    materializer = DeepSeekV4WeightMaterializer()
    packed = torch.zeros(2, 16, dtype=torch.uint8)

    def unexpected_decode(*args, **kwargs):
        raise AssertionError("invalid shape must fail before scale decode")

    monkeypatch.setattr(materializer, "_decode_e8m0", unexpected_decode)
    with pytest.raises(ValueError, match="scale shape"):
        materializer._dequantize_fp4(packed, torch.zeros(2, 2, dtype=torch.uint8))


def test_fp4_cpu_decoder_keeps_cpu_storage_under_other_default_device():
    packed = torch.ones(2, 16, dtype=torch.uint8)
    scale = torch.full((2, 1), 127, dtype=torch.uint8)
    with torch.device("meta"):
        result = DeepSeekV4WeightMaterializer()._dequantize_fp4(packed, scale)
    assert result.device.type == "cpu"
    torch.testing.assert_close(result[:, 0::2], torch.full((2, 16), 0.5))
    torch.testing.assert_close(result[:, 1::2], torch.zeros(2, 16))


def test_deepseek_v4_materializer_decodes_ue8m0_endpoints():
    decoded = DeepSeekV4WeightMaterializer._decode_e8m0(
        torch.tensor([0, 127, 255], dtype=torch.uint8)
    )

    assert decoded[0].item() == 0.0
    assert decoded[1].item() == 1.0
    assert torch.isinf(decoded[2])


@pytest.mark.parametrize("mtp_index", [0, 1, 2])
def test_deepseek_v4_materializer_raw_output_names_match_sglang_contract(
    mtp_index,
):
    materializer = DeepSeekV4WeightMaterializer(save_raw_checkpoint_format=True)

    assert (
        materializer.output_tensor_name(
            f"model.mtp.{mtp_index}.ffn.experts.7.w1.weight"
        )
        == f"mtp.{mtp_index}.ffn.experts.7.w1.weight"
    )
    assert (
        materializer.output_tensor_name(
            f"model.mtp.{mtp_index}.ffn.shared_experts.w2.weight_scale"
        )
        == f"mtp.{mtp_index}.ffn.shared_experts.w2.scale"
    )
    assert (
        materializer.output_tensor_name(f"model.mtp.{mtp_index}.lm_head.weight")
        == f"mtp.{mtp_index}.head.weight"
    )
    assert (
        materializer.output_module_name(f"model.mtp.{mtp_index}.ffn.experts.7.w1")
        == f"mtp.{mtp_index}.ffn.experts.7.w1"
    )
    assert (
        materializer.output_weight_scale_name(f"mtp.{mtp_index}.ffn.experts.7.w1")
        == f"mtp.{mtp_index}.ffn.experts.7.w1.scale"
    )


@pytest.mark.parametrize("save_raw_checkpoint_format", [False, True])
def test_deepseek_v4_materializer_preserves_source_model_identity(
    save_raw_checkpoint_format,
):
    updates = DeepSeekV4WeightMaterializer(
        save_raw_checkpoint_format=save_raw_checkpoint_format
    ).output_config_updates()

    assert updates == {"torch_dtype": "bfloat16"}


@pytest.mark.parametrize(
    "materializer_cls", [DeepSeekV4WeightMaterializer, DeepSeekV41WeightMaterializer]
)
@pytest.mark.parametrize("save_raw_checkpoint_format", [False, True])
def test_deepseek_raw_selector_conversion_is_v41_only(
    materializer_cls, save_raw_checkpoint_format
):
    config = {
        "quantization_config": {
            "config_groups": {
                "experts": {
                    "targets": [
                        r"re:model\.(layers|mtp)\.\d+\.ffn\.experts\.\d+\.(w1|w2|w3)$",
                        r"re:^model\.mtp\.0\.main_proj$",
                        "model.layers.0.attn.wq_a",
                        "Linear",
                    ]
                }
            },
            "ignore": [
                "model.lm_head",
                r"re:model\.(vision|aligner)(\..*)?$",
                r"re:.*\.engram(\..*)?$",
            ],
        },
        "source_quantization_config": {"quant_method": "fp8"},
    }
    original = deepcopy(config)
    materializer = materializer_cls(
        save_raw_checkpoint_format=save_raw_checkpoint_format
    )
    output = materializer.transform_output_config(config)

    expected = deepcopy(original["quantization_config"])
    if save_raw_checkpoint_format and materializer_cls is DeepSeekV41WeightMaterializer:
        expected["config_groups"]["experts"]["targets"] = [
            r"re:(layers|mtp)\.\d+\.ffn\.experts\.\d+\.(w1|w2|w3)$",
            r"re:^mtp\.0\.main_proj$",
            "layers.0.attn.wq_a",
            "Linear",
        ]
        expected["ignore"][0] = "head"
        expected["ignore"][1] = r"re:(vision|aligner)(\..*)?$"
    assert output["quantization_config"] == expected
    assert config == original
    assert (
        output["source_quantization_config"] == original["source_quantization_config"]
    )
    assert materializer.transform_output_config(output) == output


def test_v41_raw_selectors_only_rename_model_root_and_top_level_head():
    materializer = DeepSeekV41WeightMaterializer()
    output = materializer.transform_output_config(
        {
            "quantization_config": {
                "config_groups": {
                    "group": {
                        "targets": [
                            r"re:^model\.lm_head$",
                            r"re:model\.layers\.0\.lm_head_projection$",
                            r"re:.*\.lm_head_projection$",
                            r"re:model\.layers\.0\.(w1|w2)$",
                        ]
                    }
                }
            }
        }
    )
    assert output["quantization_config"]["config_groups"]["group"]["targets"] == [
        r"re:^head$",
        r"re:layers\.0\.lm_head_projection$",
        r"re:.*\.lm_head_projection$",
        r"re:layers\.0\.(w1|w2)$",
    ]


def test_deepseek_v4_materializer_disables_absent_mtp_in_output_config():
    materializer = DeepSeekV4WeightMaterializer(source_has_mtp=False)

    output = materializer.transform_output_config(
        {
            "num_hidden_layers": 2,
            "num_nextn_predict_layers": 1,
            "compress_ratios": [0, 4, 0],
            "dspark_block_size": 5,
            "dspark_target_layer_ids": [0, 1],
        }
    )

    assert output["num_nextn_predict_layers"] == 0
    assert output["compress_ratios"] == [0, 4]
    assert output["dspark_block_size"] == 0
    assert output["dspark_target_layer_ids"] == []


def test_transformers_materializer_applies_registered_weight_conversions(
    tmp_path,
):
    class ConvertedModel(torch.nn.Module):
        base_model_prefix = ""

        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Module()
            self.layer.forget_gate = torch.nn.Module()
            self.layer.forget_gate.dt_bias = torch.nn.Parameter(torch.empty(2))
            self.layer.conv = torch.nn.Conv1d(
                6,
                6,
                kernel_size=4,
                groups=6,
                bias=False,
            )
            self.layer.experts = torch.nn.ModuleList(
                [torch.nn.Linear(2, 2, bias=False)]
            )

    path = tmp_path / "model.safetensors"
    query = torch.arange(8, dtype=torch.float16).reshape(2, 1, 4)
    key = query + 10
    value = query + 20
    dt_bias = torch.arange(2, dtype=torch.float32)
    expert = torch.eye(2, dtype=torch.float16)
    save_file(
        {
            "layer.q_conv.weight": query,
            "layer.k_conv.weight": key,
            "layer.v_conv.weight": value,
            "layer.dt_bias": dt_bias,
            "layer.experts.0.weight": expert,
        },
        path,
    )
    conversions = [
        WeightRenaming(
            r"layer\.dt_bias",
            "layer.forget_gate.dt_bias",
        ),
        WeightConverter(
            source_patterns=[
                "layer.q_conv.weight",
                "layer.k_conv.weight",
                "layer.v_conv.weight",
            ],
            target_patterns="layer.conv.weight",
            operations=[Concatenate(dim=0)],
        ),
        WeightConverter(
            source_patterns="layer.experts.*.weight",
            target_patterns="layer.packed_experts",
            operations=[Concatenate(dim=0)],
        ),
    ]
    with torch.device("meta"):
        model = ConvertedModel()
    materializer = TransformersWeightMaterializer(
        CastWeightMaterializer(), model, conversions
    )
    source = materializer.create_source(str(path))

    assert set(source.tensor_names()) == {
        "layer.forget_gate.dt_bias",
        "layer.conv.weight",
        "layer.experts.0.weight",
    }
    loader = TargetWeightLoader(model, source, materializer)
    assert loader.plan("layer.forget_gate").parameter_sources
    assert loader.plan("layer.conv").parameter_sources
    assert loader.plan("layer.experts.0").parameter_sources
    conv_metadata = source.metadata("layer.conv.weight")
    assert (
        materializer.estimate_workspace_bytes(
            "layer.conv.weight",
            conv_metadata,
            torch.bfloat16,
        )
        >= 3 * query.numel() * torch.bfloat16.itemsize
    )

    result = materialize_weights(
        source,
        source.tensor_names(),
        materializer,
        target_dtype=torch.bfloat16,
    )

    assert torch.equal(
        result["layer.conv.weight"],
        torch.cat((query, key, value), dim=0).to(torch.bfloat16),
    )
    assert torch.equal(
        result["layer.forget_gate.dt_bias"],
        dt_bias.to(torch.bfloat16),
    )
    assert torch.equal(
        result["layer.experts.0.weight"],
        expert.to(torch.bfloat16),
    )


def test_transformers_renaming_includes_new_quantization_parameters(tmp_path):
    with torch.device("meta"):
        model = torch.nn.Module()
        model.runtime = torch.nn.Linear(4, 4)
    path = tmp_path / "model.safetensors"
    save_file({"serialized.weight": torch.eye(4)}, path)
    materializer = TransformersWeightMaterializer(
        CastWeightMaterializer(),
        model,
        [WeightRenaming(r"serialized\.", "runtime.")],
    )
    materializer.create_source(str(path))
    assert materializer.output_module_name("runtime") == "serialized"
    for attribute in (
        "weight_scale",
        "weight_zero_point",
        "weight_packed",
        "weight_shape",
    ):
        name = f"runtime.{attribute}"
        expected = f"serialized.{attribute}"
        tensor = torch.ones(4)
        assert materializer.output_tensor_names(name) == (expected,)
        assert materializer.prepare_output_tensors(name, tensor)[expected] is tensor


def test_transformers_materializer_retries_renaming_for_linearized_targets(tmp_path):
    class LinearizedModel(torch.nn.Module):
        base_model_prefix = ""

        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.layers = torch.nn.ModuleList(
                [torch.nn.Linear(2, 2, bias=False)]
            )

    with torch.device("meta"):
        model = LinearizedModel()

    path = tmp_path / "model.safetensors"
    save_file({"model.layers.0.weight": torch.eye(2)}, path)
    materializer = TransformersWeightMaterializer(
        CastWeightMaterializer(),
        model,
        [
            WeightRenaming(
                r"^model\.layers\.",
                "model.language_model.layers.",
            ),
            WeightConverter(
                source_patterns="model.language_model.layers.*.weight",
                target_patterns="model.language_model.layers.*.fused",
                operations=[Concatenate(dim=0)],
            ),
        ],
    )

    source = materializer.create_source(str(path))

    assert source.tensor_names() == ("model.language_model.layers.0.weight",)
    assert materializer.output_tensor_names(
        "model.language_model.layers.0.weight"
    ) == ("model.layers.0.weight",)
    assert materializer.output_tensor_names(
        "model.language_model.layers.0.weight_scale"
    ) == ("model.layers.0.weight_scale",)


@pytest.mark.parametrize("has_exact_key", [False, True])
def test_linearized_fallback_preserves_prefixed_weights(tmp_path, has_exact_key):
    with torch.device("meta"):
        model = torch.nn.Module()
        model.base_model_prefix = "model"
        model.model = torch.nn.Module()
        model.model.experts = torch.nn.ModuleList(
            [torch.nn.Linear(2, 2, bias=False)]
        )

    short = "experts.0.weight"
    exact = f"model.{short}"
    tensors = {short: torch.eye(2)}
    if has_exact_key:
        tensors[exact] = torch.full((2, 2), 3.0)
    path = tmp_path / "model.safetensors"
    save_file(tensors, path)
    materializer = TransformersWeightMaterializer(
        CastWeightMaterializer(),
        model,
        [
            WeightConverter(
                source_patterns="experts.*.weight",
                target_patterns="experts.fused",
                operations=[Concatenate(dim=0)],
            )
        ],
    )
    source = materializer.create_source(str(path))
    assert source.tensor_names() == ((short, exact) if has_exact_key else (exact,))
    values = materialize_weights(
        source, source.tensor_names(), materializer, target_dtype=torch.float32
    )
    origin = exact if has_exact_key else short
    assert torch.equal(values[exact], tensors[origin])
    assert materializer.output_tensor_names(exact) == (origin,)
    assert materializer.output_tensor_names(f"{exact}_scale") == (f"{origin}_scale",)
    if has_exact_key:
        assert torch.equal(values[short], tensors[short])
        assert materializer.output_tensor_names(short) == (short,)


def test_linearized_fallback_rejects_ambiguous_sources(tmp_path):
    with torch.device("meta"):
        model = torch.nn.Module()
        model.experts = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False)])

    path = tmp_path / "model.safetensors"
    save_file({"a.0.weight": torch.eye(2), "b.0.weight": torch.ones(2, 2)}, path)
    materializer = TransformersWeightMaterializer(
        CastWeightMaterializer(),
        model,
        [
            WeightRenaming(r"^[ab]\.", "experts."),
            WeightConverter(
                source_patterns="experts.*.weight",
                target_patterns="experts.fused",
                operations=[Concatenate(dim=0)],
            ),
        ],
    )
    with pytest.raises(ValueError, match="Ambiguous") as exc:
        materializer.create_source(str(path))
    for name in ("experts.0.weight", "a.0.weight", "b.0.weight"):
        assert name in str(exc.value)


def test_transformers_materializer_restores_checkpoint_names_on_output(tmp_path):
    class ConvertedModel(torch.nn.Module):
        base_model_prefix = ""

        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Module()
            self.layer.attn_hc = torch.nn.Module()
            self.layer.attn_hc.fn = torch.nn.Parameter(torch.empty(2))
            self.layer.ffn_hc = torch.nn.Module()
            self.layer.ffn_hc.scale = torch.nn.Parameter(torch.empty(3))
            self.layer.self_attn = torch.nn.Module()
            self.layer.self_attn.forget_gate = torch.nn.Module()
            self.layer.self_attn.forget_gate.A_log = torch.nn.Parameter(torch.empty(2))
            self.layer.self_attn.forget_gate.dt_bias = torch.nn.Parameter(
                torch.empty(2)
            )
            self.layer.self_attn.conv1d = torch.nn.Conv1d(
                6, 6, kernel_size=4, groups=6, bias=False
            )

    q_conv = torch.arange(8, dtype=torch.float16).reshape(2, 1, 4)
    k_conv = q_conv + 10
    v_conv = q_conv + 20
    hc_attn_fn = torch.arange(2, dtype=torch.float32)
    hc_ffn_scale = torch.arange(3, dtype=torch.float32) + 40
    a_log = hc_attn_fn + 30
    dt_bias = hc_attn_fn + 50
    path = tmp_path / "model.safetensors"
    save_file(
        {
            "layer.hc_attn_fn": hc_attn_fn,
            "layer.hc_ffn_scale": hc_ffn_scale,
            "layer.self_attn.A_log": a_log,
            "layer.self_attn.dt_bias": dt_bias,
            "layer.self_attn.q_conv1d.weight": q_conv,
            "layer.self_attn.k_conv1d.weight": k_conv,
            "layer.self_attn.v_conv1d.weight": v_conv,
        },
        path,
    )
    conversions = [
        WeightRenaming("hc_attn_fn", "attn_hc.fn"),
        WeightRenaming("hc_ffn_scale", "ffn_hc.scale"),
        WeightRenaming(r"self_attn\.A_log", "self_attn.forget_gate.A_log"),
        WeightRenaming(r"self_attn\.dt_bias", "self_attn.forget_gate.dt_bias"),
        WeightConverter(
            source_patterns=[
                "self_attn.q_conv1d.weight",
                "self_attn.k_conv1d.weight",
                "self_attn.v_conv1d.weight",
            ],
            target_patterns="self_attn.conv1d.weight",
            operations=[Concatenate(dim=0)],
        ),
    ]
    with torch.device("meta"):
        model = ConvertedModel()
    materializer = TransformersWeightMaterializer(
        CastWeightMaterializer(), model, conversions
    )
    source = materializer.create_source(str(path))
    values = materialize_weights(
        source,
        source.tensor_names(),
        materializer,
        target_dtype=torch.float32,
    )

    assert materializer.output_tensor_names("layer.attn_hc.fn") == ("layer.hc_attn_fn",)
    hc_outputs = materializer.prepare_output_tensors(
        "layer.attn_hc.fn", values["layer.attn_hc.fn"]
    )
    assert tuple(hc_outputs) == ("layer.hc_attn_fn",)
    assert torch.equal(hc_outputs["layer.hc_attn_fn"], hc_attn_fn)
    assert materializer.output_tensor_names("layer.ffn_hc.scale") == (
        "layer.hc_ffn_scale",
    )
    assert materializer.output_tensor_names("layer.self_attn.forget_gate.A_log") == (
        "layer.self_attn.A_log",
    )
    a_log_outputs = materializer.prepare_output_tensors(
        "layer.self_attn.forget_gate.A_log",
        values["layer.self_attn.forget_gate.A_log"],
    )
    assert tuple(a_log_outputs) == ("layer.self_attn.A_log",)
    assert torch.equal(a_log_outputs["layer.self_attn.A_log"], a_log)
    assert materializer.output_tensor_names("layer.self_attn.forget_gate.dt_bias") == (
        "layer.self_attn.dt_bias",
    )
    conv_outputs = materializer.prepare_output_tensors(
        "layer.self_attn.conv1d.weight",
        values["layer.self_attn.conv1d.weight"],
    )
    assert tuple(conv_outputs) == (
        "layer.self_attn.q_conv1d.weight",
        "layer.self_attn.k_conv1d.weight",
        "layer.self_attn.v_conv1d.weight",
    )
    assert torch.equal(conv_outputs["layer.self_attn.q_conv1d.weight"], q_conv)
    assert torch.equal(conv_outputs["layer.self_attn.k_conv1d.weight"], k_conv)
    assert torch.equal(conv_outputs["layer.self_attn.v_conv1d.weight"], v_conv)

    output_dir = tmp_path / "output"
    writer = DirectSafetensorsWriter(output_dir, run_fingerprint="test")
    _write_remaining_direct_shards(
        writer=writer,
        source=source,
        materializer=materializer,
        dtype_policy=None,
        target_dtype=torch.float32,
        written=set(),
        omitted={},
    )
    emitted = {}
    for shard in output_dir.glob("*.safetensors"):
        emitted.update(load_file(shard))

    assert set(emitted) == {
        "layer.hc_attn_fn",
        "layer.hc_ffn_scale",
        "layer.self_attn.A_log",
        "layer.self_attn.dt_bias",
        "layer.self_attn.q_conv1d.weight",
        "layer.self_attn.k_conv1d.weight",
        "layer.self_attn.v_conv1d.weight",
    }
    assert torch.equal(emitted["layer.hc_attn_fn"], hc_attn_fn)
    assert torch.equal(emitted["layer.hc_ffn_scale"], hc_ffn_scale)
    assert torch.equal(emitted["layer.self_attn.A_log"], a_log)
    assert torch.equal(emitted["layer.self_attn.dt_bias"], dt_bias)
    assert torch.equal(emitted["layer.self_attn.q_conv1d.weight"], q_conv)
    assert torch.equal(emitted["layer.self_attn.k_conv1d.weight"], k_conv)
    assert torch.equal(emitted["layer.self_attn.v_conv1d.weight"], v_conv)


def test_kimi_k3_source_maps_packed_expert_to_logical_weight(tmp_path):
    path = tmp_path / "model.safetensors"
    raw_name = (
        "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed"
    )
    scale_name = raw_name.removesuffix("_packed") + "_scale"
    save_file(
        {
            raw_name: torch.tensor([[0x01, 0x29], [0x93, 0xF4]], dtype=torch.uint8),
            scale_name: torch.full((2, 1), 127, dtype=torch.uint8),
        },
        path,
    )
    source = KimiK3WeightSource(path)
    logical_name = raw_name.removesuffix("_packed")

    assert set(source.tensor_names()) == {logical_name}
    assert source.metadata(logical_name).shape == (2, 2)
    assert source.metadata(logical_name).dtype == torch.uint8

    result = materialize_weights(
        source,
        [logical_name],
        KimiK3WeightMaterializer(fp4_block_size=4),
        target_dtype=torch.bfloat16,
    )[logical_name]

    assert torch.equal(
        result,
        torch.tensor(
            [[0.5, 0.0, -0.5, 1.0], [1.5, -0.5, 2.0, -6.0]],
            dtype=torch.bfloat16,
        ),
    )


@pytest.mark.skipif(
    not hasattr(torch, "float8_e8m0fnu"), reason="PyTorch has no E8M0 dtype"
)
def test_kimi_k3_source_normalizes_native_e8m0_scale_to_bytes(tmp_path):
    path = tmp_path / "model.safetensors"
    raw_name = (
        "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed"
    )
    scale_name = raw_name.removesuffix("_packed") + "_scale"
    scale = torch.tensor([127, 128], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    save_file(
        {
            raw_name: torch.tensor([[0x01, 0x29]], dtype=torch.uint8),
            scale_name: scale.reshape(1, 2),
        },
        path,
    )
    source = KimiK3WeightSource(path)
    logical_name = raw_name.removesuffix("_packed")

    values = source.load_tensors_cpu([logical_name, scale_name])

    assert values[scale_name].dtype == torch.uint8
    assert values[scale_name].tolist() == [[127, 128]]


def test_kimi_k3_materializer_rejects_mismatched_scale_shape(tmp_path):
    materializer = KimiK3WeightMaterializer(fp4_block_size=4)
    name = "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight"

    with pytest.raises(ValueError, match="scale shape"):
        materializer.materialize_cpu(
            name,
            {
                name: torch.zeros((2, 2), dtype=torch.uint8),
                name.removesuffix(".weight") + ".weight_scale": torch.zeros(
                    (2, 2), dtype=torch.uint8
                ),
            },
            target_dtype=torch.bfloat16,
        )


def test_kimi_k3_materializer_decodes_ue8m0_endpoints():
    decoded = KimiK3WeightMaterializer._decode_e8m0(
        torch.tensor([0, 127, 255], dtype=torch.uint8)
    )

    assert decoded[0].item() == 0.0
    assert decoded[1].item() == 1.0
    assert torch.isinf(decoded[2])


def test_kimi_k3_materializer_kda_a_log_configuration_and_shape(tmp_path):
    materializer = KimiK3WeightMaterializer(kda_num_heads=96)
    name = "language_model.model.layers.0.self_attn.A_log"
    metadata = TensorMetadata(
        name=name,
        shape=(128,),
        dtype=torch.float32,
        shard=tmp_path / "model.safetensors",
    )
    source = torch.arange(128, dtype=torch.float32)

    result = materializer.materialize_cpu(
        name,
        {name: source},
        target_dtype=torch.bfloat16,
    )

    assert materializer.configuration()["kda_num_heads"] == 96
    assert (
        materializer.configuration()["routed_expert_loading"]
        == "resident-decoder-layer"
    )
    assert materializer.logical_shape(name, metadata) == (96,)
    assert torch.equal(result, source[:96].to(torch.bfloat16))


@pytest.mark.parametrize("shape", [(95,), (1, 1, 128, 1)])
def test_kimi_k3_materializer_rejects_invalid_kda_a_log_shape(tmp_path, shape):
    materializer = KimiK3WeightMaterializer(kda_num_heads=96)
    name = "language_model.model.layers.0.self_attn.A_log"
    metadata = TensorMetadata(
        name=name,
        shape=shape,
        dtype=torch.float32,
        shard=tmp_path / "model.safetensors",
    )

    with pytest.raises(ValueError, match="KDA A_log checkpoint tensor"):
        materializer.logical_shape(name, metadata)


def test_kimi_k3_output_config_removes_source_mxfp4_metadata():
    source_config = {
        "model_type": "kimi_k3",
        "quantization_config": {"format": "int-quantized"},
        "text_config": {
            "model_type": "kimi_linear",
            "quantization_config": {"format": "mxfp4-pack-quantized"},
        },
    }

    output_config = KimiK3WeightMaterializer().transform_output_config(source_config)

    assert output_config["quantization_config"] == {"format": "int-quantized"}
    assert "quantization_config" not in output_config["text_config"]
    assert source_config["text_config"]["quantization_config"] == {
        "format": "mxfp4-pack-quantized"
    }
