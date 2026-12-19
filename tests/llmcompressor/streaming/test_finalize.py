from __future__ import annotations

import json
import os

import pytest
import torch
from compressed_tensors.quantization import QuantizationArgs
from safetensors import safe_open
from safetensors.torch import save_file

from llmcompressor.streaming import (
    collect_calibration_statistics,
    finalize_streaming_checkpoint,
    quantize_streaming,
)
from llmcompressor.streaming.finalize import (
    _publish_state_path,
    _validate_quantized_module_weights,
    _validate_transformers_config,
    _write_publish_state,
)
from tests.llmcompressor.streaming.test_quantize import TwoLayer, prepare, scheme


def test_finalize_builds_index_config_and_preserves_auxiliary_files(tmp_path):
    checkpoint, artifacts, _, _ = prepare(tmp_path)
    (checkpoint / "tokenizer.json").write_text("{}", encoding="utf-8")
    staging = tmp_path / "staging"
    quantize_streaming(
        checkpoint=checkpoint,
        artifact_dir=artifacts,
        staging_dir=staging,
        schemes={"layers.0": scheme()},
        target_dtype=torch.float32,
    )

    output = finalize_streaming_checkpoint(
        checkpoint=checkpoint,
        artifact_dir=artifacts,
        staging_dir=staging,
        output_dir=tmp_path / "output",
        recipe_yaml="default_stage:\n  quantization_modifiers: {}\n",
        validate_config=False,
    )
    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == {
        "layers.0.weight_scale",
        "layers.0.weight_packed",
        "layers.0.weight_shape",
        "layers.0.bias",
        "layers.1.weight",
        "layers.1.bias",
    }
    assert index["metadata"]["total_size"] > 0
    config = json.loads((output / "config.json").read_text())
    assert config["quantization_config"]["quantization_status"] == "compressed"
    assert (output / "tokenizer.json").is_file()
    assert (output / "FINALIZED").is_file()
    assert (output / "recipe.yaml").read_text() == (
        "default_stage:\n  quantization_modifiers: {}\n"
    )

    for name, shard_name in index["weight_map"].items():
        with safe_open(output / shard_name, framework="pt", device="cpu") as file:
            assert name in file.keys()


def test_quantized_module_validation_uses_direct_key_lookup():
    class MembershipOnly:
        def __init__(self, names):
            self.names = set(names)
            self.lookups = 0

        def __contains__(self, name):
            self.lookups += 1
            return name in self.names

        def __iter__(self):
            raise AssertionError("weight_map must not be scanned")

    weight_map = MembershipOnly(
        {
            "int_layer.weight",
            "int_layer.weight_scale",
            "packed_layer.weight_packed",
            "packed_layer.weight_scale",
        }
    )

    _validate_quantized_module_weights(
        weight_map,
        ("int_layer", "packed_layer"),
        {
            "int_layer": "int-quantized",
            "packed_layer": "pack-quantized",
        },
    )

    assert weight_map.lookups == 4


def test_finalize_rejects_incomplete_staging_without_publishing(tmp_path):
    checkpoint, artifacts, _, _ = prepare(tmp_path)
    staging = tmp_path / "staging"
    quantize_streaming(
        checkpoint=checkpoint,
        artifact_dir=artifacts,
        staging_dir=staging,
        schemes={"layers.0": scheme()},
        target_dtype=torch.float32,
    )
    (staging / "state/model-00002-of-00002.safetensors.json").unlink()
    output = tmp_path / "output"
    with pytest.raises(RuntimeError, match="incomplete"):
        finalize_streaming_checkpoint(
            checkpoint=checkpoint,
            artifact_dir=artifacts,
            staging_dir=staging,
            output_dir=output,
            validate_config=False,
        )
    assert not output.exists()
    assert not list(tmp_path.glob(".output.*.tmp"))


def test_finalize_rejects_staging_from_a_different_run(tmp_path):
    checkpoint, artifacts, _, _ = prepare(tmp_path)
    staging = tmp_path / "staging"
    quantize_streaming(
        checkpoint=checkpoint,
        artifact_dir=artifacts,
        staging_dir=staging,
        schemes={"layers.0": scheme()},
        target_dtype=torch.float32,
    )

    with pytest.raises(ValueError, match="belongs to a different run"):
        finalize_streaming_checkpoint(
            checkpoint=checkpoint,
            artifact_dir=artifacts,
            staging_dir=staging,
            output_dir=tmp_path / "output",
            expected_run_fingerprint="different-run",
            validate_config=False,
        )


def test_finalize_refuses_existing_or_source_output(tmp_path):
    checkpoint, artifacts, _, _ = prepare(tmp_path)
    staging = tmp_path / "staging"
    quantize_streaming(
        checkpoint=checkpoint,
        artifact_dir=artifacts,
        staging_dir=staging,
        schemes={"layers.0": scheme()},
        target_dtype=torch.float32,
    )
    with pytest.raises(ValueError, match="differ"):
        finalize_streaming_checkpoint(
            checkpoint=checkpoint,
            artifact_dir=artifacts,
            staging_dir=staging,
            output_dir=checkpoint,
            validate_config=False,
        )


@pytest.mark.parametrize(("num_bits", "expected_columns"), [(8, 4), (4, 2)])
def test_finalize_accepts_int_quantized_weight(
    tmp_path, num_bits, expected_columns
):
    checkpoint, artifacts, _, _ = prepare(tmp_path)
    dense_scheme = scheme()
    dense_scheme.weights.num_bits = num_bits
    dense_scheme.input_activations = QuantizationArgs(
        num_bits=8, strategy="token", dynamic=True
    )
    staging = tmp_path / "staging"
    quantize_streaming(
        checkpoint=checkpoint,
        artifact_dir=artifacts,
        staging_dir=staging,
        schemes={"layers.0": dense_scheme},
        target_dtype=torch.float32,
    )

    output = finalize_streaming_checkpoint(
        checkpoint=checkpoint,
        artifact_dir=artifacts,
        staging_dir=staging,
        output_dir=tmp_path / "output",
        quantization_config={"format": "int-quantized"},
        validate_config=False,
    )
    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert "layers.0.weight" in index["weight_map"]
    assert "layers.0.weight_packed" not in index["weight_map"]
    with safe_open(
        output / index["weight_map"]["layers.0.weight"],
        framework="pt",
        device="cpu",
    ) as file:
        assert file.get_tensor("layers.0.weight").shape == (4, expected_columns)


def test_finalize_omits_identical_declared_tied_weight(tmp_path, monkeypatch):
    checkpoint, _, model, inputs = prepare(tmp_path)
    shard = checkpoint / "model-00002-of-00002.safetensors"
    with safe_open(shard, framework="pt", device="cpu") as file:
        tensors = {name: file.get_tensor(name) for name in file.keys()}
    tensors["lm_head.weight"] = model.layers[0].weight.detach().clone()
    save_file(tensors, shard)
    index_path = checkpoint / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"]["lm_head.weight"] = shard.name
    index_path.write_text(json.dumps(index), encoding="utf-8")

    artifacts = tmp_path / "tied-artifacts"
    collect_calibration_statistics(
        model_factory=type(model),
        checkpoint=str(checkpoint),
        artifact_dir=str(artifacts),
        calibration_batches=inputs,
        targets=("layers.0", "layers.1"),
        recipe={"GPTQModifier": {}},
        dataset_fingerprint="d" * 64,
        algorithms=("gptq",),
        target_dtype=torch.float32,
    )
    monkeypatch.setattr(
        "llmcompressor.streaming.quantize.infer_transformers_tied_weights",
        lambda _: {"lm_head.weight": "layers.0.weight"},
    )
    staging = tmp_path / "tied-staging"
    quantize_streaming(
        checkpoint=checkpoint,
        artifact_dir=artifacts,
        staging_dir=staging,
        schemes={"layers.1": scheme()},
        target_dtype=torch.float32,
    )
    output = finalize_streaming_checkpoint(
        checkpoint=checkpoint,
        artifact_dir=artifacts,
        staging_dir=staging,
        output_dir=tmp_path / "tied-output",
        validate_config=False,
    )
    output_index = json.loads(
        (output / "model.safetensors.index.json").read_text()
    )
    assert "layers.0.weight" in output_index["weight_map"]
    assert "lm_head.weight" not in output_index["weight_map"]


def test_validate_transformers_config_passes_trust_remote_code(tmp_path, monkeypatch):
    recorded = {}

    class FakeAutoConfig:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            recorded["path"] = path
            recorded["kwargs"] = kwargs

    monkeypatch.setattr(
        "transformers.AutoConfig.from_pretrained",
        FakeAutoConfig.from_pretrained,
    )

    _validate_transformers_config(tmp_path)
    assert recorded["path"] == tmp_path
    assert recorded["kwargs"] == {
        "local_files_only": True,
        "trust_remote_code": True,
    }


def test_finalize_copy_auxiliary_directory_when_destination_already_exists(
    tmp_path,
):
    checkpoint, artifacts, _, _ = prepare(tmp_path)
    extra_dir = checkpoint / "custom_module"
    extra_dir.mkdir()
    (extra_dir / "custom.py").write_text("# custom code\n", encoding="utf-8")

    staging = tmp_path / "staging"
    quantize_streaming(
        checkpoint=checkpoint,
        artifact_dir=artifacts,
        staging_dir=staging,
        schemes={"layers.0": scheme()},
        target_dtype=torch.float32,
    )

    output = finalize_streaming_checkpoint(
        checkpoint=checkpoint,
        artifact_dir=artifacts,
        staging_dir=staging,
        output_dir=tmp_path / "output",
        validate_config=False,
    )
    assert (output / "custom_module" / "custom.py").is_file()

    # Finalize again to an output where the directory already exists
    output2 = finalize_streaming_checkpoint(
        checkpoint=checkpoint,
        artifact_dir=artifacts,
        staging_dir=staging,
        output_dir=output,
        overwrite_output=True,
        validate_config=False,
    )
    assert (output2 / "custom_module" / "custom.py").is_file()


def test_publish_state_recovers_after_output_was_backed_up(tmp_path):
    checkpoint, artifacts, _, _ = prepare(tmp_path)
    staging = tmp_path / "staging"
    quantize_streaming(
        checkpoint=checkpoint,
        artifact_dir=artifacts,
        staging_dir=staging,
        schemes={"layers.0": scheme()},
        target_dtype=torch.float32,
    )
    for shard in (staging / "shards").glob("*.safetensors"):
        os.replace(shard, staging / shard.name)
    os.replace(staging / "state", staging / ".streaming-state")
    (staging / "shards").rmdir()
    output = tmp_path / "output"
    output.mkdir()
    (output / "old.txt").write_text("old", encoding="utf-8")
    backup = tmp_path / "replaced-output"
    os.replace(output, backup)
    state_path = _publish_state_path(staging)
    _write_publish_state(
        state_path,
        phase="backed_up",
        staging=str(staging),
        output=str(output),
        backup=str(backup),
    )

    result = finalize_streaming_checkpoint(
        checkpoint=checkpoint,
        artifact_dir=artifacts,
        staging_dir=staging,
        output_dir=output,
        publish_in_place=True,
        overwrite_output=True,
        validate_config=False,
    )

    assert result == output
    assert (output / "FINALIZED").is_file()
    assert not (output / "old.txt").exists()
    assert not backup.exists()
    assert not state_path.exists()





@pytest.mark.parametrize("change", ["source", "dataset", "statistics"])
def test_stage_reuse_requires_matching_calibration(tmp_path, change):
    from llmcompressor.streaming import ArtifactCompatibilityError, ArtifactStore

    checkpoint, artifacts, _, inputs = prepare(tmp_path)
    staging = tmp_path / "staging"
    options = dict(
        staging_dir=staging, schemes={"layers.0": scheme()}, target_dtype=torch.float32
    )
    quantize_streaming(checkpoint=checkpoint, artifact_dir=artifacts, **options)
    if change == "source":
        shard = checkpoint / "model-00001-of-00002.safetensors"
        with safe_open(shard, framework="pt", device="cpu") as file:
            values = {key: file.get_tensor(key).clone() for key in file.keys()}
        values["layers.0.bias"].add_(1)
        save_file(values, shard)
        os.utime(shard, (1, 1))
    if change == "statistics":
        store = ArtifactStore(artifacts)
        stats = store.load_target_statistics(0)
        stats["layers.0.gptq_hessian"] = stats["layers.0.gptq_hessian"] * 2
        store.commit_target(store.load_target_metadata(0), stats)
    else:
        artifacts = tmp_path / "other-artifacts"
        collect_calibration_statistics(
            model_factory=TwoLayer,
            checkpoint=checkpoint,
            artifact_dir=artifacts,
            calibration_batches=inputs,
            targets=("layers.0", "layers.1"),
            recipe={"GPTQModifier": {}},
            dataset_fingerprint=("d" if change == "dataset" else "c") * 64,
            algorithms=("gptq", "imatrix"),
            target_dtype=torch.float32,
        )

    with pytest.raises(ArtifactCompatibilityError, match="different quantization"):
        quantize_streaming(checkpoint=checkpoint, artifact_dir=artifacts, **options)
    with pytest.raises(ArtifactCompatibilityError, match="different run"):
        finalize_streaming_checkpoint(
            checkpoint=checkpoint,
            artifact_dir=artifacts,
            staging_dir=staging,
            output_dir=tmp_path / "output",
            validate_config=False,
        )
    assert not (tmp_path / "output").exists()
