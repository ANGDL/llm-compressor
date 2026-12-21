"""Finalize completed streaming staging shards into a model directory."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from llmcompressor.transformers.utils import RECIPE_FILE_NAME

from ._logging import streaming_logger
from .artifacts import ArtifactCompatibilityError, ArtifactStore, fingerprint_checkpoint
from .materialization import CastWeightMaterializer, WeightMaterializer

__all__ = ["finalize_streaming_checkpoint"]

_INDEX_NAME = "model.safetensors.index.json"
_FINALIZED = "FINALIZED"
_PUBLISH_STATE_SUFFIX = ".publish-state.json"


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(value, file, ensure_ascii=False, indent=2, sort_keys=True)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _publication_record(path: Path, fingerprint: str) -> dict[str, Any]:
    """Record small output metadata without reading multi-terabyte payloads."""
    return {
        "version": 1,
        "request_fingerprint": fingerprint,
        "metadata": {
            name: hashlib.sha256((path / name).read_bytes()).hexdigest()
            for name in ("config.json", _INDEX_NAME, RECIPE_FILE_NAME)
            if (path / name).is_file()
        },
        "shards": {
            shard.name: shard.stat().st_size for shard in path.glob("*.safetensors")
        },
    }


def validate_published_output(path: Path, fingerprint: str) -> None:
    """Only reuse a matching publication with a complete indexed tensor set."""
    try:
        record = json.loads((path / _FINALIZED).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ArtifactCompatibilityError(
            f"Invalid or legacy FINALIZED marker in {path}. Use a new directory."
        ) from error
    if not isinstance(record, dict) or record.get("request_fingerprint") != fingerprint:
        raise ArtifactCompatibilityError(
            f"Published output {path} belongs to a different run"
        )
    if record != _publication_record(path, fingerprint):
        raise ArtifactCompatibilityError(
            f"Incomplete or changed published output: {path}"
        )
    index = json.loads((path / _INDEX_NAME).read_text(encoding="utf-8"))
    actual = {}
    for name in record["shards"]:
        headers, _ = _read_shard_headers(path / name)
        for key in headers:
            if key in actual:
                raise ArtifactCompatibilityError(f"Duplicate published tensor {key}")
            actual[key] = name
    if not actual or actual != index["weight_map"]:
        raise ArtifactCompatibilityError("Published shards disagree with the index")


def _publish_state_path(staging: Path) -> Path:
    return staging.parent / f".{staging.name}{_PUBLISH_STATE_SUFFIX}"


def _write_publish_state(path: Path, *, phase: str, **values: Any) -> None:
    _atomic_json(
        path,
        {
            "schema_version": 1,
            "phase": phase,
            **values,
        },
    )


def _read_publish_state(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read publish state {path}") from error
    if value.get("schema_version") != 1 or not value.get("phase"):
        raise RuntimeError(f"Invalid publish state {path}")
    return value


def _recover_published_output(
    *,
    state_path: Path,
    output: Path,
    backup: Path,
    fingerprint: str | None,
) -> bool:
    state = _read_publish_state(state_path)
    if state is None:
        return False
    phase = state["phase"]
    if phase == "installed" or phase == "cleaned":
        if output.is_dir() and (output / _FINALIZED).is_file():
            if fingerprint is None:
                raise ArtifactCompatibilityError("Cannot verify installed publication")
            validate_published_output(output, fingerprint)
            shutil.rmtree(output / ".streaming-state", ignore_errors=True)
            if backup.exists():
                shutil.rmtree(backup)
            state_path.unlink(missing_ok=True)
            return True
        raise RuntimeError(
            f"Publish state {state_path} says output is installed but output "
            "is incomplete"
        )
    if phase == "backed_up" and backup.exists() and not output.exists():
        os.replace(backup, output)
        _sync_directory(output.parent)
        state_path.unlink(missing_ok=True)
        return False
    return False


def _sync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _dtype_size(dtype_name: str) -> int:
    names = {
        "BOOL": torch.bool,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I8": torch.int8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "U8": torch.uint8,
    }
    for _name, _dtype in (
        ("F8_E4M3", "float8_e4m3fn"),
        ("F8_E5M2", "float8_e5m2"),
        ("F8_E8M0", "float8_e8m0fnu"),
    ):
        if hasattr(torch, _dtype):
            names[_name] = getattr(torch, _dtype)
    try:
        return torch.empty((), dtype=names[dtype_name]).element_size()
    except KeyError as error:
        raise ValueError(
            f"Unsupported output safetensors dtype {dtype_name!r}"
        ) from error


def _read_shard_headers(shard: Path) -> tuple[dict[str, tuple[int, ...]], int]:
    tensors = {}
    total_size = 0
    with safe_open(shard, framework="pt", device="cpu") as file:
        for name in file.keys():
            if name in tensors:
                raise ValueError(f"Duplicate tensor {name!r} in {shard.name}")
            tensor_slice = file.get_slice(name)
            shape = tuple(tensor_slice.get_shape())
            tensors[name] = shape
            numel = 1
            for dimension in shape:
                numel *= dimension
            total_size += numel * _dtype_size(tensor_slice.get_dtype())
    return tensors, total_size


def _update_config(
    config: dict[str, Any],
    quantization_config: Mapping[str, Any] | None,
    updates: Mapping[str, Any],
) -> dict[str, Any]:
    updated = dict(config)
    updated.update(updates)
    qconfig = dict(quantization_config or updated.get("quantization_config", {}))
    qconfig.setdefault("quant_method", "compressed-tensors")
    qconfig.setdefault("format", "pack-quantized")
    qconfig["quantization_status"] = "compressed"
    updated["quantization_config"] = qconfig
    return updated


def _validate_transformers_config(path: Path) -> None:
    try:
        from transformers import AutoConfig

        AutoConfig.from_pretrained(
            path,
            local_files_only=True,
            trust_remote_code=True,
        )
    except Exception as error:
        raise ValueError(
            f"Final config cannot be loaded by AutoConfig: {error}"
        ) from error


def _validate_quantized_module_weights(
    weight_map: Mapping[str, str],
    quantized_modules: Iterable[str],
    module_formats: Mapping[str, str],
    materializer: WeightMaterializer | None = None,
) -> None:
    materializer = materializer or CastWeightMaterializer()
    for module_name in quantized_modules:
        format_name = module_formats.get(module_name)
        expected_weights = (
            (f"{module_name}.weight",)
            if format_name in {"int-quantized", "float-quantized"}
            else (
                f"{module_name}.weight_packed",
                f"{module_name}.weight_compressed",
            )
        )
        if not any(name in weight_map for name in expected_weights):
            raise ValueError(
                f"Quantized module {module_name!r} has no weight for format "
                f"{format_name!r}"
            )
        weight_scale_name = materializer.output_weight_scale_name(module_name)
        if weight_scale_name not in weight_map:
            raise ValueError(
                f"Quantized module {module_name!r} has no weight scale "
                f"{weight_scale_name!r}"
            )


def finalize_streaming_checkpoint(
    *,
    checkpoint: str | Path,
    artifact_dir: str | Path,
    staging_dir: str | Path,
    output_dir: str | Path,
    quantization_config: Mapping[str, Any] | None = None,
    materializer: WeightMaterializer | None = None,
    copy_auxiliary_files: bool = True,
    validate_config: bool = True,
    cleanup_staging: bool = False,
    publish_in_place: bool = False,
    overwrite_output: bool = False,
    recipe_yaml: str | None = None,
    expected_run_fingerprint: str | None = None,
    request_fingerprint: str | None = None,
) -> Path:
    """Publish complete staging shards as a standard indexed checkpoint."""
    source_dir = Path(checkpoint).expanduser().resolve()
    staging = Path(staging_dir).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    publish_state = _publish_state_path(staging)
    backup = staging.parent / "replaced-output"
    if not source_dir.is_dir():
        raise ValueError(f"checkpoint must be a directory: {source_dir}")
    if output == source_dir:
        raise ValueError("output_dir must differ from the source checkpoint")
    if publish_in_place and _recover_published_output(
        state_path=publish_state,
        output=output,
        backup=backup,
        fingerprint=request_fingerprint or expected_run_fingerprint,
    ):
        return output
    if output.exists() and any(output.iterdir()) and not overwrite_output:
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if publish_in_place and staging.stat().st_dev != output.parent.stat().st_dev:
        raise OSError(
            "work_dir and output_dir must be on the same filesystem for "
            "copy-free publication"
        )

    store = ArtifactStore(artifact_dir)
    manifest = store.load_manifest()
    if (
        fingerprint_checkpoint(source_dir).content_fingerprint
        != manifest.source.content_fingerprint
    ):
        raise ValueError(
            "Calibration artifacts belong to a different source checkpoint"
        )
    # Standalone finalize has no caller-supplied run ID. Reconstruct it
    # independently so swapping either artifacts or staged shards fails closed.
    writer_path = staging / "writer.json"
    if writer_path.is_file() or expected_run_fingerprint is None:
        if not writer_path.is_file():
            raise ArtifactCompatibilityError("Missing staging writer identity")
        writer = json.loads(writer_path.read_text(encoding="utf-8"))
        scheme = writer.get("scheme_fingerprint")
        if scheme is not None:
            actual = store.quantization_fingerprint(scheme)
            if writer.get("run_fingerprint") != actual or (
                expected_run_fingerprint is not None
                and expected_run_fingerprint != actual
            ):
                raise ArtifactCompatibilityError("Staging belongs to a different run")
            expected_run_fingerprint = actual
        elif expected_run_fingerprint is None:
            raise ArtifactCompatibilityError("Missing staging calibration identity")
    materializer = materializer or CastWeightMaterializer()
    source = materializer.create_source(str(source_dir))
    source_names = set(source.tensor_names())
    output_source_names = {}
    for source_name in source_names:
        for output_name in materializer.output_tensor_names(source_name):
            previous = output_source_names.setdefault(output_name, source_name)
            if previous != source_name:
                raise ValueError(
                    "Materializer output tensor names are not unique: "
                    f"{previous!r} and {source_name!r} both map to "
                    f"{output_name!r}"
                )
    shards_dir = staging if publish_in_place else staging / "shards"
    states_dir = staging / ".streaming-state" if publish_in_place else staging / "state"
    if not shards_dir.is_dir() or not states_dir.is_dir():
        raise RuntimeError("Staging directory is incomplete")
    preserved = materializer.save_preserved_tensors(source_dir, shards_dir)
    preserved_files = set(preserved.values())
    for filename in preserved_files:
        if Path(filename).name != filename:
            raise ValueError("Preserved shard must be a filename within staging")
        headers, size = _read_shard_headers(shards_dir / filename)
        if set(headers) != {
            name for name, shard_name in preserved.items() if shard_name == filename
        }:
            raise ValueError("Preserved tensor manifest disagrees with shard headers")
        state_path = states_dir / f"{filename}.json"
        if not state_path.exists():
            _atomic_json(
                state_path,
                {
                    "completed": True,
                    "tensor_names": sorted(headers),
                    "total_size": size,
                    "run_fingerprint": expected_run_fingerprint,
                },
            )
    actual_shards = {path.name for path in shards_dir.glob("*.safetensors")}
    actual_states = {
        path.name.removesuffix(".json") for path in states_dir.glob("*.json")
    }
    if not actual_shards or actual_shards != actual_states:
        raise RuntimeError(
            "Staging directory is incomplete: every final shard must have "
            "exactly one state record; "
            f"shards={sorted(actual_shards)}, states={sorted(actual_states)}"
        )
    expected_shards = actual_shards

    temporary = (
        staging
        if publish_in_place
        else (output.parent / f".{output.name}.{uuid.uuid4().hex}.tmp")
    )
    try:
        temporary.mkdir(parents=True, exist_ok=publish_in_place)
        weight_map: dict[str, str] = {}
        quantized_modules: set[str] = set()
        module_formats: dict[str, str] = {}
        omitted_tied_weights: dict[str, str] = {}
        total_size = 0
        sorted_shards = sorted(expected_shards)
        width = max(2, len(str(len(sorted_shards))))
        for shard_index, shard_name in enumerate(sorted_shards, start=1):
            streaming_logger.info(
                f"finalize | [{shard_index:0{width}d}/"
                f"{len(sorted_shards):0{width}d}] "
                f"validate | shard={shard_name}"
            )
            shard = shards_dir / shard_name
            state_path = states_dir / f"{shard_name}.json"
            if not shard.is_file() or not state_path.is_file():
                raise RuntimeError(f"Staging shard {shard_name!r} is incomplete")
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("completed") is not True:
                raise RuntimeError(f"Staging shard {shard_name!r} is not complete")
            if (
                expected_run_fingerprint is not None
                and state.get("run_fingerprint") != expected_run_fingerprint
            ):
                raise ValueError(
                    f"Staging shard {shard_name!r} belongs to a different run"
                )
            headers, shard_size = _read_shard_headers(shard)
            if state.get("tensor_names") != sorted(headers):
                raise ValueError(f"State tensor list disagrees with {shard_name!r}")
            if state.get("total_size") != shard_size:
                raise ValueError(f"State total_size disagrees with {shard_name!r}")
            quantized_modules.update(state.get("quantized_modules", ()))
            module_formats.update(state.get("module_formats", {}))
            omitted_tied_weights.update(state.get("omitted_tied_weights", {}))
            for tensor_name in headers:
                if tensor_name in weight_map:
                    raise ValueError(
                        f"Tensor {tensor_name!r} appears in multiple shards"
                    )
                weight_map[tensor_name] = shard_name
            total_size += shard_size
            if not publish_in_place:
                destination = temporary / shard_name
                try:
                    os.link(shard, destination)
                except OSError:
                    shutil.copy2(shard, destination)

        streaming_logger.info(
            "finalize | validate model metadata | "
            f"tensors={len(weight_map)} | "
            f"quantized_modules={len(quantized_modules)}"
        )
        for alias, canonical in omitted_tied_weights.items():
            if alias in weight_map:
                raise ValueError(f"Omitted tied weight {alias!r} is still present")
            if alias not in output_source_names:
                raise ValueError(f"Unknown omitted tied weight {alias!r}")
            if canonical not in weight_map:
                raise ValueError(
                    f"Canonical tensor {canonical!r} for tied weight {alias!r} "
                    "is missing"
                )
        _validate_quantized_module_weights(
            weight_map, quantized_modules, module_formats, materializer
        )
        for source_name in source_names:
            module_name, separator, tensor_name = source_name.rpartition(".")
            output_names = materializer.output_tensor_names(source_name)
            if separator and tensor_name == "weight":
                try:
                    output_module_name = materializer.output_module_name(module_name)
                except ValueError:
                    output_module_name = None
                if output_module_name in quantized_modules:
                    continue
            missing_output_names = [
                output_name
                for output_name in output_names
                if output_name not in weight_map
                and output_name not in omitted_tied_weights
            ]
            if missing_output_names:
                raise ValueError(
                    "Non-quantized source tensor is missing from output: "
                    f"{source_name!r} -> {missing_output_names!r}"
                )
        streaming_logger.info("finalize | model metadata valid")

        index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
        _atomic_json(temporary / _INDEX_NAME, index)

        config_path = source_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Missing source config: {config_path}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        output_config = _update_config(
            config,
            quantization_config,
            materializer.output_config_updates(),
        )
        output_config = materializer.transform_output_config(output_config)
        if not isinstance(output_config, Mapping):
            raise TypeError("Materializer returned a non-mapping output config")
        _atomic_json(temporary / "config.json", dict(output_config))
        if recipe_yaml is not None:
            recipe_content = recipe_yaml.encode("utf-8")
            if recipe_content and not recipe_content.endswith(b"\n"):
                recipe_content += b"\n"
            recipe_path = temporary / RECIPE_FILE_NAME
            with recipe_path.open("wb") as file:
                file.write(recipe_content)
                file.flush()
                os.fsync(file.fileno())

        if copy_auxiliary_files:
            for path in source_dir.iterdir():
                if (
                    path.name
                    in {"config.json", RECIPE_FILE_NAME, _INDEX_NAME, _FINALIZED}
                    or path.suffix == ".safetensors"
                ):
                    continue
                destination = temporary / path.name
                if path.is_dir():
                    shutil.copytree(path, destination, dirs_exist_ok=True)
                else:
                    shutil.copy2(path, destination)

        if validate_config:
            _validate_transformers_config(temporary)
        _atomic_json(
            temporary / _FINALIZED,
            _publication_record(
                temporary, request_fingerprint or expected_run_fingerprint
            ),
        )
        if publish_in_place:
            _write_publish_state(
                publish_state,
                phase="ready",
                staging=str(temporary),
                output=str(output),
                backup=str(backup),
            )
            if backup.exists():
                raise FileExistsError(
                    f"Cannot safely replace output while backup exists: {backup}"
                )
            replaced = False
            if output.exists():
                if any(output.iterdir()):
                    os.replace(output, backup)
                    replaced = True
                else:
                    output.rmdir()
            _write_publish_state(
                publish_state,
                phase="backed_up",
                staging=str(temporary),
                output=str(output),
                backup=str(backup),
            )
            try:
                os.replace(temporary, output)
                _sync_directory(output.parent)
                _write_publish_state(
                    publish_state,
                    phase="installed",
                    staging=str(temporary),
                    output=str(output),
                    backup=str(backup),
                )
                shutil.rmtree(output / ".streaming-state", ignore_errors=True)
                _write_publish_state(
                    publish_state,
                    phase="cleaned",
                    staging=str(temporary),
                    output=str(output),
                    backup=str(backup),
                )
            except Exception:
                if replaced and not output.exists():
                    os.replace(backup, output)
                raise
            if replaced:
                shutil.rmtree(backup)
            publish_state.unlink(missing_ok=True)
        else:
            if overwrite_output and output.exists():
                if any(output.iterdir()):
                    shutil.rmtree(output)
                else:
                    output.rmdir()
            os.replace(temporary, output)
    except Exception:
        if not publish_in_place:
            shutil.rmtree(temporary, ignore_errors=True)
        raise
    if cleanup_staging:
        shutil.rmtree(staging)
    return output
