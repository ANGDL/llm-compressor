"""Transactional, tensor-at-a-time checkpoint staging."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import uuid
from collections import defaultdict
from collections.abc import Collection, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from threading import Condition
from time import perf_counter
from typing import TYPE_CHECKING, Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from llmcompressor.streaming.activations.metadata import boundary_summary
from llmcompressor.streaming.artifacts import (
    ArtifactCompatibilityError,
    fingerprint_json,
)

from .._logging import streaming_logger
from ..compaction import BoundaryCompactor, RetiredBoundaryError
from .coordinator import SingleParticipantCoordinator, fault_point

if TYPE_CHECKING:
    from llmcompressor.streaming.loading.host_memory import HostMemoryReservation

__all__ = [
    "AsyncDirectSafetensorsWriter",
    "DirectSafetensorsWriter",
    "StreamingCheckpointWriter",
    "TensorRecord",
]


_SAFETENSORS_DTYPES = {
    torch.bool: "BOOL",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float64: "F64",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.uint8: "U8",
}
for _dtype, _name in (
    ("float8_e4m3fn", "F8_E4M3"),
    ("float8_e5m2", "F8_E5M2"),
):
    if hasattr(torch, _dtype):
        _SAFETENSORS_DTYPES[getattr(torch, _dtype)] = _name


def _sync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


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
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _cpu_snapshot(
    tensors: Mapping[str, torch.Tensor],
    *,
    clone_cpu: bool = False,
    owned_cpu_tensors: Collection[str] = (),
) -> dict[str, torch.Tensor]:
    """Detach CPU snapshots, accepting explicitly transferred storage as-is."""

    owned = set(owned_cpu_tensors)
    unknown = owned.difference(tensors)
    if unknown:
        raise ValueError(
            f"Owned CPU snapshots are not present in the shard: {sorted(unknown)}"
        )

    values = {}
    for name, tensor in tensors.items():
        if name in owned:
            if tensor.device.type != "cpu" or not tensor.is_contiguous():
                raise ValueError(
                    f"Owned snapshot {name!r} must be a contiguous CPU tensor"
                )
            values[name] = tensor.detach()
            continue
        value = tensor.detach().to("cpu").contiguous()
        if clone_cpu and tensor.device.type == "cpu":
            value = value.clone()
        values[name] = value
    return values


def _validate_safetensors_header(
    path: Path, tensors: Mapping[str, torch.Tensor]
) -> None:
    """Validate a newly encoded shard without loading its tensor payloads."""

    with safe_open(path, framework="pt", device="cpu") as file:
        actual_names = set(file.keys())
        expected_names = set(tensors)
        if actual_names != expected_names:
            raise ValueError(
                f"Encoded shard tensor names disagree for {path}: "
                f"expected={sorted(expected_names)}, actual={sorted(actual_names)}"
            )
        for name, expected in tensors.items():
            tensor_slice = file.get_slice(name)
            actual_shape = tuple(tensor_slice.get_shape())
            if actual_shape != tuple(expected.shape):
                raise ValueError(
                    f"Encoded shard shape disagrees for {name!r}: "
                    f"expected={tuple(expected.shape)}, actual={actual_shape}"
                )
            expected_dtype = _SAFETENSORS_DTYPES.get(expected.dtype)
            actual_dtype = tensor_slice.get_dtype()
            if expected_dtype is not None and actual_dtype != expected_dtype:
                raise ValueError(
                    f"Encoded shard dtype disagrees for {name!r}: "
                    f"expected={expected_dtype}, actual={actual_dtype}"
                )


@dataclass(frozen=True)
class TensorRecord:
    """A durable tensor payload owned by a committed transaction."""

    name: str
    output_shard: str
    payload: Path
    dtype: str
    shape: tuple[int, ...]
    size: int
    sha256: str

    def to_dict(self, *, root: Path) -> dict[str, Any]:
        return {
            "name": self.name,
            "output_shard": self.output_shard,
            "payload": str(self.payload.relative_to(root)),
            "dtype": self.dtype,
            "shape": list(self.shape),
            "size": self.size,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], *, root: Path) -> TensorRecord:
        return cls(
            name=str(value["name"]),
            output_shard=str(value["output_shard"]),
            payload=root / str(value["payload"]),
            dtype=str(value["dtype"]),
            shape=tuple(int(item) for item in value["shape"]),
            size=int(value["size"]),
            sha256=str(value["sha256"]),
        )


def _atomic_torch_save(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as file:
            torch.save(value, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _boundary_records(boundary: Mapping[str, Any]) -> list[dict[str, Any]]:
    batches = boundary.get("batches", [])
    if not isinstance(batches, list):
        raise ValueError("Boundary batches must be a list")
    records = []
    for value in batches:
        if not isinstance(value, Mapping):
            raise ValueError("Boundary batch records must be mappings")
        required = {"index", "path", "size", "sha256", "summary"}
        if set(value) != required:
            raise ValueError(f"Boundary batch record fields must be {sorted(required)}")
        records.append(dict(value))
    return records


class _Transaction(AbstractContextManager["_Transaction"]):
    def __init__(
        self,
        writer: StreamingCheckpointWriter,
        transaction_id: str,
    ):
        self.writer = writer
        self.transaction_id = transaction_id
        self.pending = writer.transactions_dir / f"{transaction_id}.pending"
        self.committed = writer.transactions_dir / transaction_id
        self.records: dict[str, TensorRecord] = {}
        self.quantized_modules: dict[str, str] = {}
        self.omitted_tied_weights: dict[str, str] = {}
        self.config_updates: dict[str, Any] = {}
        self.boundary_records: dict[int, dict[str, Any]] = {}
        self.boundary_index: int | None = None
        self.expected_boundary_batches: int | None = None
        self._did_commit = False

    def __enter__(self) -> _Transaction:
        if self.committed.exists():
            raise FileExistsError(
                f"Transaction {self.transaction_id!r} is already committed"
            )
        shutil.rmtree(self.pending, ignore_errors=True)
        (self.pending / "tensors").mkdir(parents=True)
        return self

    def write_tensor(
        self, name: str, tensor: torch.Tensor, *, output_shard: str
    ) -> TensorRecord:
        if not name or name in self.records:
            raise ValueError(f"Duplicate or empty tensor name {name!r}")
        if not output_shard.endswith(".safetensors"):
            raise ValueError(f"Output shard must end in .safetensors: {output_shard!r}")
        value = tensor.detach().to("cpu").contiguous()
        try:
            dtype_name = _SAFETENSORS_DTYPES[value.dtype]
        except KeyError as error:
            raise TypeError(f"Unsupported output dtype {value.dtype}") from error
        payload = self.pending / "tensors" / f"{len(self.records):08d}.bin"
        digest = hashlib.sha256()
        # NumPy cannot expose every dtype supported by safetensors (notably
        # bfloat16). Viewing the contiguous tensor as bytes keeps the exact
        # storage representation without a full-size dtype conversion.
        storage = memoryview(value.reshape(-1).view(torch.uint8).numpy()).cast("B")
        with payload.open("wb") as file:
            file.write(storage)
            digest.update(storage)
            file.flush()
            os.fsync(file.fileno())
        record = TensorRecord(
            name=name,
            output_shard=output_shard,
            payload=payload,
            dtype=dtype_name,
            shape=tuple(value.shape),
            size=payload.stat().st_size,
            sha256=digest.hexdigest(),
        )
        self.records[name] = record
        return record

    def mark_quantized(self, module_name: str, format_name: str) -> None:
        previous = self.quantized_modules.setdefault(module_name, format_name)
        if previous != format_name:
            raise ValueError(
                f"Conflicting formats for quantized module {module_name!r}"
            )

    def omit_tied_weight(self, alias: str, canonical: str) -> None:
        previous = self.omitted_tied_weights.setdefault(alias, canonical)
        if previous != canonical:
            raise ValueError(f"Conflicting canonical tensor for {alias!r}")

    def update_config(self, updates: Mapping[str, Any]) -> None:
        overlap = self.config_updates.keys() & updates.keys()
        if any(self.config_updates[key] != updates[key] for key in overlap):
            raise ValueError(f"Conflicting config updates: {sorted(overlap)}")
        self.config_updates.update(updates)

    def write_boundary(
        self,
        batch_index: int,
        value: Any,
        *,
        boundary: int,
        expected_batch_count: int | None = None,
    ) -> None:
        """Stage one next-boundary batch inside this transaction."""

        if batch_index < 0 or boundary < 0:
            raise ValueError("boundary and batch_index must be non-negative")
        if not hasattr(self, "boundaries"):
            self.boundaries: dict[int, Path] = {}
        if batch_index in self.boundaries:
            raise ValueError(f"Duplicate boundary batch {batch_index}")
        path = self.pending / "boundaries" / f"batch-{batch_index:05d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_torch_save(path, value)
        self.boundaries[batch_index] = path
        self.boundary_index = boundary
        summary = boundary_summary(value)
        self.boundary_records[batch_index] = {
            "index": batch_index,
            "path": path.relative_to(self.pending).as_posix(),
            "size": path.stat().st_size,
            "sha256": _sha256_file(path),
            "summary": summary,
        }
        if expected_batch_count is not None:
            if expected_batch_count < 0:
                raise ValueError("expected_batch_count must be non-negative")
            if (
                self.expected_boundary_batches is not None
                and self.expected_boundary_batches != expected_batch_count
            ):
                raise ValueError("Conflicting expected boundary batch counts")
            self.expected_boundary_batches = expected_batch_count

    def commit(self) -> None:
        if self._did_commit:
            raise RuntimeError("Transaction has already been committed")
        if not self.records and not self.config_updates and not self.boundary_records:
            raise ValueError("Transaction has no output delta")
        if hasattr(self, "boundaries"):
            batch_indices = sorted(self.boundaries)
            expected_count = (
                self.expected_boundary_batches
                if self.expected_boundary_batches is not None
                else len(batch_indices)
            )
            if expected_count != len(batch_indices):
                raise ValueError(
                    f"Boundary {self.boundary_index} has {len(batch_indices)} "
                    f"batches, expected {expected_count}"
                )
            if batch_indices != list(range(expected_count)):
                raise ValueError(
                    f"Boundary batch indices must be contiguous from zero: "
                    f"{batch_indices}"
                )
            boundary_batches = [self.boundary_records[index] for index in batch_indices]
            boundary_digest = fingerprint_json(boundary_batches)
        else:
            boundary_batches = []
            boundary_digest = None
        metadata = {
            "schema_version": 2,
            "transaction_id": self.transaction_id,
            "run_fingerprint": self.writer.run_fingerprint,
            "records": [
                record.to_dict(root=self.pending) for record in self.records.values()
            ],
            "quantized_modules": self.quantized_modules,
            "omitted_tied_weights": self.omitted_tied_weights,
            "config_updates": self.config_updates,
            "boundary": (
                {
                    "index": self.boundary_index,
                    "expected_batch_count": len(boundary_batches),
                    "batches": boundary_batches,
                    "sha256": boundary_digest,
                }
                if hasattr(self, "boundaries")
                else None
            ),
        }
        fault_point("transaction.before_metadata")
        _atomic_json(self.pending / "metadata.json", metadata)
        fault_point("transaction.after_metadata")
        _sync_directory(self.pending / "tensors")
        if hasattr(self, "boundaries"):
            _sync_directory(self.pending / "boundaries")
        _sync_directory(self.pending)
        fault_point("transaction.before_rename")
        os.replace(self.pending, self.committed)
        _sync_directory(self.writer.transactions_dir)
        fault_point("transaction.after_rename")
        if self.writer.coordinator is not None:
            self.writer.coordinator.ensure_committed(
                self.transaction_id,
                metadata,
            )
        self._did_commit = True

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if not self._did_commit:
            shutil.rmtree(self.pending, ignore_errors=True)
        return None


class StreamingCheckpointWriter:
    """Collect subgraph output deltas and assemble output shards later.

    A transaction may contain tensors for multiple output shards. Conversely, a
    shard may receive tensors from multiple transactions. This keeps the execution
    unit (a subgraph) independent from the checkpoint file layout.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        run_fingerprint: str,
        coordinator: SingleParticipantCoordinator | None = None,
        scheme_fingerprint: str | None = None,
    ):
        if not run_fingerprint:
            raise ValueError("run_fingerprint cannot be empty")
        self.root = Path(root)
        self.run_fingerprint = run_fingerprint
        self.transactions_dir = self.root / "transactions"
        self.shards_dir = self.root / "shards"
        self.states_dir = self.root / "state"
        self.coordinator = coordinator
        self.compactor = BoundaryCompactor(self.root)
        self._scan_stats = {
            "transaction_count": 0,
            "metadata_bytes": 0,
            "payload_count": 0,
            "payload_bytes": 0,
            "boundary_count": 0,
            "boundary_bytes": 0,
        }
        self.transactions_dir.mkdir(parents=True, exist_ok=True)
        manifest = self.root / "writer.json"
        if manifest.exists():
            value = json.loads(manifest.read_text(encoding="utf-8"))
            if (
                value.get("run_fingerprint") != run_fingerprint
                or value.get("scheme_fingerprint") != scheme_fingerprint
            ):
                raise ArtifactCompatibilityError(
                    "Checkpoint staging belongs to a different quantization run"
                )
        else:
            _atomic_json(
                manifest,
                {
                    "schema_version": 1,
                    "run_fingerprint": run_fingerprint,
                    "scheme_fingerprint": scheme_fingerprint,
                },
            )

    def transaction(self, transaction_id: str) -> _Transaction:
        if not transaction_id or transaction_id.endswith(".pending"):
            raise ValueError(f"Invalid transaction id {transaction_id!r}")
        if Path(transaction_id).name != transaction_id:
            raise ValueError("transaction_id must not contain path separators")
        return _Transaction(self, transaction_id)

    def is_transaction_complete(self, transaction_id: str) -> bool:
        path = self.transactions_dir / transaction_id / "metadata.json"
        if not path.is_file():
            return False
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
            if metadata.get("run_fingerprint") != self.run_fingerprint:
                raise ArtifactCompatibilityError(
                    f"Transaction {transaction_id!r} belongs to a different run"
                )
            for record in self._records(metadata, path.parent):
                self._scan_stats["payload_count"] += 1
                self._scan_stats["payload_bytes"] += record.size
                if not self._validate_payload(record):
                    return False
            boundary = metadata.get("boundary")
            if boundary is not None:
                if self.compactor.is_retired(transaction_id):
                    return True
                batch_records = _boundary_records(boundary)
                if int(boundary.get("expected_batch_count", len(batch_records))) != len(
                    batch_records
                ):
                    return False
                if [record["index"] for record in batch_records] != list(
                    range(len(batch_records))
                ):
                    return False
                if boundary.get("sha256") != fingerprint_json(batch_records):
                    return False
                for record in batch_records:
                    self._scan_stats["boundary_count"] += 1
                    self._scan_stats["boundary_bytes"] += int(record["size"])
                    boundary_path = path.parent / record["path"]
                    if not boundary_path.is_file():
                        return False
                    if boundary_path.stat().st_size != int(record["size"]):
                        return False
                    if _sha256_file(boundary_path) != record["sha256"]:
                        return False
                    value = torch.load(
                        boundary_path, map_location="cpu", weights_only=False
                    )
                    if boundary_summary(value) != record["summary"]:
                        return False
            if self.coordinator is not None:
                self.coordinator.ensure_committed(transaction_id, metadata)
            return True
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            EOFError,
            pickle.UnpicklingError,
            json.JSONDecodeError,
        ):
            return False

    def has_transaction(self, transaction_id: str) -> bool:
        """Return whether a committed transaction directory exists.

        This intentionally does not validate the transaction. Callers can use it
        together with :meth:`is_transaction_complete` to distinguish an absent
        transaction (safe to execute) from a corrupt committed transaction (must
        not be silently overwritten).
        """

        return (self.transactions_dir / transaction_id).is_dir()

    def committed_metadata(self) -> list[dict[str, Any]]:
        self._scan_stats = {
            "transaction_count": 0,
            "metadata_bytes": 0,
            "payload_count": 0,
            "payload_bytes": 0,
            "boundary_count": 0,
            "boundary_bytes": 0,
        }
        result = []
        for directory in sorted(self.transactions_dir.iterdir()):
            if not directory.is_dir() or directory.name.endswith(".pending"):
                continue
            path = directory / "metadata.json"
            self._scan_stats["transaction_count"] += 1
            self._scan_stats["metadata_bytes"] += path.stat().st_size
            if not self.is_transaction_complete(directory.name):
                raise RuntimeError(
                    f"Committed transaction {directory.name!r} is corrupt"
                )
            result.append(json.loads(path.read_text(encoding="utf-8")))
        return result

    @property
    def scan_stats(self):
        from ..recovery import ResumeScanStats

        return ResumeScanStats(**self._scan_stats)

    def load_transaction_metadata(self, transaction_id: str) -> dict[str, Any]:
        """Load one committed transaction after validating its objects."""

        if not self.is_transaction_complete(transaction_id):
            raise RuntimeError(f"Committed transaction {transaction_id!r} is corrupt")
        path = self.transactions_dir / transaction_id / "metadata.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def iter_committed_boundary(
        self,
        transaction_id: str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ):
        """Yield committed boundary batches one at a time."""

        metadata = (
            metadata
            if metadata is not None
            else self.load_transaction_metadata(transaction_id)
        )
        boundary = metadata.get("boundary")
        if boundary is None:
            return
        if self.compactor.is_retired(transaction_id):
            raise RetiredBoundaryError(
                f"Boundary for transaction {transaction_id!r} was compacted"
            )
        root = self.transactions_dir / transaction_id
        for record in _boundary_records(boundary):
            try:
                value = torch.load(
                    root / record["path"],
                    map_location="cpu",
                    weights_only=False,
                )
            except (
                OSError,
                RuntimeError,
                EOFError,
                pickle.UnpicklingError,
            ) as error:
                raise RuntimeError(
                    f"Cannot read committed boundary batch {root / record['path']}"
                ) from error
            yield int(record["index"]), value

    def committed_boundary(self, transaction_id: str) -> tuple[int, list[Any]] | None:
        """Load a boundary committed with a subgraph transaction."""

        if not self.is_transaction_complete(transaction_id):
            return None
        metadata = self.load_transaction_metadata(transaction_id)
        boundary = metadata.get("boundary")
        if boundary is None:
            return None
        values = [
            value
            for _, value in self.iter_committed_boundary(
                transaction_id,
                metadata=metadata,
            )
        ]
        return int(boundary["index"]), values

    def assemble_shards(self) -> dict[str, dict[str, Any]]:
        metadata_values = self.committed_metadata()
        records_by_shard: dict[str, dict[str, TensorRecord]] = defaultdict(dict)
        quantized_modules: dict[str, str] = {}
        omitted_tied_weights: dict[str, str] = {}
        for metadata in metadata_values:
            root = self.transactions_dir / metadata["transaction_id"]
            for record in self._records(metadata, root):
                existing = records_by_shard[record.output_shard].get(record.name)
                if existing is not None:
                    raise ValueError(
                        f"Tensor {record.name!r} is produced by multiple transactions"
                    )
                records_by_shard[record.output_shard][record.name] = record
            self._merge_unique(quantized_modules, metadata.get("quantized_modules", {}))
            self._merge_unique(
                omitted_tied_weights, metadata.get("omitted_tied_weights", {})
            )

        states = {}
        for shard_name, records in sorted(records_by_shard.items()):
            output = self.shards_dir / shard_name
            total_size = self._assemble_safetensors(output, records)
            state = {
                "completed": True,
                "output_shard": shard_name,
                "source_shard": shard_name,
                "quantized_modules": sorted(quantized_modules),
                "module_formats": quantized_modules,
                "omitted_tied_weights": omitted_tied_weights,
                "run_fingerprint": self.run_fingerprint,
                "tensor_names": sorted(records),
                "total_size": total_size,
            }
            _atomic_json(self.states_dir / f"{shard_name}.json", state)
            states[shard_name] = state
        return states

    @staticmethod
    def _records(metadata: Mapping[str, Any], root: Path) -> list[TensorRecord]:
        return [
            TensorRecord.from_dict(value, root=root)
            for value in metadata.get("records", [])
        ]

    @staticmethod
    def _validate_payload(record: TensorRecord) -> bool:
        if not record.payload.is_file() or record.payload.stat().st_size != record.size:
            return False
        digest = hashlib.sha256()
        with record.payload.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest() == record.sha256

    @staticmethod
    def _merge_unique(target: dict[str, str], values: Mapping[str, str]) -> None:
        for key, value in values.items():
            previous = target.setdefault(key, value)
            if previous != value:
                raise ValueError(f"Conflicting output metadata for {key!r}")

    @staticmethod
    def _assemble_safetensors(path: Path, records: Mapping[str, TensorRecord]) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        offset = 0
        header = {}
        for name in sorted(records):
            record = records[name]
            header[name] = {
                "dtype": record.dtype,
                "shape": list(record.shape),
                "data_offsets": [offset, offset + record.size],
            }
            offset += record.size
        encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
        encoded += b" " * ((8 - len(encoded) % 8) % 8)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("wb") as output:
                output.write(len(encoded).to_bytes(8, byteorder="little"))
                output.write(encoded)
                for name in sorted(records):
                    with records[name].payload.open("rb") as payload:
                        shutil.copyfileobj(payload, output)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
            _sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)
        return offset


class DirectSafetensorsWriter:
    """Write each completed execution unit as its final safetensors shard.

    Unlike :class:`StreamingCheckpointWriter`, this writer has no raw tensor
    payload layer and no later shard assembly. State files contain only the
    information needed to build the final model index and compression config.
    """

    def __init__(self, root: str | Path, *, run_fingerprint: str):
        self.root = Path(root)
        self.run_fingerprint = run_fingerprint
        # ``root`` is the directory that will become output_dir. Shards are
        # therefore written at their final relative paths and never copied or
        # reassembled during publication.
        self.shards_dir = self.root
        self.states_dir = self.root / ".streaming-state"
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.states_dir.mkdir(parents=True, exist_ok=True)

    def committed_metadata(self) -> list[dict[str, Any]]:
        """Return complete shard states belonging to this run."""

        states = []
        for state_path in sorted(self.states_dir.glob("*.json")):
            state = json.loads(state_path.read_text(encoding="utf-8"))
            shard_name = state_path.name.removesuffix(".json")
            if state.get("run_fingerprint") != self.run_fingerprint:
                raise ArtifactCompatibilityError(
                    f"Direct shard {shard_name!r} belongs to a different run"
                )
            if (
                state.get("completed") is not True
                or state.get("output_shard") != shard_name
                or not (self.shards_dir / shard_name).is_file()
            ):
                raise RuntimeError(f"Direct shard {shard_name!r} is incomplete")
            states.append(state)
        return states

    def _expert_target_record(self, states):
        return {
            "run_fingerprint": self.run_fingerprint,
            "shards": {
                state["output_shard"]: fingerprint_json(state)
                for state in states
                if state["output_shard"].startswith("model-subgraph-")
            },
        }

    def commit_expert_targets(self) -> None:
        """Seal actual owner/window shards before static tensors can be added."""
        record = self._expert_target_record(self.committed_metadata())
        _atomic_json(self.states_dir / "ep-targets", record)

    def verify_expert_targets(self, states) -> None:
        path = self.states_dir / "ep-targets"
        if not path.is_file():
            raise RuntimeError("Missing completed EP target shard manifest")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record != self._expert_target_record(states):
            raise RuntimeError("Incomplete or changed EP target shards")

    def write_shard(
        self,
        shard_id: str,
        tensors: Mapping[str, torch.Tensor],
        *,
        quantized_modules: Mapping[str, str] | None = None,
        omitted_tied_weights: Mapping[str, str] | None = None,
        owned_cpu_tensors: Collection[str] = (),
    ) -> Path:
        if not shard_id or Path(shard_id).name != shard_id:
            raise ValueError(f"Invalid shard id {shard_id!r}")
        if not tensors:
            raise ValueError("A direct shard must contain at least one tensor")
        shard_name = f"model-{shard_id}.safetensors"
        output = self.shards_dir / shard_name
        state_path = self.states_dir / f"{shard_name}.json"
        if output.exists() or state_path.exists():
            raise FileExistsError(f"Direct shard {shard_id!r} already exists")
        values = _cpu_snapshot(tensors, owned_cpu_tensors=owned_cpu_tensors)
        temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
        try:
            save_file(values, temporary)
            _validate_safetensors_header(temporary, values)
            with temporary.open("rb") as file:
                os.fsync(file.fileno())
            os.replace(temporary, output)
            _sync_directory(self.shards_dir)
        finally:
            temporary.unlink(missing_ok=True)
        total_size = sum(
            value.numel() * value.element_size() for value in values.values()
        )
        _atomic_json(
            state_path,
            {
                "completed": True,
                "output_shard": shard_name,
                "quantized_modules": sorted(quantized_modules or {}),
                "module_formats": dict(quantized_modules or {}),
                "omitted_tied_weights": dict(omitted_tied_weights or {}),
                "run_fingerprint": self.run_fingerprint,
                "tensor_names": sorted(values),
                "total_size": total_size,
            },
        )
        return output


class AsyncDirectSafetensorsWriter(AbstractContextManager):
    """Write final shards on one bounded background worker.

    Producers snapshot on their current device stream before enqueueing, so
    the worker never retains model-owned accelerator storage. ``max_pending``
    bounds snapshots being prepared, queued, and written across all producers.
    """

    def __init__(
        self,
        writer: DirectSafetensorsWriter,
        *,
        max_pending: int = 1,
    ):
        if max_pending <= 0:
            raise ValueError("max_pending must be positive")
        self.writer = writer
        self.max_pending = max_pending
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="streaming-safetensors"
        )
        self._pending: list[tuple[str, Future[Path]]] = []
        self._condition = Condition()
        self._preparing = 0
        self._closed = False

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Async safetensors writer is closed")

    def _wait_oldest(self) -> None:
        shard_id, future = self._pending.pop(0)
        try:
            future.result()
        except Exception as error:
            raise RuntimeError(
                f"Asynchronous checkpoint write failed for {shard_id!r}"
            ) from error

    def poll(self) -> None:
        """Raise completed worker failures without blocking active writes."""

        with self._condition:
            self._check_open()
            self._poll_completed()

    def flush(self) -> None:
        """Wait for queued writes once all target producers have returned."""
        with self._condition:
            self._check_open()
            self._condition.wait_for(lambda: self._preparing == 0)
            while self._pending:
                self._condition.wait_for(lambda: self._pending[0][1].done())
                self._wait_oldest()

    def _poll_completed(self) -> None:
        while self._pending and self._pending[0][1].done():
            self._wait_oldest()

    def _notify_completed(self, _future: Future[Path]) -> None:
        with self._condition:
            self._condition.notify_all()

    def _write(
        self,
        shard_id: str,
        values: Mapping[str, torch.Tensor],
        quantized_modules: Mapping[str, str],
        omitted_tied_weights: Mapping[str, str],
        reservation: HostMemoryReservation | None,
    ) -> Path:
        try:
            started_at = perf_counter()
            streaming_logger.info(f"save | shard={shard_id} | started")
            output = self.writer.write_shard(
                shard_id,
                values,
                quantized_modules=quantized_modules,
                omitted_tied_weights=omitted_tied_weights,
                owned_cpu_tensors=values.keys(),
            )
            streaming_logger.info(
                f"save | shard={shard_id} | complete | "
                f"time={perf_counter() - started_at:.2f}s"
            )
            return output
        finally:
            if reservation is not None:
                reservation.close()

    @staticmethod
    def estimate_snapshot_bytes(tensors: Mapping[str, torch.Tensor]) -> int:
        return sum(
            tensor.numel() * tensor.element_size() for tensor in tensors.values()
        )

    def write_shard(
        self,
        shard_id: str,
        tensors: Mapping[str, torch.Tensor],
        *,
        quantized_modules: Mapping[str, str] | None = None,
        omitted_tied_weights: Mapping[str, str] | None = None,
        owned_cpu_tensors: Collection[str] = (),
        reservation: HostMemoryReservation | None = None,
    ) -> Path:
        """Snapshot a shard on CPU and enqueue its durable write.

        Names in ``owned_cpu_tensors`` transfer immutable tensor storage to the
        writer and are not cloned. Callers must not mutate those tensors after
        this method returns.
        """

        admitted = False
        queued = False
        wait_started = perf_counter()
        try:
            with self._condition:
                while True:
                    self._check_open()
                    self._poll_completed()
                    if len(self._pending) + self._preparing < self.max_pending:
                        self._preparing += 1
                        admitted = True
                        break
                    self._condition.wait()
            snapshot_started = perf_counter()
            values = _cpu_snapshot(
                tensors,
                clone_cpu=True,
                owned_cpu_tensors=owned_cpu_tensors,
            )
            if reservation is not None:
                reservation.commit(self.estimate_snapshot_bytes(values))
                reservation.release_reserved(reservation.reserved_bytes)
            snapshot_elapsed = perf_counter() - snapshot_started
            with self._condition:
                future = self._executor.submit(
                    self._write,
                    shard_id,
                    values,
                    dict(quantized_modules or {}),
                    dict(omitted_tied_weights or {}),
                    reservation,
                )
                self._pending.append((shard_id, future))
                self._preparing -= 1
                admitted = False
                queued = True
                future.add_done_callback(self._notify_completed)
                self._condition.notify_all()
            streaming_logger.info(
                f"save | shard={shard_id} | queued | "
                f"queue_wait_s={snapshot_started - wait_started:.2f} | "
                f"snapshot_s={snapshot_elapsed:.2f}"
            )
            return self.writer.shards_dir / f"model-{shard_id}.safetensors"
        finally:
            if admitted:
                with self._condition:
                    self._preparing -= 1
                    self._condition.notify_all()
            if not queued and reservation is not None:
                reservation.close()

    def close(self) -> None:
        """Drain all writes and propagate the first durable-write failure."""

        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()
            self._condition.wait_for(lambda: self._preparing == 0)
        error = None
        try:
            while self._pending:
                try:
                    self._wait_oldest()
                except Exception as caught:
                    if error is None:
                        error = caught
        finally:
            self._executor.shutdown(wait=True)
        if error is not None:
            raise error

    def __exit__(self, exc_type, _exc_val, _exc_tb):
        try:
            self.close()
        except Exception:
            if exc_type is None:
                raise
            streaming_logger.exception(
                "Asynchronous checkpoint writer also failed while unwinding"
            )
        return False
