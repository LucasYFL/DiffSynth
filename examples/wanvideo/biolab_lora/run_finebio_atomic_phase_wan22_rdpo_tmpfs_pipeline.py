#!/usr/bin/env python3
"""Run the existing Wan2.2 RDPO production pipeline from volatile tmpfs.

This is an additive storage wrapper.  It does not reimplement or alter any of
the nine production phases.  Pair and training outputs are pinned below one
dedicated ``/dev/shm`` attempt root, while the inner pipeline job directory and
the final promotion live on the durable ``/workspace/yifu`` volume.

Operational contract
--------------------
* A fresh ``run`` requires at least 150 GiB free on /dev/shm before delegation.
* A stopped process resumes the same exact inner pipeline while tmpfs persists.
* Losing tmpfs after durable phase receipts is a hard failure; stale receipts
  are never silently reused with a fresh scratch tree.
* Successful production is accepted only through the inner pipeline's signed
  completion manifest and all nine phase receipts.
* Promotion copies only iteration-3 high/low ``final.safetensors`` files into a
  same-filesystem staging directory, verifies them again, writes a manifest,
  fsyncs everything, and atomically renames the directory into place.
* Existing or symlinked roots are never overwritten.
* ``status-existing`` adopts the explicit active roots read-only and never
  delegates, creates a marker, or requires the production attempt to finish.
* ``promote-existing`` adopts those same roots only after the signed inner
  completion exists; it never delegates or creates/requires an attempt marker.

Static checks (no GPU launch):
  python run_finebio_atomic_phase_wan22_rdpo_tmpfs_pipeline.py --dry-run
  python smoke_wan22_rdpo_tmpfs_pipeline.py
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import fcntl
import hashlib
import json
import os
import stat
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCRIPT = Path(__file__).resolve()
EXAMPLE_ROOT = SCRIPT.parent
REPO_ROOT = SCRIPT.parents[3]
SHELL_LAUNCHER = EXAMPLE_ROOT / SCRIPT.name.replace(".py", ".sh")
DELEGATE_LAUNCHER = (
    EXAMPLE_ROOT / "run_finebio_atomic_phase_wan22_rdpo_production_pipeline.sh"
)
DELEGATE_SCRIPT = (
    EXAMPLE_ROOT / "run_finebio_atomic_phase_wan22_rdpo_production_pipeline.py"
)
RUN_NAME = (
    "finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_"
    "rdpo_paper_schedule_v1_20260804"
)
WRAPPER_RUN_NAME = f"{RUN_NAME}_tmpfs_v1"
TMPFS_ANCHOR = Path("/dev/shm")
DURABLE_ANCHOR = Path("/workspace/yifu")
DEFAULT_TMPFS_ROOT = TMPFS_ANCHOR / WRAPPER_RUN_NAME / "attempt-0001"
DEFAULT_JOB_ROOT = Path("/workspace/yifu/job_logs") / WRAPPER_RUN_NAME
DEFAULT_FINAL_ROOT = REPO_ROOT / "models" / "train" / f"{WRAPPER_RUN_NAME}_final"
ACTIVE_TMPFS_ROOT = (
    TMPFS_ANCHOR / "yifu_wan22_rdpo_paper_schedule_v1_20260804" / "attempt1"
)
ACTIVE_PAIR_ROOT = ACTIVE_TMPFS_ROOT / "pairs"
ACTIVE_TRAIN_ROOT = ACTIVE_TMPFS_ROOT / "train"
ACTIVE_INNER_JOB_ROOT = Path("/workspace/yifu/job_logs") / (
    "finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_"
    "rdpo_paper_schedule_v1_20260804_tmpfs_attempt1"
)
ACTIVE_FINAL_ROOT = (
    REPO_ROOT
    / "models"
    / "train"
    / (
        "finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_"
        "rdpo_paper_schedule_v1_20260804_tmpfs_attempt1_final"
    )
)
MIN_TMPFS_FREE_BYTES = 150 * 1024**3
SOURCE_COMPLETION_NAME = "RDPO_PRODUCTION_COMPLETE.json"
PROMOTION_MANIFEST_NAME = "RDPO_TMPFS_PROMOTION_COMPLETE.json"
ATTEMPT_MARKER_NAME = ".RDPO_TMPFS_ATTEMPT.json"
EXPECTED_PHASES = (
    "iter1_pairs",
    "iter1_train_high",
    "iter1_train_low",
    "iter2_pairs",
    "iter2_train_high",
    "iter2_train_low",
    "iter3_mix",
    "iter3_train_high",
    "iter3_train_low",
)


class IntegrityError(RuntimeError):
    """A path, receipt, completion, or promoted artifact violates the contract."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def lexical_absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path.expanduser())))


def reject_symlink_components(path: Path) -> None:
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        if current.is_symlink():
            raise IntegrityError(f"symlink path component is forbidden: {current}")


def require_beneath(
    path: Path, anchor: Path, *, label: str, minimum_depth: int = 1
) -> Path:
    path = lexical_absolute(path)
    anchor = lexical_absolute(anchor)
    reject_symlink_components(anchor)
    reject_symlink_components(path)
    try:
        relative = path.relative_to(anchor)
    except ValueError as error:
        raise IntegrityError(f"{label} must be beneath {anchor}: {path}") from error
    if len(relative.parts) < minimum_depth:
        raise IntegrityError(f"{label} is too broad: {path}")
    return path


def mount_type(path: Path) -> str:
    resolved = lexical_absolute(path)
    candidates: list[tuple[int, str]] = []
    with Path("/proc/self/mountinfo").open("r", encoding="utf-8") as handle:
        for line in handle:
            before, separator, after = line.rstrip("\n").partition(" - ")
            if not separator:
                continue
            fields = before.split()
            trailing = after.split()
            if len(fields) < 5 or not trailing:
                continue
            mount_point = Path(
                fields[4]
                .replace("\\040", " ")
                .replace("\\011", "\t")
                .replace("\\012", "\n")
                .replace("\\134", "\\")
            )
            try:
                resolved.relative_to(mount_point)
            except ValueError:
                continue
            candidates.append((len(mount_point.parts), trailing[0]))
    if not candidates:
        raise IntegrityError(f"cannot resolve filesystem type for {resolved}")
    return max(candidates)[1]


def validate_roots(
    tmpfs_root: Path, job_root: Path, final_root: Path
) -> tuple[Path, Path, Path]:
    tmpfs_root = require_beneath(
        tmpfs_root, TMPFS_ANCHOR, label="tmpfs run root", minimum_depth=2
    )
    job_root = require_beneath(
        job_root, DURABLE_ANCHOR, label="durable job root", minimum_depth=2
    )
    final_root = require_beneath(
        final_root, DURABLE_ANCHOR, label="durable final root", minimum_depth=2
    )
    if mount_type(TMPFS_ANCHOR) != "tmpfs":
        raise IntegrityError(f"{TMPFS_ANCHOR} is not a tmpfs mount")
    if tmpfs_root.exists():
        root_status = tmpfs_root.lstat()
        if (
            not stat.S_ISDIR(root_status.st_mode)
            or tmpfs_root.is_symlink()
            or root_status.st_dev != TMPFS_ANCHOR.stat().st_dev
            or mount_type(tmpfs_root) != "tmpfs"
        ):
            raise IntegrityError(
                f"tmpfs run root is on the wrong filesystem: {tmpfs_root}"
            )
    for label, path in (("job root", job_root), ("final root", final_root)):
        parent = path if path.exists() else path.parent
        while not parent.exists():
            parent = parent.parent
        if mount_type(parent) in {"tmpfs", "ramfs"}:
            raise IntegrityError(f"{label} is not durable: {path}")
        if parent.stat().st_dev == TMPFS_ANCHOR.stat().st_dev:
            raise IntegrityError(f"{label} shares the tmpfs device: {path}")
    if (
        job_root == final_root
        or job_root in final_root.parents
        or final_root in job_root.parents
    ):
        raise IntegrityError("durable job and final roots must not overlap")
    return tmpfs_root, job_root, final_root


def tmpfs_capacity() -> dict[str, int]:
    stats = os.statvfs(TMPFS_ANCHOR)
    return {
        "available_bytes": int(stats.f_bavail * stats.f_frsize),
        "total_bytes": int(stats.f_blocks * stats.f_frsize),
        "required_free_bytes": MIN_TMPFS_FREE_BYTES,
    }


def require_tmpfs_headroom() -> dict[str, int]:
    capacity = tmpfs_capacity()
    if capacity["available_bytes"] < capacity["required_free_bytes"]:
        raise RuntimeError(
            "insufficient /dev/shm headroom: "
            f"available={capacity['available_bytes']} required="
            f"{capacity['required_free_bytes']}"
        )
    return capacity


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def regular_file_record(path: Path) -> dict[str, Any]:
    path = lexical_absolute(path)
    reject_symlink_components(path)
    try:
        status = path.lstat()
    except FileNotFoundError as error:
        raise IntegrityError(f"missing file: {path}") from error
    if not stat.S_ISREG(status.st_mode) or status.st_size <= 0:
        raise IntegrityError(f"expected nonempty regular file: {path}")
    return {"path": str(path), "bytes": status.st_size, "sha256": sha256_file(path)}


def read_json(path: Path) -> dict[str, Any]:
    regular_file_record(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise IntegrityError(f"expected JSON object: {path}")
    return value


def atomic_write_json(path: Path, value: Any, *, durable: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    reject_symlink_components(path.parent)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        if durable:
            os.fsync(handle.fileno())
    os.replace(temporary, path)
    if durable:
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)


def attempt_paths(tmpfs_root: Path, job_root: Path) -> dict[str, Path]:
    return {
        "scratch": tmpfs_root,
        "pairs": tmpfs_root / "pairs",
        "training": tmpfs_root / "training",
        "job": job_root / "attempt-0001",
    }


def existing_paths(
    tmpfs_root: Path,
    pair_root: Path,
    train_root: Path,
    inner_job_root: Path,
    final_root: Path,
) -> tuple[dict[str, Path], Path]:
    tmpfs_root, inner_job_root, final_root = validate_roots(
        tmpfs_root, inner_job_root, final_root
    )
    pair_root = require_beneath(
        pair_root, tmpfs_root, label="existing pair root", minimum_depth=1
    )
    train_root = require_beneath(
        train_root, tmpfs_root, label="existing training root", minimum_depth=1
    )
    if pair_root.parent != tmpfs_root or train_root.parent != tmpfs_root:
        raise IntegrityError(
            "existing pair/training roots must be direct scratch children"
        )
    if pair_root == train_root:
        raise IntegrityError("existing pair and training roots must differ")
    for label, path in (("pair", pair_root), ("training", train_root)):
        if path.exists():
            status = path.lstat()
            if (
                not stat.S_ISDIR(status.st_mode)
                or path.is_symlink()
                or status.st_dev != tmpfs_root.stat().st_dev
            ):
                raise IntegrityError(
                    f"existing {label} root is not a scratch directory: {path}"
                )
    return {
        "scratch": tmpfs_root,
        "pairs": pair_root,
        "training": train_root,
        "job": inner_job_root,
    }, final_root


def attempt_marker(paths: dict[str, Path], final_root: Path) -> dict[str, Any]:
    payload = {
        "schema": "biolab-wan22-rdpo-tmpfs-attempt",
        "schema_version": 1,
        "run_name": WRAPPER_RUN_NAME,
        "attempt": "attempt-0001",
        "scratch_root": str(paths["scratch"]),
        "pair_output_root": str(paths["pairs"]),
        "train_output_root": str(paths["training"]),
        "inner_job_root": str(paths["job"]),
        "durable_final_root": str(final_root),
    }
    payload["fingerprint"] = canonical_sha256(payload)
    return payload


def ensure_attempt_root(paths: dict[str, Path], final_root: Path) -> None:
    root = paths["scratch"]
    marker_path = root / ATTEMPT_MARKER_NAME
    expected = attempt_marker(paths, final_root)
    if root.exists():
        if not root.is_dir() or root.is_symlink():
            raise IntegrityError(f"unsafe tmpfs attempt root: {root}")
        if not marker_path.is_file():
            raise IntegrityError(f"pre-existing tmpfs root has no marker: {root}")
        if read_json(marker_path) != expected:
            raise IntegrityError(f"tmpfs attempt marker differs: {marker_path}")
    else:
        inner_job = paths["job"]
        stale = inner_job / "receipts"
        if stale.exists() and any(stale.iterdir()):
            raise IntegrityError(
                "tmpfs attempt was lost after durable receipts were written; "
                "refusing to bind stale receipts to fresh scratch"
            )
        root.mkdir(parents=True, mode=0o700)
        if root.stat().st_dev != TMPFS_ANCHOR.stat().st_dev:
            raise IntegrityError(f"tmpfs root is on the wrong filesystem: {root}")
        atomic_write_json(marker_path, expected, durable=False)
    for path in (paths["pairs"], paths["training"]):
        reject_symlink_components(path)
        path.mkdir(parents=True, exist_ok=True)
        status = path.lstat()
        if not stat.S_ISDIR(status.st_mode) or status.st_dev != root.stat().st_dev:
            raise IntegrityError(f"attempt child is not on tmpfs: {path}")


def delegate_environment(
    *, action: str, dry_run: bool, paths: dict[str, Path]
) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(
        {
            "ACTION": action,
            "DRY_RUN": "1" if dry_run else "0",
            "PAIR_OUTPUT_ROOT": str(paths["pairs"]),
            "TRAIN_OUTPUT_ROOT": str(paths["training"]),
            "JOB_ROOT": str(paths["job"]),
            "PYTHON": sys.executable,
            "RDPO_PIPELINE_SCRIPT": str(DELEGATE_SCRIPT),
        }
    )
    return environment


def run_delegate(
    *, action: str, dry_run: bool, paths: dict[str, Path], capture: bool
) -> subprocess.CompletedProcess[str]:
    command = ["bash", str(DELEGATE_LAUNCHER)]
    return subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=delegate_environment(action=action, dry_run=dry_run, paths=paths),
        check=False,
        text=True,
        capture_output=capture,
    )


def validate_lora(path: Path) -> dict[str, Any]:
    try:
        from safetensors import safe_open
        import torch
    except ImportError as error:
        raise RuntimeError(
            "safetensors and torch are required for promotion"
        ) from error
    modules: dict[tuple[str, str], dict[str, Any]] = {}
    dtype_names: set[str] = set()
    with safe_open(path, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        if len(keys) != 800:
            raise IntegrityError(f"invalid LoRA tensor count: {len(keys)}")
        for key in keys:
            has_a = ".lora_A." in key
            has_b = ".lora_B." in key
            if has_a == has_b:
                raise IntegrityError(f"unexpected or ambiguous LoRA tensor: {key}")
            marker = ".lora_A." if has_a else ".lora_B."
            side = "A" if has_a else "B"
            prefix, suffix = key.split(marker, 1)
            identity = (prefix, suffix)
            module = modules.setdefault(identity, {})
            if side in module:
                raise IntegrityError(f"duplicate LoRA-{side} module tensor: {key}")
            tensor = handle.get_tensor(key)
            shape = tuple(tensor.shape)
            if not torch.is_floating_point(tensor):
                raise IntegrityError(f"non-floating LoRA tensor: {key} {tensor.dtype}")
            if tensor.dtype != torch.bfloat16:
                raise IntegrityError(
                    f"LoRA tensor is not bfloat16: {key} {tensor.dtype}"
                )
            if not bool(torch.isfinite(tensor).all().item()):
                raise IntegrityError(f"non-finite LoRA tensor: {key}")
            if side == "A":
                if len(shape) != 2 or shape[0] != 128 or shape[1] <= 0:
                    raise IntegrityError(f"invalid LoRA-A tensor: {key} {shape}")
            else:
                if len(shape) != 2 or shape[1] != 128 or shape[0] <= 0:
                    raise IntegrityError(f"invalid LoRA-B tensor: {key} {shape}")
            dtype_name = str(tensor.dtype).removeprefix("torch.")
            dtype_names.add(dtype_name)
            module[side] = {"shape": shape, "dtype": dtype_name}
    if len(modules) != 400:
        raise IntegrityError(f"invalid LoRA module count: {len(modules)}")
    for identity, sides in modules.items():
        if set(sides) != {"A", "B"}:
            raise IntegrityError(f"unpaired LoRA module {identity}: {sorted(sides)}")
        if sides["A"]["dtype"] != sides["B"]["dtype"]:
            raise IntegrityError(f"LoRA A/B dtype mismatch for module {identity}")
    if len(dtype_names) != 1:
        raise IntegrityError(f"mixed LoRA tensor dtypes: {sorted(dtype_names)}")
    return {
        "tensor_count": len(keys),
        "module_count": len(modules),
        "rank": 128,
        "dtypes": sorted(dtype_names),
        "finite": True,
    }


def validate_source_completion(paths: dict[str, Path]) -> dict[str, Any]:
    completion_path = paths["job"] / SOURCE_COMPLETION_NAME
    completion_record = regular_file_record(completion_path)
    completion = read_json(completion_path)
    if (
        completion.get("schema") != "biolab-wan22-rdpo-production-completion"
        or completion.get("schema_version") != 1
        or completion.get("complete") is not True
        or completion.get("run_name") != RUN_NAME
    ):
        raise IntegrityError("invalid inner production completion manifest")
    fingerprint_payload = dict(completion)
    claimed_fingerprint = fingerprint_payload.pop("completion_fingerprint", None)
    fingerprint_payload.pop("completed_at_utc", None)
    if claimed_fingerprint != canonical_sha256(fingerprint_payload):
        raise IntegrityError("inner production completion fingerprint mismatch")
    roots = completion.get("roots", {})
    expected_roots = {
        "pairs": str(paths["pairs"]),
        "training": str(paths["training"]),
        "jobs": str(paths["job"]),
    }
    if roots != expected_roots:
        raise IntegrityError(f"inner completion roots differ: {roots}")
    phases = completion.get("phases")
    if not isinstance(phases, dict) or set(phases) != set(EXPECTED_PHASES):
        raise IntegrityError("inner completion does not bind exactly nine phases")
    receipt_records: dict[str, dict[str, Any]] = {}
    for phase in EXPECTED_PHASES:
        expected_path = paths["job"] / "receipts" / f"{phase}.json"
        record = regular_file_record(expected_path)
        saved = phases[phase]
        if (
            not isinstance(saved, dict)
            or set(saved)
            != {
                "path",
                "sha256",
                "phase_fingerprint",
                "artifacts",
                "facts",
            }
            or saved.get("path") != str(expected_path)
            or saved.get("sha256") != record["sha256"]
        ):
            raise IntegrityError(f"completion receipt binding differs for {phase}")
        receipt = read_json(expected_path)
        if (
            receipt.get("schema") != "biolab-wan22-rdpo-phase-receipt"
            or receipt.get("schema_version") != 1
            or receipt.get("complete") is not True
            or receipt.get("phase") != phase
            or not isinstance(receipt.get("phase_fingerprint"), str)
            or not isinstance(receipt.get("artifacts"), dict)
            or not isinstance(receipt.get("facts"), dict)
            or receipt.get("phase_fingerprint") != saved.get("phase_fingerprint")
            or receipt.get("artifacts") != saved.get("artifacts")
            or receipt.get("facts") != saved.get("facts")
        ):
            raise IntegrityError(f"invalid phase receipt: {phase}")
        receipt_records[phase] = {
            **record,
            "schema_version": 1,
            "phase_fingerprint": receipt["phase_fingerprint"],
            "artifacts": receipt["artifacts"],
            "facts": receipt["facts"],
        }
    adapters: dict[str, dict[str, Any]] = {}
    saved_adapters = completion.get("final_adapters")
    if not isinstance(saved_adapters, dict) or set(saved_adapters) != {
        "high",
        "low",
    }:
        raise IntegrityError("inner completion final-adapter set differs")
    for noise in ("high", "low"):
        source_path = (
            paths["training"] / f"{noise}_noise" / "iter3" / "final.safetensors"
        )
        record = regular_file_record(source_path)
        saved = saved_adapters[noise]
        if saved != record:
            raise IntegrityError(f"inner final-adapter binding differs for {noise}")
        train_receipt = read_json(
            paths["job"] / "receipts" / f"iter3_train_{noise}.json"
        )
        artifact = train_receipt.get("artifacts", {}).get("final_lora")
        facts = train_receipt.get("facts", {})
        if artifact != record or facts.get("final_lora_sha256") != record["sha256"]:
            raise IntegrityError(f"iteration-3 receipt differs for {noise}")
        lora_facts = validate_lora(source_path)
        adapters[noise] = {**record, **lora_facts}
    if not isinstance(completion.get("source"), dict) or not isinstance(
        completion.get("schedule"), dict
    ):
        raise IntegrityError("inner completion source/schedule is invalid")
    return {
        "completion": {
            **completion_record,
            "completion_fingerprint": claimed_fingerprint,
        },
        "receipts": receipt_records,
        "adapters": adapters,
        "source": completion.get("source"),
        "schedule": completion.get("schedule"),
    }


def file_binding(record: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise IntegrityError(f"invalid file binding: {record!r}")
    path = record.get("path")
    byte_count = record.get("bytes")
    digest = record.get("sha256")
    if (
        not isinstance(path, str)
        or str(lexical_absolute(Path(path))) != path
        or type(byte_count) is not int
        or byte_count <= 0
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise IntegrityError(f"invalid file binding: {record!r}")
    return {"path": path, "bytes": byte_count, "sha256": digest}


def copy_durable(
    source: Path,
    destination: Path,
    *,
    expected_source: dict[str, Any],
) -> dict[str, Any]:
    source = lexical_absolute(source)
    expected = file_binding(expected_source)
    if expected["path"] != str(source):
        raise IntegrityError(f"prevalidated source path differs: {source}")
    reject_symlink_components(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    reject_symlink_components(destination.parent)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        with os.fdopen(os.open(source, flags), "rb", closefd=True) as source_handle:
            opened_status = os.fstat(source_handle.fileno())
            if (
                not stat.S_ISREG(opened_status.st_mode)
                or opened_status.st_size != expected["bytes"]
            ):
                raise IntegrityError(
                    f"opened source differs from prevalidation: {source}"
                )
            digest = hashlib.sha256()
            copied_bytes = 0
            with destination.open("xb") as destination_handle:
                for chunk in iter(
                    lambda: source_handle.read(16 * 1024 * 1024),
                    b"",
                ):
                    digest.update(chunk)
                    copied_bytes += len(chunk)
                    destination_handle.write(chunk)
                destination_handle.flush()
                os.fsync(destination_handle.fileno())
            copied_digest = digest.hexdigest()
        if copied_bytes != expected["bytes"] or copied_digest != expected["sha256"]:
            raise IntegrityError(f"copied source differs from prevalidation: {source}")
        current_status = source.lstat()
        if (
            current_status.st_dev != opened_status.st_dev
            or current_status.st_ino != opened_status.st_ino
        ):
            raise IntegrityError(f"source path was replaced during copy: {source}")
    except BaseException:
        # Preserve the no-overwrite staging tree, including partial copies, as
        # forensic evidence. Nothing in promotion deletes an existing target.
        raise
    destination_record = regular_file_record(destination)
    if (
        destination_record["bytes"] != expected["bytes"]
        or destination_record["sha256"] != expected["sha256"]
    ):
        raise IntegrityError(f"durable copy verification failed: {destination}")
    return destination_record


def publish_directory_noreplace(source: Path, destination: Path) -> None:
    """Atomically publish a directory and fail if any destination exists."""

    source = lexical_absolute(source)
    destination = lexical_absolute(destination)
    reject_symlink_components(source)
    reject_symlink_components(destination.parent)
    if source.parent.stat().st_dev != destination.parent.stat().st_dev:
        raise IntegrityError("promotion staging and final roots differ by filesystem")
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise RuntimeError("renameat2(RENAME_NOREPLACE) is unavailable")
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    result = renameat2(
        -100,
        os.fsencode(source),
        -100,
        os.fsencode(destination),
        1,
    )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number in {errno.EEXIST, errno.ENOTEMPTY}:
        raise IntegrityError(f"final root already exists: {destination}")
    raise OSError(error_number, os.strerror(error_number), str(destination))


def validate_promoted_manifest(
    final_root: Path,
    *,
    paths: dict[str, Path] | None = None,
    expected_source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    final_root = require_beneath(
        final_root,
        DURABLE_ANCHOR,
        label="promoted final root",
        minimum_depth=2,
    )
    if final_root.is_symlink() or not final_root.is_dir():
        raise IntegrityError(f"unsafe promoted final root: {final_root}")
    manifest_path = final_root / PROMOTION_MANIFEST_NAME
    manifest = read_json(manifest_path)
    expected_manifest_keys = {
        "schema",
        "schema_version",
        "complete",
        "run_name",
        "volatile_roots",
        "durable_inner_job_root",
        "durable_final_root",
        "source_completion",
        "source_receipts",
        "source_adapters",
        "promoted_adapters",
        "source",
        "schedule",
        "tmpfs_capacity_at_launch",
        "code",
        "promotion_fingerprint",
        "promoted_at_utc",
    }
    if (
        set(manifest) != expected_manifest_keys
        or manifest.get("schema") != "biolab-wan22-rdpo-tmpfs-promotion"
        or manifest.get("schema_version") != 1
        or manifest.get("complete") is not True
        or manifest.get("run_name") != WRAPPER_RUN_NAME
        or manifest.get("durable_final_root") != str(final_root)
    ):
        raise IntegrityError(f"invalid promotion manifest: {manifest_path}")
    fingerprint_payload = dict(manifest)
    claimed = fingerprint_payload.pop("promotion_fingerprint", None)
    fingerprint_payload.pop("promoted_at_utc", None)
    if claimed != canonical_sha256(fingerprint_payload):
        raise IntegrityError("promotion manifest fingerprint mismatch")
    roots = manifest.get("volatile_roots")
    if not isinstance(roots, dict) or set(roots) != {
        "scratch",
        "pairs",
        "training",
    }:
        raise IntegrityError("promotion manifest has invalid volatile roots")
    scratch = require_beneath(
        Path(roots["scratch"]),
        TMPFS_ANCHOR,
        label="manifest scratch root",
        minimum_depth=2,
    )
    pairs = require_beneath(
        Path(roots["pairs"]),
        scratch,
        label="manifest pair root",
        minimum_depth=1,
    )
    training = require_beneath(
        Path(roots["training"]),
        scratch,
        label="manifest training root",
        minimum_depth=1,
    )
    if pairs.parent != scratch or training.parent != scratch or pairs == training:
        raise IntegrityError("promotion manifest volatile roots are not exact children")
    inner_job = require_beneath(
        Path(manifest.get("durable_inner_job_root", "")),
        DURABLE_ANCHOR,
        label="manifest inner job root",
        minimum_depth=2,
    )
    if paths is not None:
        expected_roots = {
            "scratch": str(paths["scratch"]),
            "pairs": str(paths["pairs"]),
            "training": str(paths["training"]),
        }
        if roots != expected_roots or str(inner_job) != str(paths["job"]):
            raise IntegrityError("promotion manifest roots differ from requested roots")

    source_receipts = manifest.get("source_receipts")
    source_adapters = manifest.get("source_adapters")
    promoted_adapters = manifest.get("promoted_adapters")
    if not isinstance(source_receipts, dict) or set(source_receipts) != set(
        EXPECTED_PHASES
    ):
        raise IntegrityError("promotion manifest receipt set differs")
    if not isinstance(source_adapters, dict) or set(source_adapters) != {
        "high",
        "low",
    }:
        raise IntegrityError("promotion manifest source adapter set differs")
    if not isinstance(promoted_adapters, dict) or set(promoted_adapters) != {
        "high",
        "low",
    }:
        raise IntegrityError("promotion manifest promoted adapter set differs")

    for phase in EXPECTED_PHASES:
        receipt = source_receipts[phase]
        if (
            not isinstance(receipt, dict)
            or set(receipt)
            != {
                "path",
                "bytes",
                "sha256",
                "schema_version",
                "phase_fingerprint",
                "artifacts",
                "facts",
            }
            or receipt.get("schema_version") != 1
            or receipt.get("path") != str(inner_job / "receipts" / f"{phase}.json")
            or not isinstance(receipt.get("phase_fingerprint"), str)
            or not isinstance(receipt.get("artifacts"), dict)
            or not isinstance(receipt.get("facts"), dict)
        ):
            raise IntegrityError(f"invalid promoted receipt binding: {phase}")
        receipt_path = Path(receipt["path"])
        if file_binding(receipt) != regular_file_record(receipt_path):
            raise IntegrityError(f"promoted receipt file differs for {phase}")
        receipt_document = read_json(receipt_path)
        if (
            receipt_document.get("schema") != "biolab-wan22-rdpo-phase-receipt"
            or receipt_document.get("schema_version") != 1
            or receipt_document.get("complete") is not True
            or receipt_document.get("phase") != phase
            or receipt_document.get("phase_fingerprint") != receipt["phase_fingerprint"]
            or receipt_document.get("artifacts") != receipt["artifacts"]
            or receipt_document.get("facts") != receipt["facts"]
        ):
            raise IntegrityError(f"promoted receipt contents differ for {phase}")
    completion_binding = manifest.get("source_completion")
    if (
        not isinstance(completion_binding, dict)
        or set(completion_binding)
        != {"path", "bytes", "sha256", "completion_fingerprint"}
        or completion_binding.get("path") != str(inner_job / SOURCE_COMPLETION_NAME)
        or not isinstance(completion_binding.get("completion_fingerprint"), str)
    ):
        raise IntegrityError("promotion manifest completion binding differs")
    completion_path = Path(completion_binding["path"])
    if file_binding(completion_binding) != regular_file_record(completion_path):
        raise IntegrityError("promoted completion file binding differs")
    completion = read_json(completion_path)
    completion_fingerprint_payload = dict(completion)
    completion_claimed = completion_fingerprint_payload.pop(
        "completion_fingerprint", None
    )
    completion_fingerprint_payload.pop("completed_at_utc", None)
    if (
        completion.get("schema") != "biolab-wan22-rdpo-production-completion"
        or completion.get("schema_version") != 1
        or completion.get("complete") is not True
        or completion.get("run_name") != RUN_NAME
        or completion_claimed != completion_binding["completion_fingerprint"]
        or completion_claimed != canonical_sha256(completion_fingerprint_payload)
    ):
        raise IntegrityError("promoted completion contents differ")
    expected_completion_roots = {
        "pairs": str(pairs),
        "training": str(training),
        "jobs": str(inner_job),
    }
    if completion.get("roots") != expected_completion_roots:
        raise IntegrityError("promoted completion roots differ")
    completion_phases = completion.get("phases")
    if not isinstance(completion_phases, dict) or set(completion_phases) != set(
        EXPECTED_PHASES
    ):
        raise IntegrityError("promoted completion phase set differs")
    for phase in EXPECTED_PHASES:
        receipt = source_receipts[phase]
        expected_saved = {
            field: receipt[field]
            for field in (
                "path",
                "sha256",
                "phase_fingerprint",
                "artifacts",
                "facts",
            )
        }
        if completion_phases[phase] != expected_saved:
            raise IntegrityError(f"completion/receipt rebinding differs for {phase}")
    if not isinstance(manifest.get("source"), dict) or not isinstance(
        manifest.get("schedule"), dict
    ):
        raise IntegrityError("promotion manifest source/schedule is invalid")
    if (
        completion.get("source") != manifest["source"]
        or completion.get("schedule") != manifest["schedule"]
    ):
        raise IntegrityError("completion source/schedule rebinding differs")
    completion_adapters = completion.get("final_adapters")
    if not isinstance(completion_adapters, dict) or set(completion_adapters) != {
        "high",
        "low",
    }:
        raise IntegrityError("promoted completion adapter set differs")

    for noise in ("high", "low"):
        path = final_root / f"{noise}_noise" / "final.safetensors"
        record = regular_file_record(path)
        lora_facts = validate_lora(path)
        actual_promoted = {**record, **lora_facts}
        if promoted_adapters[noise] != actual_promoted:
            raise IntegrityError(f"promoted adapter binding differs for {noise}")
        source_adapter = source_adapters[noise]
        expected_adapter_keys = {
            "path",
            "bytes",
            "sha256",
            "tensor_count",
            "module_count",
            "rank",
            "dtypes",
            "finite",
        }
        if not isinstance(source_adapter, dict) or set(source_adapter) != (
            expected_adapter_keys
        ):
            raise IntegrityError(f"invalid source adapter binding for {noise}")
        if (
            not isinstance(promoted_adapters[noise], dict)
            or set(promoted_adapters[noise]) != expected_adapter_keys
        ):
            raise IntegrityError(f"invalid promoted adapter binding for {noise}")
        file_binding(source_adapter)
        expected_source_path = (
            training / f"{noise}_noise" / "iter3" / "final.safetensors"
        )
        if source_adapter.get("path") != str(expected_source_path):
            raise IntegrityError(f"source adapter path differs for {noise}")
        if file_binding(source_adapter) != completion_adapters[noise]:
            raise IntegrityError(
                f"completion/source adapter rebinding differs for {noise}"
            )
        train_receipt = source_receipts[f"iter3_train_{noise}"]
        if (
            train_receipt["artifacts"].get("final_lora") != completion_adapters[noise]
            or train_receipt["facts"].get("final_lora_sha256")
            != completion_adapters[noise]["sha256"]
        ):
            raise IntegrityError(
                f"iteration-3 receipt/source adapter rebinding differs for {noise}"
            )
        for field in (
            "bytes",
            "sha256",
            "tensor_count",
            "module_count",
            "rank",
            "dtypes",
            "finite",
        ):
            if source_adapter.get(field) != actual_promoted.get(field):
                raise IntegrityError(
                    f"source/promoted adapter {field} differs for {noise}"
                )

    if expected_source is not None:
        expected_fields = {
            "source_completion": expected_source["completion"],
            "source_receipts": expected_source["receipts"],
            "source_adapters": expected_source["adapters"],
            "source": expected_source["source"],
            "schedule": expected_source["schedule"],
        }
        for field, expected_value in expected_fields.items():
            if manifest.get(field) != expected_value:
                raise IntegrityError(f"promotion manifest {field} source differs")
    return manifest


def promote(
    paths: dict[str, Path],
    final_root: Path,
    capacity: dict[str, int],
    *,
    prevalidated_source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source = prevalidated_source or validate_source_completion(paths)
    if final_root.exists():
        if final_root.is_symlink() or not final_root.is_dir():
            raise IntegrityError(f"unsafe existing final root: {final_root}")
        return validate_promoted_manifest(
            final_root,
            paths=paths,
            expected_source=source,
        )
    parent = final_root.parent
    parent.mkdir(parents=True, exist_ok=True)
    reject_symlink_components(parent)
    stage = parent / f".{final_root.name}.incomplete-{uuid.uuid4().hex}"
    stage.mkdir(mode=0o700)
    try:
        promoted: dict[str, dict[str, Any]] = {}
        for noise in ("high", "low"):
            source_path = Path(source["adapters"][noise]["path"])
            destination = stage / f"{noise}_noise" / "final.safetensors"
            staged_record = copy_durable(
                source_path,
                destination,
                expected_source=source["adapters"][noise],
            )
            lora_facts = validate_lora(destination)
            promoted[noise] = {
                **staged_record,
                "path": str(final_root / f"{noise}_noise" / "final.safetensors"),
                **lora_facts,
            }
            noise_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(noise_fd)
            finally:
                os.close(noise_fd)
        revalidated_source = validate_source_completion(paths)
        if revalidated_source != source:
            raise IntegrityError("source changed after prevalidation during promotion")
        payload = {
            "schema": "biolab-wan22-rdpo-tmpfs-promotion",
            "schema_version": 1,
            "complete": True,
            "run_name": WRAPPER_RUN_NAME,
            "volatile_roots": {
                "scratch": str(paths["scratch"]),
                "pairs": str(paths["pairs"]),
                "training": str(paths["training"]),
            },
            "durable_inner_job_root": str(paths["job"]),
            "durable_final_root": str(final_root),
            "source_completion": source["completion"],
            "source_receipts": source["receipts"],
            "source_adapters": source["adapters"],
            "promoted_adapters": promoted,
            "source": source["source"],
            "schedule": source["schedule"],
            "tmpfs_capacity_at_launch": capacity,
            "code": {
                SCRIPT.name: regular_file_record(SCRIPT),
                SHELL_LAUNCHER.name: regular_file_record(SHELL_LAUNCHER),
                DELEGATE_LAUNCHER.name: regular_file_record(DELEGATE_LAUNCHER),
                DELEGATE_SCRIPT.name: regular_file_record(DELEGATE_SCRIPT),
            },
        }
        payload["promotion_fingerprint"] = canonical_sha256(payload)
        result = {**payload, "promoted_at_utc": utc_now()}
        atomic_write_json(stage / PROMOTION_MANIFEST_NAME, result, durable=True)
        directory_fd = os.open(stage, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        publish_directory_noreplace(stage, final_root)
        parent_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
        return validate_promoted_manifest(
            final_root,
            paths=paths,
            expected_source=revalidated_source,
        )
    except BaseException:
        # Leave every staging directory as forensic/recovery evidence, even if
        # failure happened before the first copy. Promotion never deletes.
        raise


def promotion_status(
    final_root: Path,
    *,
    paths: dict[str, Path] | None = None,
    expected_source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not final_root.exists() and not final_root.is_symlink():
        return {"status": "not_promoted", "root": str(final_root)}
    try:
        manifest = validate_promoted_manifest(
            final_root,
            paths=paths,
            expected_source=expected_source,
        )
    except Exception as error:
        return {
            "status": "invalid",
            "root": str(final_root),
            "error": f"{type(error).__name__}: {error}",
        }
    return {
        "status": "complete",
        "root": str(final_root),
        "promotion_fingerprint": manifest["promotion_fingerprint"],
    }


def path_presence(path: Path) -> dict[str, Any]:
    try:
        status = path.lstat()
    except FileNotFoundError:
        return {"path": str(path), "exists": False, "kind": "missing"}
    if stat.S_ISLNK(status.st_mode):
        kind = "symlink"
    elif stat.S_ISDIR(status.st_mode):
        kind = "directory"
    elif stat.S_ISREG(status.st_mode):
        kind = "file"
    else:
        kind = "other"
    return {"path": str(path), "exists": True, "kind": kind}


def existing_pipeline_status(
    paths: dict[str, Path], final_root: Path
) -> dict[str, Any]:
    """Inspect an adopted attempt without creating, locking, or delegating."""

    status_path = paths["job"] / "PIPELINE_STATUS.json"
    status_document: dict[str, Any] | None = None
    status_error: str | None = None
    if status_path.exists() or status_path.is_symlink():
        try:
            candidate = read_json(status_path)
            if (
                candidate.get("schema") != "biolab-wan22-rdpo-pipeline-status"
                or candidate.get("schema_version") != 1
                or not isinstance(candidate.get("state"), str)
            ):
                raise IntegrityError("invalid pipeline status schema")
            status_document = candidate
        except Exception as error:
            status_error = f"{type(error).__name__}: {error}"

    receipt_status: dict[str, dict[str, Any]] = {}
    completed_phases: list[str] = []
    for phase in EXPECTED_PHASES:
        path = paths["job"] / "receipts" / f"{phase}.json"
        if not path.exists() and not path.is_symlink():
            receipt_status[phase] = {"status": "missing", "path": str(path)}
            continue
        try:
            receipt = read_json(path)
            if (
                receipt.get("schema") != "biolab-wan22-rdpo-phase-receipt"
                or receipt.get("schema_version") != 1
                or receipt.get("complete") is not True
                or receipt.get("phase") != phase
            ):
                raise IntegrityError("invalid receipt schema")
            record = regular_file_record(path)
            receipt_status[phase] = {
                "status": "complete",
                "path": str(path),
                "sha256": record["sha256"],
                "phase_fingerprint": receipt.get("phase_fingerprint"),
            }
            completed_phases.append(phase)
        except Exception as error:
            receipt_status[phase] = {
                "status": "invalid",
                "path": str(path),
                "error": f"{type(error).__name__}: {error}",
            }

    completion_path = paths["job"] / SOURCE_COMPLETION_NAME
    if completion_path.exists() or completion_path.is_symlink():
        try:
            source = validate_source_completion(paths)
            completion_status: dict[str, Any] = {
                "status": "complete",
                "path": str(completion_path),
                "completion_fingerprint": source["completion"][
                    "completion_fingerprint"
                ],
            }
        except Exception as error:
            completion_status = {
                "status": "invalid",
                "path": str(completion_path),
                "error": f"{type(error).__name__}: {error}",
            }
    else:
        completion_status = {
            "status": "not_complete",
            "path": str(completion_path),
        }

    state = (
        status_document.get("state")
        if status_document is not None
        else ("INVALID_STATUS" if status_error else "UNKNOWN")
    )
    phase = status_document.get("phase") if status_document is not None else None
    return {
        "schema": "biolab-wan22-rdpo-tmpfs-existing-status",
        "schema_version": 1,
        "action": "status-existing",
        "writes_performed": False,
        "roots": {key: path_presence(value) for key, value in paths.items()},
        "durable_final_root": path_presence(final_root),
        "attempt_marker": {
            **path_presence(paths["scratch"] / ATTEMPT_MARKER_NAME),
            "required": False,
        },
        "pipeline": {
            "state": state,
            "phase": phase,
            "status_path": str(status_path),
            "status_document": status_document,
            "status_error": status_error,
            "completion": completion_status,
            "progress": {
                "completed_phases": completed_phases,
                "completed_count": len(completed_phases),
                "total_phases": len(EXPECTED_PHASES),
                "receipts": receipt_status,
            },
        },
        "promotion": promotion_status(final_root, paths=paths),
        "tmpfs_capacity": tmpfs_capacity(),
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Run and durably promote the Wan2.2 RDPO pipeline via /dev/shm.",
    )
    result.add_argument(
        "--action",
        choices=(
            "run",
            "status",
            "provenance",
            "status-existing",
            "promote-existing",
        ),
        default="run",
    )
    result.add_argument("--dry-run", action="store_true")
    result.add_argument("--tmpfs-run-root", type=Path)
    result.add_argument("--pair-output-root", type=Path)
    result.add_argument("--train-output-root", type=Path)
    result.add_argument("--job-root", type=Path)
    result.add_argument("--final-root", type=Path)
    return result


def main() -> None:
    args = parser().parse_args()
    existing_action = args.action in {"status-existing", "promote-existing"}
    tmpfs_argument = args.tmpfs_run_root or (
        ACTIVE_TMPFS_ROOT if existing_action else DEFAULT_TMPFS_ROOT
    )
    job_argument = args.job_root or (
        ACTIVE_INNER_JOB_ROOT if existing_action else DEFAULT_JOB_ROOT
    )
    final_argument = args.final_root or (
        ACTIVE_FINAL_ROOT if existing_action else DEFAULT_FINAL_ROOT
    )
    if existing_action:
        paths, final_root = existing_paths(
            tmpfs_argument,
            args.pair_output_root or ACTIVE_PAIR_ROOT,
            args.train_output_root or ACTIVE_TRAIN_ROOT,
            job_argument,
            final_argument,
        )
        tmpfs_root = paths["scratch"]
        if args.action == "status-existing":
            report = existing_pipeline_status(paths, final_root)
            report["dry_run"] = args.dry_run
            print(json.dumps(report, indent=2, sort_keys=True))
            return

        source = validate_source_completion(paths)
        capacity = tmpfs_capacity()
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "schema": "biolab-wan22-rdpo-tmpfs-existing-promotion-plan",
                        "schema_version": 1,
                        "action": "promote-existing",
                        "writes_performed": False,
                        "roots": {key: str(value) for key, value in paths.items()},
                        "durable_final_root": str(final_root),
                        "source_completion": source["completion"],
                        "source_adapters": source["adapters"],
                        "attempt_marker_required": False,
                        "delegate_invoked": False,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return
        manifest = promote(
            paths,
            final_root,
            capacity,
            prevalidated_source=source,
        )
        print(
            json.dumps(
                {
                    "promotion": "complete",
                    "root": str(final_root),
                    "manifest": str(final_root / PROMOTION_MANIFEST_NAME),
                    "promotion_fingerprint": manifest["promotion_fingerprint"],
                    "attempt_marker_required": False,
                    "delegate_invoked": False,
                },
                indent=2,
            )
        )
        return

    tmpfs_root, job_root, final_root = validate_roots(
        tmpfs_argument, job_argument, final_argument
    )
    paths = attempt_paths(tmpfs_root, job_root)
    capacity = tmpfs_capacity()

    if args.dry_run:
        require_tmpfs_headroom()
        delegated = run_delegate(
            action=args.action, dry_run=True, paths=paths, capture=True
        )
        if delegated.returncode:
            sys.stderr.write(delegated.stderr)
            raise SystemExit(delegated.returncode)
        delegate_plan = json.loads(delegated.stdout)
        print(
            json.dumps(
                {
                    "schema": "biolab-wan22-rdpo-tmpfs-dry-run",
                    "schema_version": 1,
                    "action": args.action,
                    "writes_performed": False,
                    "tmpfs_capacity": capacity,
                    "roots": {key: str(value) for key, value in paths.items()},
                    "durable_final_root": str(final_root),
                    "delegate": delegate_plan,
                    "promotion_sources": {
                        noise: str(
                            paths["training"]
                            / f"{noise}_noise"
                            / "iter3"
                            / "final.safetensors"
                        )
                        for noise in ("high", "low")
                    },
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if args.action == "status":
        promoted = promotion_status(final_root, paths=paths)
        if promoted["status"] == "complete":
            print(
                json.dumps(
                    {"promotion": promoted, "scratch_exists": tmpfs_root.exists()},
                    indent=2,
                )
            )
            return
        if not (paths["job"] / "MODEL_PROVENANCE_MANIFEST.json").is_file():
            print(
                json.dumps(
                    {
                        "promotion": promoted,
                        "pipeline": {"status": "not_started"},
                        "scratch_exists": tmpfs_root.exists(),
                        "tmpfs_capacity": capacity,
                    },
                    indent=2,
                )
            )
            return
        delegated = run_delegate(
            action="status", dry_run=False, paths=paths, capture=True
        )
        if delegated.returncode:
            sys.stderr.write(delegated.stderr)
            raise SystemExit(delegated.returncode)
        print(
            json.dumps(
                {
                    "promotion": promoted,
                    "pipeline": json.loads(delegated.stdout),
                    "scratch_exists": tmpfs_root.exists(),
                    "tmpfs_capacity": capacity,
                },
                indent=2,
            )
        )
        return

    job_root.mkdir(parents=True, exist_ok=True)
    reject_symlink_components(job_root)
    lock_path = job_root / ".tmpfs_wrapper.lock"
    with lock_path.open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another wrapper holds {lock_path}") from error
        if args.action == "provenance":
            delegated = run_delegate(
                action="provenance", dry_run=False, paths=paths, capture=False
            )
            raise SystemExit(delegated.returncode)

        promoted = promotion_status(final_root, paths=paths)
        if promoted["status"] == "complete":
            print(
                json.dumps(
                    {"promotion": promoted, "disposition": "already_complete"}, indent=2
                )
            )
            return
        if promoted["status"] == "invalid":
            raise IntegrityError(f"existing promotion is invalid: {promoted}")
        capacity = tmpfs_capacity() if tmpfs_root.exists() else require_tmpfs_headroom()
        ensure_attempt_root(paths, final_root)
        source_completion = paths["job"] / SOURCE_COMPLETION_NAME
        if source_completion.is_file():
            manifest = promote(paths, final_root, capacity)
        else:
            delegated = run_delegate(
                action="run", dry_run=False, paths=paths, capture=False
            )
            if delegated.returncode:
                raise SystemExit(delegated.returncode)
            manifest = promote(paths, final_root, capacity)
        print(
            json.dumps(
                {
                    "promotion": "complete",
                    "root": str(final_root),
                    "manifest": str(final_root / PROMOTION_MANIFEST_NAME),
                    "promotion_fingerprint": manifest["promotion_fingerprint"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
