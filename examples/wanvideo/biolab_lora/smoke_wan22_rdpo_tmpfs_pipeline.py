#!/usr/bin/env python3
"""Isolated static and adversarial checks for the additive RDPO tmpfs wrapper."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable


SCRIPT = Path(__file__).resolve()
EXAMPLE_ROOT = SCRIPT.parent
WRAPPER = EXAMPLE_ROOT / "run_finebio_atomic_phase_wan22_rdpo_tmpfs_pipeline.py"
SHELL_WRAPPER = WRAPPER.with_suffix(".sh")


def load_wrapper():
    specification = importlib.util.spec_from_file_location(
        "rdpo_tmpfs_wrapper", WRAPPER
    )
    if specification is None or specification.loader is None:
        raise RuntimeError(f"cannot import {WRAPPER}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def snapshot(path: Path) -> tuple[int, int, int] | None:
    try:
        status = path.lstat()
    except FileNotFoundError:
        return None
    return status.st_mode, status.st_size, status.st_mtime_ns


def expect_integrity_error(
    wrapper: Any,
    operation: Callable[[], Any],
    label: str,
    checks: list[str],
) -> None:
    try:
        operation()
    except wrapper.IntegrityError:
        checks.append(label)
    else:
        raise AssertionError(f"integrity failure was not detected: {label}")


def lora_tensors(*, fault: str | None = None, value: float = 1.0):
    import torch

    tensors: dict[str, Any] = {}
    for index in range(400):
        prefix = f"transformer.blocks.{index}.attn.to_q"
        tensors[f"{prefix}.lora_A.default.weight"] = torch.full(
            (128, 1), value, dtype=torch.bfloat16
        )
        tensors[f"{prefix}.lora_B.default.weight"] = torch.full(
            (1, 128), value, dtype=torch.bfloat16
        )
    first_a = "transformer.blocks.0.attn.to_q.lora_A.default.weight"
    if fault == "nonfloat":
        tensors[first_a] = torch.ones((128, 1), dtype=torch.int32)
    elif fault == "float32":
        tensors[first_a] = torch.ones((128, 1), dtype=torch.float32)
    elif fault == "nan":
        tensors[first_a][0, 0] = float("nan")
    elif fault == "rank":
        tensors[first_a] = torch.ones((127, 1), dtype=torch.bfloat16)
    elif fault == "mispaired":
        old_b = "transformer.blocks.399.attn.to_q.lora_B.default.weight"
        new_b = "transformer.blocks.400.attn.to_q.lora_B.default.weight"
        tensors[new_b] = tensors.pop(old_b)
    elif fault is not None:
        raise ValueError(fault)
    return tensors


def write_lora(path: Path, *, fault: str | None = None, value: float = 1.0) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(lora_tensors(fault=fault, value=value), path)


def completion_with_fingerprint(
    wrapper: Any, document: dict[str, Any]
) -> dict[str, Any]:
    payload = copy.deepcopy(document)
    completed_at = payload.pop("completed_at_utc", "2026-08-04T00:00:00Z")
    payload.pop("completion_fingerprint", None)
    payload["completion_fingerprint"] = wrapper.canonical_sha256(payload)
    payload["completed_at_utc"] = completed_at
    return payload


def promotion_with_fingerprint(
    wrapper: Any, document: dict[str, Any]
) -> dict[str, Any]:
    payload = copy.deepcopy(document)
    promoted_at = payload.pop("promoted_at_utc", "2026-08-04T00:00:00Z")
    payload.pop("promotion_fingerprint", None)
    payload["promotion_fingerprint"] = wrapper.canonical_sha256(payload)
    payload["promoted_at_utc"] = promoted_at
    return payload


def build_complete_fixture(
    wrapper: Any, scratch_parent: Path, durable_parent: Path
) -> tuple[dict[str, Path], Path, dict[str, Any], dict[str, dict[str, Any]]]:
    scratch = scratch_parent / "attempt"
    pairs = scratch / "pairs"
    training = scratch / "train"
    job = durable_parent / "job"
    final_root = durable_parent / "promoted"
    pairs.mkdir(parents=True)
    training.mkdir()
    (job / "receipts").mkdir(parents=True)

    adapter_records: dict[str, dict[str, Any]] = {}
    for noise in ("high", "low"):
        path = training / f"{noise}_noise" / "iter3" / "final.safetensors"
        write_lora(path)
        adapter_records[noise] = wrapper.regular_file_record(path)

    phases: dict[str, dict[str, Any]] = {}
    receipt_documents: dict[str, dict[str, Any]] = {}
    for phase in wrapper.EXPECTED_PHASES:
        if phase == "iter3_train_high":
            artifacts = {"final_lora": adapter_records["high"]}
            facts = {"final_lora_sha256": adapter_records["high"]["sha256"]}
        elif phase == "iter3_train_low":
            artifacts = {"final_lora": adapter_records["low"]}
            facts = {"final_lora_sha256": adapter_records["low"]["sha256"]}
        else:
            artifacts = {}
            facts = {}
        phase_fingerprint = wrapper.canonical_sha256({"fixture": True, "phase": phase})
        receipt = {
            "schema": "biolab-wan22-rdpo-phase-receipt",
            "schema_version": 1,
            "complete": True,
            "phase": phase,
            "phase_fingerprint": phase_fingerprint,
            "artifacts": artifacts,
            "facts": facts,
        }
        path = job / "receipts" / f"{phase}.json"
        wrapper.atomic_write_json(path, receipt, durable=False)
        record = wrapper.regular_file_record(path)
        phases[phase] = {
            "path": str(path),
            "sha256": record["sha256"],
            "phase_fingerprint": phase_fingerprint,
            "artifacts": artifacts,
            "facts": facts,
        }
        receipt_documents[phase] = receipt

    completion = completion_with_fingerprint(
        wrapper,
        {
            "schema": "biolab-wan22-rdpo-production-completion",
            "schema_version": 1,
            "complete": True,
            "paper": "https://arxiv.org/abs/2506.18655",
            "run_name": wrapper.RUN_NAME,
            "roots": {
                "pairs": str(pairs),
                "training": str(training),
                "jobs": str(job),
            },
            "phases": phases,
            "final_adapters": adapter_records,
            "source": {"fixture": "step-2-curriculum-s3"},
            "schedule": {"rank": 128, "iterations": 3},
            "completed_at_utc": "2026-08-04T00:00:00Z",
        },
    )
    wrapper.atomic_write_json(
        job / wrapper.SOURCE_COMPLETION_NAME, completion, durable=False
    )
    paths, validated_final = wrapper.existing_paths(
        scratch, pairs, training, job, final_root
    )
    return paths, validated_final, completion, receipt_documents


def test_lora_validation(wrapper: Any, root: Path, checks: list[str]) -> None:
    valid = root / "valid.safetensors"
    write_lora(valid)
    facts = wrapper.validate_lora(valid)
    assert facts == {
        "tensor_count": 800,
        "module_count": 400,
        "rank": 128,
        "dtypes": ["bfloat16"],
        "finite": True,
    }
    checks.append("exact BF16 rank-128 800-tensor/400-module LoRA acceptance")
    for fault, label in (
        ("nonfloat", "non-floating LoRA rejection"),
        ("float32", "non-BF16 floating LoRA rejection"),
        ("nan", "non-finite LoRA rejection"),
        ("rank", "non-rank-128 LoRA rejection"),
        ("mispaired", "non-exact A/B module-pair rejection"),
    ):
        path = root / f"{fault}.safetensors"
        write_lora(path, fault=fault)
        expect_integrity_error(
            wrapper,
            lambda path=path: wrapper.validate_lora(path),
            label,
            checks,
        )


def test_existing_symlink_rejection(
    wrapper: Any,
    scratch_parent: Path,
    durable_parent: Path,
    checks: list[str],
) -> None:
    scratch = scratch_parent / "symlink-safety"
    scratch.mkdir()
    redirect = durable_parent / "redirect-target"
    redirect.mkdir()
    pair_root = scratch / "pairs"
    pair_root.symlink_to(redirect, target_is_directory=True)
    expect_integrity_error(
        wrapper,
        lambda: wrapper.existing_paths(
            scratch,
            pair_root,
            scratch / "train",
            durable_parent / "symlink-job",
            durable_parent / "symlink-final",
        ),
        "existing scratch-child symlink rejection",
        checks,
    )


def test_receipt_version(
    wrapper: Any,
    paths: dict[str, Path],
    original_completion: dict[str, Any],
    original_receipts: dict[str, dict[str, Any]],
    checks: list[str],
) -> None:
    phase = wrapper.EXPECTED_PHASES[0]
    receipt_path = paths["job"] / "receipts" / f"{phase}.json"
    completion_path = paths["job"] / wrapper.SOURCE_COMPLETION_NAME

    for label, field, value in (
        (
            "receipt schema-version rejection despite coherent outer hashes",
            "schema_version",
            2,
        ),
        (
            "non-string receipt fingerprint rejected before staging",
            "phase_fingerprint",
            17,
        ),
        (
            "non-object receipt artifacts rejected before staging",
            "artifacts",
            [],
        ),
        (
            "non-object receipt facts rejected before staging",
            "facts",
            [],
        ),
    ):
        tampered_receipt = copy.deepcopy(original_receipts[phase])
        tampered_receipt[field] = value
        wrapper.atomic_write_json(receipt_path, tampered_receipt, durable=False)
        receipt_record = wrapper.regular_file_record(receipt_path)
        tampered_completion = copy.deepcopy(original_completion)
        saved = tampered_completion["phases"][phase]
        saved["sha256"] = receipt_record["sha256"]
        for receipt_field in ("phase_fingerprint", "artifacts", "facts"):
            saved[receipt_field] = tampered_receipt[receipt_field]
        tampered_completion = completion_with_fingerprint(wrapper, tampered_completion)
        wrapper.atomic_write_json(completion_path, tampered_completion, durable=False)
        expect_integrity_error(
            wrapper,
            lambda: wrapper.validate_source_completion(paths),
            label,
            checks,
        )
        wrapper.atomic_write_json(receipt_path, original_receipts[phase], durable=False)
        wrapper.atomic_write_json(completion_path, original_completion, durable=False)
    wrapper.validate_source_completion(paths)


def test_manifest_rebinding(
    wrapper: Any,
    paths: dict[str, Path],
    final_root: Path,
    original: dict[str, Any],
    checks: list[str],
) -> None:
    manifest_path = final_root / wrapper.PROMOTION_MANIFEST_NAME

    def tamper(label: str, mutation: Callable[[dict[str, Any]], None]) -> None:
        candidate = copy.deepcopy(original)
        mutation(candidate)
        candidate = promotion_with_fingerprint(wrapper, candidate)
        wrapper.atomic_write_json(manifest_path, candidate, durable=False)
        expect_integrity_error(
            wrapper,
            lambda: wrapper.validate_promoted_manifest(final_root),
            label,
            checks,
        )
        wrapper.atomic_write_json(manifest_path, original, durable=False)

    tamper(
        "promoted run-name rebinding",
        lambda value: value.__setitem__("run_name", "wrong-run"),
    )
    tamper(
        "promoted root rebinding",
        lambda value: value["volatile_roots"].__setitem__(
            "pairs", str(paths["scratch"] / "other-pairs")
        ),
    )
    tamper(
        "promoted source rebinding",
        lambda value: value["schedule"].__setitem__("rank", 64),
    )
    tamper(
        "promoted receipt rebinding",
        lambda value: value["source_receipts"]["iter1_pairs"].__setitem__(
            "facts", {"tampered": True}
        ),
    )
    tamper(
        "promoted source-adapter rebinding",
        lambda value: value["source_adapters"]["high"].__setitem__("sha256", "0" * 64),
    )
    tamper(
        "promoted final-adapter rebinding",
        lambda value: value["promoted_adapters"]["low"].__setitem__("sha256", "f" * 64),
    )

    phase = "iter3_train_high"
    receipt_path = Path(original["source_receipts"][phase]["path"])
    completion_path = Path(original["source_completion"]["path"])
    original_receipt = wrapper.read_json(receipt_path)
    original_completion = wrapper.read_json(completion_path)
    fake_adapter = wrapper.file_binding(original["source_adapters"]["low"])
    coherent_receipt = copy.deepcopy(original_receipt)
    coherent_receipt["artifacts"]["final_lora"] = fake_adapter
    coherent_receipt["facts"]["final_lora_sha256"] = fake_adapter["sha256"]
    wrapper.atomic_write_json(receipt_path, coherent_receipt, durable=False)
    receipt_record = wrapper.regular_file_record(receipt_path)
    coherent_completion = copy.deepcopy(original_completion)
    coherent_completion["phases"][phase] = {
        "path": str(receipt_path),
        "sha256": receipt_record["sha256"],
        "phase_fingerprint": coherent_receipt["phase_fingerprint"],
        "artifacts": coherent_receipt["artifacts"],
        "facts": coherent_receipt["facts"],
    }
    coherent_completion = completion_with_fingerprint(wrapper, coherent_completion)
    wrapper.atomic_write_json(completion_path, coherent_completion, durable=False)
    coherent_manifest = copy.deepcopy(original)
    coherent_manifest["source_receipts"][phase] = {
        **receipt_record,
        "schema_version": 1,
        "phase_fingerprint": coherent_receipt["phase_fingerprint"],
        "artifacts": coherent_receipt["artifacts"],
        "facts": coherent_receipt["facts"],
    }
    coherent_manifest["source_completion"] = {
        **wrapper.regular_file_record(completion_path),
        "completion_fingerprint": coherent_completion["completion_fingerprint"],
    }
    coherent_manifest = promotion_with_fingerprint(wrapper, coherent_manifest)
    wrapper.atomic_write_json(manifest_path, coherent_manifest, durable=False)
    expect_integrity_error(
        wrapper,
        lambda: wrapper.validate_promoted_manifest(final_root),
        "coherently rehashed iter3 receipt/source-adapter cross-link rejection",
        checks,
    )
    wrapper.atomic_write_json(receipt_path, original_receipt, durable=False)
    wrapper.atomic_write_json(completion_path, original_completion, durable=False)
    wrapper.atomic_write_json(manifest_path, original, durable=False)
    wrapper.validate_promoted_manifest(final_root)


def test_source_swap(
    wrapper: Any,
    paths: dict[str, Path],
    durable_parent: Path,
    source: dict[str, Any],
    checks: list[str],
) -> None:
    replacement = paths["scratch"] / "replacement-high.safetensors"
    write_lora(replacement, value=2.0)
    source_high = Path(source["adapters"]["high"]["path"])
    final_root = durable_parent / "source-swap-final"
    original_copy = wrapper.copy_durable
    calls = 0

    def swapping_copy(
        source_path: Path,
        destination: Path,
        *,
        expected_source: dict[str, Any],
    ) -> dict[str, Any]:
        nonlocal calls
        result = original_copy(
            source_path, destination, expected_source=expected_source
        )
        calls += 1
        if calls == 1:
            os.replace(replacement, source_high)
        return result

    wrapper.copy_durable = swapping_copy
    try:
        expect_integrity_error(
            wrapper,
            lambda: wrapper.promote(
                paths,
                final_root,
                wrapper.tmpfs_capacity(),
                prevalidated_source=source,
            ),
            "source-swap rejection after prevalidated copies",
            checks,
        )
    finally:
        wrapper.copy_durable = original_copy
    assert not final_root.exists()
    stages = list(durable_parent.glob(f".{final_root.name}.incomplete-*"))
    assert stages and any(stage.iterdir() for stage in stages)
    checks.append("source-swap failure retained forensic staging")


def test_noreplace(wrapper: Any, durable_parent: Path, checks: list[str]) -> None:
    stage = durable_parent / "noreplace-stage"
    destination = durable_parent / "noreplace-final"
    stage.mkdir()
    destination.mkdir()
    (stage / "new").write_bytes(b"new")
    assert not any(destination.iterdir())
    expect_integrity_error(
        wrapper,
        lambda: wrapper.publish_directory_noreplace(stage, destination),
        "atomic no-replace publication",
        checks,
    )
    assert stage.is_dir() and destination.is_dir() and not any(destination.iterdir())
    checks.append("no-replace failure preserved source and empty destination")


def test_existing_status(
    wrapper: Any,
    scratch_parent: Path,
    durable_parent: Path,
    checks: list[str],
) -> None:
    scratch = scratch_parent / "live-incomplete"
    pairs = scratch / "pairs"
    training = scratch / "train"
    job = durable_parent / "live-incomplete-job"
    final_root = durable_parent / "live-incomplete-final"
    pairs.mkdir(parents=True)
    job.mkdir()
    status_path = job / "PIPELINE_STATUS.json"
    wrapper.atomic_write_json(
        status_path,
        {
            "schema": "biolab-wan22-rdpo-pipeline-status",
            "schema_version": 1,
            "state": "RUNNING",
            "phase": "iter1_pairs",
            "pid": os.getpid(),
        },
        durable=False,
    )
    paths, final_root = wrapper.existing_paths(
        scratch, pairs, training, job, final_root
    )
    marker = scratch / wrapper.ATTEMPT_MARKER_NAME
    before = {path: snapshot(path) for path in (scratch, pairs, job, status_path)}
    original_delegate = wrapper.run_delegate
    original_marker = wrapper.ensure_attempt_root

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("existing status delegated or managed an attempt marker")

    wrapper.run_delegate = forbidden
    wrapper.ensure_attempt_root = forbidden
    try:
        report = wrapper.existing_pipeline_status(paths, final_root)
    finally:
        wrapper.run_delegate = original_delegate
        wrapper.ensure_attempt_root = original_marker
    assert report["pipeline"]["state"] == "RUNNING"
    assert report["pipeline"]["phase"] == "iter1_pairs"
    assert report["pipeline"]["completion"]["status"] == "not_complete"
    assert report["pipeline"]["progress"]["completed_count"] == 0
    assert report["writes_performed"] is False
    assert not marker.exists()
    assert not (job / ".tmpfs_wrapper.lock").exists()
    assert before == {
        path: snapshot(path) for path in (scratch, pairs, job, status_path)
    }
    checks.append("read-only incomplete existing status without marker/delegate")

    environment = os.environ.copy()
    environment.update(
        {
            "ACTION": "status-existing",
            "DRY_RUN": "0",
            "PYTHON": sys.executable,
            "EXISTING_TMPFS_RUN_ROOT": str(scratch),
            "EXISTING_PAIR_OUTPUT_ROOT": str(pairs),
            "EXISTING_TRAIN_OUTPUT_ROOT": str(training),
            "EXISTING_INNER_JOB_ROOT": str(job),
            "EXISTING_FINAL_ROOT": str(final_root),
        }
    )
    completed = subprocess.run(
        ["bash", str(SHELL_WRAPPER)],
        check=True,
        text=True,
        capture_output=True,
        env=environment,
    )
    shell_report = json.loads(completed.stdout)
    assert shell_report["pipeline"]["phase"] == "iter1_pairs"
    assert shell_report["attempt_marker"]["required"] is False
    assert shell_report["writes_performed"] is False
    assert not marker.exists() and not (job / ".tmpfs_wrapper.lock").exists()
    checks.append("shell routes explicit existing status without delegation")


def test_existing_promotion_shell(
    wrapper: Any,
    paths: dict[str, Path],
    final_root: Path,
    source: dict[str, Any],
    checks: list[str],
) -> dict[str, Any]:
    marker = paths["scratch"] / wrapper.ATTEMPT_MARKER_NAME
    lock = paths["job"] / ".tmpfs_wrapper.lock"
    tracked = (
        paths["scratch"],
        paths["pairs"],
        paths["training"],
        paths["job"],
        paths["job"] / wrapper.SOURCE_COMPLETION_NAME,
        *(Path(source["receipts"][phase]["path"]) for phase in wrapper.EXPECTED_PHASES),
        *(Path(source["adapters"][noise]["path"]) for noise in ("high", "low")),
        marker,
        lock,
    )
    environment = os.environ.copy()
    environment.update(
        {
            "ACTION": "promote-existing",
            "PYTHON": sys.executable,
            "EXISTING_TMPFS_RUN_ROOT": str(paths["scratch"]),
            "EXISTING_PAIR_OUTPUT_ROOT": str(paths["pairs"]),
            "EXISTING_TRAIN_OUTPUT_ROOT": str(paths["training"]),
            "EXISTING_INNER_JOB_ROOT": str(paths["job"]),
            "EXISTING_FINAL_ROOT": str(final_root),
        }
    )
    before = {path: snapshot(path) for path in tracked}
    dry_environment = {**environment, "DRY_RUN": "1"}
    dry_completed = subprocess.run(
        ["bash", str(SHELL_WRAPPER)],
        check=True,
        text=True,
        capture_output=True,
        env=dry_environment,
    )
    dry_report = json.loads(dry_completed.stdout)
    assert dry_report["action"] == "promote-existing"
    assert dry_report["writes_performed"] is False
    assert dry_report["attempt_marker_required"] is False
    assert dry_report["delegate_invoked"] is False
    assert not final_root.exists()
    assert not list(final_root.parent.glob(f".{final_root.name}.incomplete-*"))
    assert before == {path: snapshot(path) for path in tracked}
    checks.append("shell promote-existing dry-run is fully read-only")

    run_environment = {**environment, "DRY_RUN": "0"}
    completed = subprocess.run(
        ["bash", str(SHELL_WRAPPER)],
        check=True,
        text=True,
        capture_output=True,
        env=run_environment,
    )
    report = json.loads(completed.stdout)
    assert report["promotion"] == "complete"
    assert report["attempt_marker_required"] is False
    assert report["delegate_invoked"] is False
    assert before == {path: snapshot(path) for path in tracked}
    assert not marker.exists() and not lock.exists()
    manifest = wrapper.validate_promoted_manifest(
        final_root, paths=paths, expected_source=source
    )
    assert report["promotion_fingerprint"] == manifest["promotion_fingerprint"]
    checks.append(
        "shell promote-existing publishes without marker/delegate/source writes"
    )
    return manifest


def test_default_dry_run(wrapper: Any, checks: list[str]) -> None:
    tracked = (
        wrapper.DEFAULT_TMPFS_ROOT,
        wrapper.DEFAULT_JOB_ROOT,
        wrapper.DEFAULT_FINAL_ROOT,
    )
    before = {path: snapshot(path) for path in tracked}
    environment = os.environ.copy()
    environment.pop("ACTION", None)
    environment.update({"DRY_RUN": "1", "PYTHON": sys.executable})
    completed = subprocess.run(
        ["bash", str(SHELL_WRAPPER)],
        check=True,
        text=True,
        capture_output=True,
        env=environment,
    )
    report = json.loads(completed.stdout)
    assert report["action"] == "run"
    assert report["writes_performed"] is False
    phases = report["delegate"]["phases"]
    assert [phase["name"] for phase in phases] == list(wrapper.EXPECTED_PHASES)
    scratch = report["roots"]["scratch"]
    for phase in phases:
        phase_environment = phase["environment"]
        if "PAIR_ROOT" in phase_environment:
            assert phase_environment["PAIR_ROOT"].startswith(f"{scratch}/pairs/")
        if "OUTPUT_PATH" in phase_environment:
            assert phase_environment["OUTPUT_PATH"].startswith(f"{scratch}/training/")
    assert before == {path: snapshot(path) for path in tracked}
    checks.append("default ACTION=run exact nine-phase no-write delegation")


def main() -> None:
    wrapper = load_wrapper()
    checks: list[str] = []
    roots = wrapper.validate_roots(
        wrapper.DEFAULT_TMPFS_ROOT,
        wrapper.DEFAULT_JOB_ROOT,
        wrapper.DEFAULT_FINAL_ROOT,
    )
    assert roots[0] == wrapper.DEFAULT_TMPFS_ROOT
    checks.append("safe default roots")
    expect_integrity_error(
        wrapper,
        lambda: wrapper.validate_roots(
            Path("/tmp/not-tmpfs"),
            wrapper.DEFAULT_JOB_ROOT,
            wrapper.DEFAULT_FINAL_ROOT,
        ),
        "outside-tmpfs rejection",
        checks,
    )
    capacity = wrapper.require_tmpfs_headroom()
    assert capacity["available_bytes"] >= 150 * 1024**3
    checks.append("150-GiB headroom")
    test_default_dry_run(wrapper, checks)

    with (
        tempfile.TemporaryDirectory(
            dir="/dev/shm", prefix=".rdpo-wrapper-smoke-"
        ) as scratch_name,
        tempfile.TemporaryDirectory(
            dir="/workspace/yifu", prefix=".rdpo-wrapper-smoke-"
        ) as durable_name,
    ):
        scratch_parent = Path(scratch_name)
        durable_parent = Path(durable_name)
        test_existing_symlink_rejection(wrapper, scratch_parent, durable_parent, checks)
        test_lora_validation(wrapper, durable_parent / "lora-validation", checks)
        paths, final_root, completion, receipts = build_complete_fixture(
            wrapper, scratch_parent, durable_parent
        )
        assert not (paths["scratch"] / wrapper.ATTEMPT_MARKER_NAME).exists()
        test_receipt_version(wrapper, paths, completion, receipts, checks)
        source = wrapper.validate_source_completion(paths)
        manifest = test_existing_promotion_shell(
            wrapper, paths, final_root, source, checks
        )
        assert (
            wrapper.validate_promoted_manifest(
                final_root, paths=paths, expected_source=source
            )["promotion_fingerprint"]
            == manifest["promotion_fingerprint"]
        )
        checks.append("valid exact-bound durable promotion")
        test_manifest_rebinding(wrapper, paths, final_root, manifest, checks)
        test_noreplace(wrapper, durable_parent, checks)
        test_existing_status(wrapper, scratch_parent, durable_parent, checks)
        test_source_swap(wrapper, paths, durable_parent, source, checks)

    print(json.dumps({"complete": True, "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
