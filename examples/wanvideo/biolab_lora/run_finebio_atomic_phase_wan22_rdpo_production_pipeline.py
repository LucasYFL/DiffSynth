#!/usr/bin/env python3
"""Restart-safe three-iteration FineBio Wan2.2 RDPO production pipeline.

The frozen reference for every training phase is the matching FineBio Step-2
v5 curriculum-S3 expert. Iteration adapters are progressive policy weights,
never replacements for that fixed reference:

* iter1: generate all train pairs with 42/50 reverse steps, then train high/low;
* iter2: generate with 40/50 steps using both iter1 policies, then continue
  each trainable adapter from its matching iter1 final;
* iter3: deterministically mix 2,448 rows from each verified root and continue
  each trainable adapter from its matching iter2 final.

Every phase is accepted only through a semantic gate plus an append-only hash
receipt. Incomplete training phases use the trainer's exact-state ``auto``
resume. Pair generation never uses FORCE and production never decodes audits.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


SCRIPT = Path(__file__).resolve()
REPO_ROOT = SCRIPT.parents[3]
EXAMPLE_ROOT = REPO_ROOT / "examples/wanvideo/biolab_lora"
PAIR_LAUNCHER = EXAMPLE_ROOT / "run_finebio_atomic_phase_wan22_rdpo_pair_generation.sh"
PRODUCTION_LAUNCHER = (
    EXAMPLE_ROOT / "run_finebio_atomic_phase_wan22_rdpo_production_pipeline.sh"
)
PAIR_SCRIPT = EXAMPLE_ROOT / "prepare_finebio_atomic_phase_wan22_rdpo_pairs.py"
TRAIN_LAUNCHER = EXAMPLE_ROOT / "run_finebio_atomic_phase_wan22_rdpo_lora.sh"
TRAIN_SCRIPT = EXAMPLE_ROOT / "train_finebio_atomic_phase_wan22_rdpo_lora.py"
COMMON_SCRIPT = EXAMPLE_ROOT / "wan22_rdpo_common.py"
ACCELERATE_CONFIG = EXAMPLE_ROOT / "accelerate_config_6gpu.yaml"

DEFAULT_MODEL_BASE = REPO_ROOT / "models"
DEFAULT_DATASET = Path(
    "/workspace/yifu/data/"
    "finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1"
)
DEFAULT_CURRICULUM_ROOT = DEFAULT_DATASET / "curriculum_length_121_161_337_v1"
DEFAULT_METADATA = DEFAULT_CURRICULUM_ROOT / "metadata_train_le337.csv"
DEFAULT_CURRICULUM_MANIFEST = DEFAULT_CURRICULUM_ROOT / "CURRICULUM_MANIFEST.json"
DEFAULT_S3_ROOT = (
    DEFAULT_MODEL_BASE
    / "train"
    / "finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_"
    "length_curriculum_v1_20260731"
)
RUN_NAME = (
    "finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_"
    "rdpo_paper_schedule_v1_20260804"
)
DEFAULT_PAIR_OUTPUT_ROOT = REPO_ROOT / "outputs" / RUN_NAME / "pairs"
DEFAULT_TRAIN_OUTPUT_ROOT = DEFAULT_MODEL_BASE / "train" / RUN_NAME
DEFAULT_JOB_ROOT = Path("/workspace/yifu/job_logs") / RUN_NAME

EXPECTED_METADATA_SHA256 = (
    "ce9894a0fd632c29e731ca6e804d1dd855f0fcb8b59f0f83acf58dad3aa63675"
)
EXPECTED_CURRICULUM_MANIFEST_SHA256 = (
    "52fb3237bea8099f0b586fe0246e7024f6bebb4196628acd4a59d9c53c20a55b"
)
EXPECTED_S3_SHA256 = {
    "high": "29c9badd18bfd86bc1d1abe2993154b9ed7b849250411f38686a641637a3c961",
    "low": "007f936a5e30a5cbce3b1f0720c9a8f682414174d3345519aaf580b2405a672c",
}
EXPECTED_SOURCE_PAIRS = 4895
MIX_PER_ROOT = 2448
EXPECTED_MIX_PAIRS = MIX_PER_ROOT * 2
EXPECTED_WORLD_SIZE = 6
EXPECTED_CYCLES = 816
EXPECTED_OPTIMIZER_UPDATES = EXPECTED_CYCLES * 2
EXPECTED_CHECKPOINT_CPU_OFFLOAD = True
EXPECTED_CHECKPOINT_CPU_OFFLOAD_MIN_FRAMES = 297
MODEL_ID = "Wan-AI/Wan2.2-I2V-A14B"
MODEL_PROVENANCE_FILENAME = "MODEL_PROVENANCE_MANIFEST.json"
MODEL_PROVENANCE_SCHEMA = "biolab-wan22-rdpo-model-provenance"
DRY_RUN_PROVENANCE_SHA256 = "0" * 64


class IncompletePhase(RuntimeError):
    """A phase has no valid terminal marker and may be run/resumed."""


class IntegrityError(RuntimeError):
    """A terminal artifact or receipt exists but violates the frozen contract."""


@dataclass(frozen=True)
class GateResult:
    artifacts: dict[str, Path]
    facts: dict[str, Any]


@dataclass(frozen=True)
class Phase:
    name: str
    command: tuple[str, ...]
    environment: dict[str, str]
    code_inputs: tuple[Path, ...]
    data_inputs: tuple[Path, ...]
    gate: Callable[[], GateResult]
    pair_verification_root: Path | None = None
    requires_model_provenance: bool = False


@dataclass(frozen=True)
class PipelinePaths:
    pair_output_root: Path
    train_output_root: Path
    job_root: Path

    @property
    def iter1_pairs(self) -> Path:
        return self.pair_output_root / "iter1"

    @property
    def iter2_pairs(self) -> Path:
        return self.pair_output_root / "iter2"

    @property
    def iter3_mix(self) -> Path:
        return self.pair_output_root / "iter3_mix_2448x2"

    def train(self, iteration: int, noise: str) -> Path:
        return self.train_output_root / f"{noise}_noise" / f"iter{iteration}"

    @property
    def model_provenance_manifest(self) -> Path:
        return self.job_root / MODEL_PROVENANCE_FILENAME


_HASH_CACHE: dict[tuple[str, int, int, int, int, int], str] = {}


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


def sha256_file(path: Path) -> str:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    stat = resolved.stat()
    key = (
        str(resolved),
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )
    cached = _HASH_CACHE.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    result = digest.hexdigest()
    _HASH_CACHE[key] = result
    return result


def file_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        raise FileNotFoundError(f"missing or empty file: {resolved}")
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(
                value,
                handle,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise IntegrityError(f"expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise IntegrityError(f"{path}:{line_number}: expected object")
            rows.append(value)
    return rows


def require_equal(actual: Any, expected: Any, description: str) -> None:
    if actual != expected:
        raise IntegrityError(f"{description}: expected {expected!r}, found {actual!r}")


def resolved_model_artifacts(model_base: Path) -> list[tuple[str, Path]]:
    """Resolve exactly the immutable base-model inputs consumed by RDPO."""

    model_root = (model_base / MODEL_ID).resolve()
    if not model_root.is_dir():
        raise FileNotFoundError(model_root)
    artifacts: list[tuple[str, Path]] = []
    expected_shard_names = [
        f"diffusion_pytorch_model-{index:05d}-of-00006.safetensors"
        for index in range(1, 7)
    ]
    for noise in ("high", "low"):
        component = model_root / f"{noise}_noise_model"
        shards = sorted(component.glob("diffusion_pytorch_model*.safetensors"))
        require_equal(
            [path.name for path in shards],
            expected_shard_names,
            f"{noise}-noise diffusion shard set",
        )
        artifacts.extend(
            (f"{noise}_noise_shard_{index:02d}", path.resolve())
            for index, path in enumerate(shards, start=1)
        )
        artifacts.extend(
            (
                (f"{noise}_noise_config", (component / "config.json").resolve()),
                (
                    f"{noise}_noise_index",
                    (
                        component / "diffusion_pytorch_model.safetensors.index.json"
                    ).resolve(),
                ),
            )
        )
    artifacts.extend(
        (
            (
                "text_encoder",
                (model_root / "models_t5_umt5-xxl-enc-bf16.pth").resolve(),
            ),
            ("vae", (model_root / "Wan2.1_VAE.pth").resolve()),
        )
    )
    tokenizer_root = model_root / "google/umt5-xxl"
    if not tokenizer_root.is_dir():
        raise FileNotFoundError(tokenizer_root)
    tokenizer_files = sorted(
        (path for path in tokenizer_root.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(tokenizer_root).as_posix(),
    )
    if not tokenizer_files:
        raise IntegrityError(f"tokenizer tree is empty: {tokenizer_root}")
    artifacts.extend(
        (
            f"tokenizer/{path.relative_to(tokenizer_root).as_posix()}",
            path.resolve(),
        )
        for path in tokenizer_files
    )
    artifacts.sort(key=lambda item: (item[0], str(item[1])))
    resolved_paths = [str(path) for _, path in artifacts]
    if len(set(resolved_paths)) != len(resolved_paths):
        raise IntegrityError("model provenance contains duplicate resolved paths")
    return artifacts


def build_model_provenance_payload(model_base: Path) -> dict[str, Any]:
    model_root = (model_base / MODEL_ID).resolve()
    artifacts = []
    for role, path in resolved_model_artifacts(model_base):
        record = file_record(path)
        artifacts.append(
            {
                "role": role,
                "path": record["path"],
                "size_bytes": record["bytes"],
                "sha256": record["sha256"],
            }
        )
    payload: dict[str, Any] = {
        "schema": MODEL_PROVENANCE_SCHEMA,
        "schema_version": 1,
        "complete": True,
        "model_id": MODEL_ID,
        "model_root": str(model_root),
        "artifacts": artifacts,
    }
    payload["content_fingerprint"] = canonical_sha256(payload)
    return payload


def validate_model_provenance_document(
    manifest_path: Path,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    manifest = read_json(manifest_path)
    require_equal(
        manifest.get("schema"), MODEL_PROVENANCE_SCHEMA, "model provenance schema"
    )
    require_equal(manifest.get("schema_version"), 1, "model provenance version")
    require_equal(manifest.get("complete"), True, "model provenance status")
    fingerprint_payload = dict(manifest)
    fingerprint = fingerprint_payload.pop("content_fingerprint", None)
    require_equal(
        fingerprint,
        canonical_sha256(fingerprint_payload),
        "model provenance content fingerprint",
    )
    if expected_sha256 is not None:
        require_equal(
            sha256_file(manifest_path),
            expected_sha256,
            "model provenance manifest hash",
        )
    return manifest


def ensure_model_provenance_manifest(
    args: argparse.Namespace, paths: PipelinePaths
) -> dict[str, Any]:
    """Hash base inputs once per invocation and freeze/revalidate the manifest."""

    expected = build_model_provenance_payload(args.model_base)
    manifest_path = paths.model_provenance_manifest
    if manifest_path.is_file():
        actual = validate_model_provenance_document(manifest_path)
        require_equal(actual, expected, "model provenance artifact set")
        disposition = "validated"
    else:
        atomic_write_json(manifest_path, expected)
        disposition = "created"
    manifest_sha256 = sha256_file(manifest_path)
    print(
        f"[preflight] model provenance {disposition}: "
        f"{len(expected['artifacts'])} artifacts manifest_sha256={manifest_sha256}",
        flush=True,
    )
    return {
        "path": manifest_path,
        "sha256": manifest_sha256,
        "content_fingerprint": expected["content_fingerprint"],
        "artifact_count": len(expected["artifacts"]),
    }


def existing_model_provenance_reference(paths: PipelinePaths) -> dict[str, Any]:
    manifest_path = paths.model_provenance_manifest
    if not manifest_path.is_file():
        return {
            "path": manifest_path,
            "sha256": DRY_RUN_PROVENANCE_SHA256,
            "content_fingerprint": None,
            "artifact_count": 0,
        }
    manifest = validate_model_provenance_document(manifest_path)
    return {
        "path": manifest_path,
        "sha256": sha256_file(manifest_path),
        "content_fingerprint": manifest["content_fingerprint"],
        "artifact_count": len(manifest.get("artifacts", [])),
    }


PAIR_ARTIFACT_FIELDS = (
    ("latents", "latents_path", "latents_sha256"),
    ("input_image", "input_image", "input_image_sha256"),
    ("real_video", "real_video", "real_video_sha256"),
)


def verify_pair_artifacts_for_training(root: Path) -> dict[str, Any]:
    """Single-process full hash pass immediately before a train phase."""

    metadata_path = root / "metadata.jsonl"
    completion_path = root / "PAIR_GENERATION_COMPLETE.json"
    if not metadata_path.is_file() or not completion_path.is_file():
        raise IntegrityError(f"pair verification inputs are missing under {root}")
    completion = read_json(completion_path)
    require_equal(completion.get("complete"), True, "pair completion status")
    metadata_sha256 = sha256_file(metadata_path)
    require_equal(
        completion.get("metadata_sha256"),
        metadata_sha256,
        "pair metadata completion hash",
    )
    rows = read_jsonl(metadata_path)
    if not rows:
        raise IntegrityError(f"pair metadata is empty: {metadata_path}")
    pair_ids: set[str] = set()
    artifacts: dict[tuple[str, str], dict[str, Any]] = {}
    path_digests: dict[str, str] = {}
    for row in rows:
        pair_id = row.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id or pair_id in pair_ids:
            raise IntegrityError(f"invalid or duplicate pair id: {pair_id!r}")
        pair_ids.add(pair_id)
        for role, path_field, digest_field in PAIR_ARTIFACT_FIELDS:
            raw_path = row.get(path_field)
            expected_digest = row.get(digest_field)
            if not isinstance(raw_path, str) or not raw_path:
                raise IntegrityError(f"{pair_id}: invalid {path_field}")
            if (
                not isinstance(expected_digest, str)
                or len(expected_digest) != 64
                or any(
                    character not in "0123456789abcdef" for character in expected_digest
                )
            ):
                raise IntegrityError(f"{pair_id}: invalid {digest_field}")
            artifact_path = Path(raw_path).expanduser().resolve()
            actual_digest = sha256_file(artifact_path)
            require_equal(
                actual_digest,
                expected_digest,
                f"{pair_id} {role} artifact hash",
            )
            path_key = str(artifact_path)
            previous_digest = path_digests.setdefault(path_key, expected_digest)
            require_equal(
                expected_digest,
                previous_digest,
                f"{pair_id} repeated artifact provenance",
            )
            stat = artifact_path.stat()
            artifacts[(role, path_key)] = {
                "role": role,
                "path": path_key,
                "size_bytes": stat.st_size,
                "sha256": actual_digest,
            }
    ordered_artifacts = [
        artifacts[key] for key in sorted(artifacts, key=lambda item: (item[0], item[1]))
    ]
    return {
        "pairs": len(rows),
        "unique_paths": len(path_digests),
        "role_path_records": len(ordered_artifacts),
        "metadata_sha256": metadata_sha256,
        "completion_sha256": sha256_file(completion_path),
        "artifact_binding_fingerprint": canonical_sha256(ordered_artifacts),
    }


def pair_preflight_receipt_path(job_root: Path, phase: Phase | str) -> Path:
    phase_name = phase.name if isinstance(phase, Phase) else phase
    return job_root / "preflight" / f"{phase_name}_pair_verification.json"


def verify_or_write_pair_preflight(job_root: Path, phase: Phase) -> Path:
    if phase.pair_verification_root is None:
        raise ValueError(f"{phase.name} has no pair root to verify")
    print(
        f"[preflight] full pair hash verification for {phase.name}: "
        f"{phase.pair_verification_root}",
        flush=True,
    )
    facts = verify_pair_artifacts_for_training(phase.pair_verification_root)
    stable = {
        "schema": "biolab-wan22-rdpo-pretrain-pair-verification",
        "schema_version": 1,
        "complete": True,
        "phase": phase.name,
        "mode": "single-process-full-sha256",
        "pair_root": str(phase.pair_verification_root.resolve()),
        **facts,
    }
    receipt_path = pair_preflight_receipt_path(job_root, phase)
    if receipt_path.is_file():
        existing = read_json(receipt_path)
        comparable = dict(existing)
        comparable.pop("verified_at_utc", None)
        require_equal(comparable, stable, f"{phase.name} pair preflight receipt")
        disposition = "revalidated"
    else:
        atomic_write_json(receipt_path, {**stable, "verified_at_utc": utc_now()})
        disposition = "created"
    print(
        f"[preflight] pair verification {disposition}: "
        f"pairs={facts['pairs']} unique_paths={facts['unique_paths']}",
        flush=True,
    )
    return receipt_path


def checkpoint_provenance(path: Path) -> dict[str, Any]:
    record = file_record(path)
    return {
        "path": record["path"],
        "sha256": record["sha256"],
    }


def validate_checkpoint_record(
    actual: Any,
    expected_path: Path | None,
    description: str,
) -> None:
    if expected_path is None:
        require_equal(actual, None, description)
        return
    if not isinstance(actual, dict):
        raise IntegrityError(f"{description}: missing checkpoint provenance")
    expected = checkpoint_provenance(expected_path)
    require_equal(actual.get("path"), expected["path"], f"{description} path")
    require_equal(actual.get("sha256"), expected["sha256"], f"{description} hash")


def stable_order_key(seed: int, pair_id: str) -> str:
    return hashlib.sha256(f"{seed}:{pair_id}".encode("utf-8")).hexdigest()


def validate_pair_gate(
    root: Path,
    *,
    stage: str,
    reverse_steps: int,
    expected_high: Path | None,
    expected_low: Path | None,
    metadata_path: Path,
    s3_high: Path,
    s3_low: Path,
) -> GateResult:
    completion_path = root / "PAIR_GENERATION_COMPLETE.json"
    if not completion_path.is_file():
        raise IncompletePhase(f"no pair completion marker: {root}")
    completion = read_json(completion_path)
    if completion.get("complete") is not True:
        raise IncompletePhase(f"pair root is not complete: {root}")
    required = {
        "plan_config": root / "plan_config.json",
        "plan": root / "plan.jsonl",
        "plan_summary": root / "plan_summary.json",
        "metadata": root / "metadata.jsonl",
        "verification": root / "verification.json",
        "completion": completion_path,
    }
    for path in required.values():
        if not path.is_file():
            raise IntegrityError(f"completed pair root is missing {path}")
    config = read_json(required["plan_config"])
    fingerprint_payload = dict(config)
    fingerprint = fingerprint_payload.pop("fingerprint", None)
    require_equal(
        fingerprint,
        canonical_sha256(fingerprint_payload),
        f"{stage} plan fingerprint",
    )
    require_equal(config.get("stage"), stage, f"{stage} plan stage")
    source = config.get("source", {})
    require_equal(source.get("metadata"), str(metadata_path), f"{stage} metadata")
    require_equal(
        source.get("metadata_sha256"),
        sha256_file(metadata_path),
        f"{stage} source metadata hash",
    )
    require_equal(source.get("max_pairs"), EXPECTED_SOURCE_PAIRS, f"{stage} max pairs")
    generation = config.get("generation", {})
    require_equal(generation.get("total_steps"), 50, f"{stage} total steps")
    require_equal(
        generation.get("reverse_steps"), reverse_steps, f"{stage} reverse steps"
    )
    require_equal(generation.get("decode_audit"), False, f"{stage} audit decoding")
    require_equal(
        generation.get("store_real_latent"),
        False,
        f"{stage} compact latent payload",
    )
    checkpoints = config.get("model", {}).get("checkpoints", {})
    validate_checkpoint_record(checkpoints.get("preset_high"), s3_high, "S3 high")
    validate_checkpoint_record(checkpoints.get("preset_low"), s3_low, "S3 low")
    validate_checkpoint_record(
        checkpoints.get("current_rdpo_high"), expected_high, f"{stage} current high"
    )
    validate_checkpoint_record(
        checkpoints.get("current_rdpo_low"), expected_low, f"{stage} current low"
    )
    plan = read_jsonl(required["plan"])
    records = read_jsonl(required["metadata"])
    require_equal(len(plan), EXPECTED_SOURCE_PAIRS, f"{stage} plan rows")
    require_equal(len(records), EXPECTED_SOURCE_PAIRS, f"{stage} metadata rows")
    plan_ids = [row.get("pair_id") for row in plan]
    record_ids = [row.get("pair_id") for row in records]
    if len(set(plan_ids)) != len(plan_ids) or len(set(record_ids)) != len(record_ids):
        raise IntegrityError(f"{stage}: duplicate pair id")
    require_equal(set(record_ids), set(plan_ids), f"{stage} plan/metadata ids")
    if any(row.get("stage") != stage for row in records):
        raise IntegrityError(f"{stage}: metadata contains another stage")
    if any(row.get("latent_payload_keys") != ["preferred", "model"] for row in records):
        raise IntegrityError(f"{stage}: non-compact latent payload record")
    verification = read_json(required["verification"])
    require_equal(verification.get("complete"), True, f"{stage} verification")
    require_equal(
        verification.get("verified_pairs"),
        EXPECTED_SOURCE_PAIRS,
        f"{stage} verified pairs",
    )
    metadata_sha256 = sha256_file(required["metadata"])
    require_equal(
        completion.get("metadata_sha256"), metadata_sha256, f"{stage} metadata commit"
    )
    require_equal(
        completion.get("plan_fingerprint"), fingerprint, f"{stage} completion plan"
    )
    return GateResult(
        artifacts=required,
        facts={
            "stage": stage,
            "pairs": len(records),
            "reverse_steps": reverse_steps,
            "plan_fingerprint": fingerprint,
            "metadata_sha256": metadata_sha256,
            "compact_latents": True,
        },
    )


def validate_mix_gate(iter1: Path, iter2: Path, root: Path) -> GateResult:
    completion_path = root / "PAIR_GENERATION_COMPLETE.json"
    if not completion_path.is_file():
        raise IncompletePhase(f"no mixture completion marker: {root}")
    completion = read_json(completion_path)
    if completion.get("complete") is not True:
        raise IncompletePhase(f"mixture is not complete: {root}")
    required = {
        "mixture_config": root / "mixture_config.json",
        "metadata": root / "metadata.jsonl",
        "verification": root / "verification.json",
        "completion": completion_path,
    }
    for path in required.values():
        if not path.is_file():
            raise IntegrityError(f"completed mixture is missing {path}")
    config = read_json(required["mixture_config"])
    fingerprint_payload = dict(config)
    fingerprint = fingerprint_payload.pop("fingerprint", None)
    require_equal(
        fingerprint,
        canonical_sha256(fingerprint_payload),
        "iter3 mixture fingerprint",
    )
    require_equal(config.get("stage"), "iter3", "mixture stage")
    require_equal(config.get("selection_seed"), 17, "mixture selection seed")
    require_equal(config.get("per_root"), MIX_PER_ROOT, "mixture per-root count")
    require_equal(config.get("pairs"), EXPECTED_MIX_PAIRS, "mixture pair count")
    sources = config.get("sources")
    if not isinstance(sources, list) or len(sources) != 2:
        raise IntegrityError("mixture must record exactly two sources")
    for actual, source_root, source_stage in zip(
        sources, (iter1, iter2), ("iter1", "iter2"), strict=True
    ):
        source_metadata = source_root / "metadata.jsonl"
        source_completion = source_root / "PAIR_GENERATION_COMPLETE.json"
        require_equal(actual.get("root"), str(source_root), f"{source_stage} root")
        require_equal(
            actual.get("available"), EXPECTED_SOURCE_PAIRS, "source available"
        )
        require_equal(actual.get("selected"), MIX_PER_ROOT, "source selected")
        require_equal(actual.get("stages"), [source_stage], "source stage")
        require_equal(
            actual.get("metadata_sha256"),
            sha256_file(source_metadata),
            f"{source_stage} metadata hash",
        )
        require_equal(
            actual.get("completion_sha256"),
            sha256_file(source_completion),
            f"{source_stage} completion hash",
        )
    rows = read_jsonl(required["metadata"])
    require_equal(len(rows), EXPECTED_MIX_PAIRS, "mixture metadata rows")
    pair_ids = [row.get("pair_id") for row in rows]
    if len(set(pair_ids)) != len(pair_ids):
        raise IntegrityError("mixture contains duplicate pair ids")
    expected_ids: list[str] = []
    for source_root in (iter1, iter2):
        source_rows = read_jsonl(source_root / "metadata.jsonl")
        selected = sorted(
            source_rows,
            key=lambda row: stable_order_key(17, row["pair_id"]),
        )[:MIX_PER_ROOT]
        expected_ids.extend(row["pair_id"] for row in selected)
    require_equal(
        sorted(pair_ids), sorted(expected_ids), "deterministic mixture selection"
    )
    stage_counts = {
        stage: sum(row.get("stage") == stage for row in rows)
        for stage in ("iter1", "iter2")
    }
    require_equal(
        stage_counts,
        {"iter1": MIX_PER_ROOT, "iter2": MIX_PER_ROOT},
        "mixture stage balance",
    )
    verification = read_json(required["verification"])
    require_equal(verification.get("complete"), True, "mixture verification")
    require_equal(
        verification.get("verified_pairs"), EXPECTED_MIX_PAIRS, "mixture verified rows"
    )
    metadata_sha256 = sha256_file(required["metadata"])
    require_equal(
        completion.get("metadata_sha256"), metadata_sha256, "mixture metadata commit"
    )
    return GateResult(
        artifacts=required,
        facts={
            "stage": "iter3",
            "pairs": EXPECTED_MIX_PAIRS,
            "per_root": MIX_PER_ROOT,
            "mixture_fingerprint": fingerprint,
            "metadata_sha256": metadata_sha256,
        },
    )


def validate_lora_file(path: Path) -> dict[str, Any]:
    try:
        from safetensors import safe_open
    except ImportError as error:
        raise RuntimeError("safetensors is required for checkpoint gates") from error
    counts = {"A": 0, "B": 0}
    with safe_open(path, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        for key in keys:
            shape = tuple(handle.get_slice(key).get_shape())
            if ".lora_A." in key:
                counts["A"] += 1
                if len(shape) != 2 or shape[0] != 128:
                    raise IntegrityError(f"{path}: invalid LoRA-A shape {key} {shape}")
            elif ".lora_B." in key:
                counts["B"] += 1
                if len(shape) != 2 or shape[1] != 128:
                    raise IntegrityError(f"{path}: invalid LoRA-B shape {key} {shape}")
            else:
                raise IntegrityError(f"{path}: non-LoRA tensor {key}")
    require_equal(len(keys), 800, f"{path} tensor count")
    require_equal(counts, {"A": 400, "B": 400}, f"{path} LoRA symmetry")
    return {"tensor_count": len(keys), "rank": 128}


def validate_activation_checkpointing_contract(runtime: dict[str, Any]) -> None:
    activation = runtime.get("activation_checkpointing", {})
    require_equal(
        activation.get("gradient_checkpointing"), True, "gradient checkpointing"
    )
    require_equal(
        activation.get("cpu_offload"),
        EXPECTED_CHECKPOINT_CPU_OFFLOAD,
        "checkpoint CPU offload",
    )
    require_equal(
        activation.get("cpu_offload_min_frames"),
        EXPECTED_CHECKPOINT_CPU_OFFLOAD_MIN_FRAMES,
        "checkpoint CPU-offload frame cutoff",
    )


def validate_training_gate(
    output: Path,
    *,
    iteration: int,
    noise: str,
    pair_root: Path,
    expected_pair_stages: list[str],
    initial_lora: Path | None,
    reference_lora: Path,
    model_provenance: dict[str, Any],
) -> GateResult:
    completion_path = output / "COMPLETED.json"
    if not completion_path.is_file():
        raise IncompletePhase(f"no training completion marker: {output}")
    completion = read_json(completion_path)
    if completion.get("complete") is not True:
        raise IncompletePhase(f"training is not complete: {output}")
    require_equal(
        completion.get("optimizer_updates"),
        EXPECTED_OPTIMIZER_UPDATES,
        f"iter{iteration} {noise} optimizer updates",
    )
    require_equal(
        completion.get("alternating_cycles"),
        EXPECTED_CYCLES,
        f"iter{iteration} {noise} alternating cycles",
    )
    require_equal(completion.get("final_checkpoint"), "final.safetensors", "final name")
    require_equal(
        completion.get("run_contract"), "RDPO_RUN_CONTRACT.json", "contract name"
    )
    required = {
        "completion": completion_path,
        "run_contract": output / "RDPO_RUN_CONTRACT.json",
        "final_lora": output / "final.safetensors",
        "real_sampler_ledger": output / "real_sft_epoch_sample_ledger_epoch_0000.json",
        "pair_sampler_ledger": output / "rdpo_pair_epoch_sample_ledger_epoch_0000.json",
        "model_provenance": model_provenance["path"],
    }
    for path in required.values():
        if not path.is_file():
            raise IntegrityError(f"completed training output is missing {path}")
    contract = read_json(required["run_contract"])
    require_equal(
        contract.get("schema"), "biolab-wan22-rdpo-lora-run", "contract schema"
    )
    expected_pairs = EXPECTED_MIX_PAIRS if iteration == 3 else EXPECTED_SOURCE_PAIRS
    require_equal(contract.get("pairs"), expected_pairs, "contract pair count")
    require_equal(
        contract.get("pair_stages"), expected_pair_stages, "contract pair stages"
    )
    initialization = contract.get("initialization", {})
    incremental = initialization.get("incremental_rdpo_lora", {})
    require_equal(incremental.get("rank"), 128, "incremental LoRA rank")
    require_equal(incremental.get("alpha"), 128, "incremental LoRA alpha")
    require_equal(incremental.get("learning_rate"), 1e-4, "learning rate")
    files = contract.get("files", {})
    pair_metadata = pair_root / "metadata.jsonl"
    validate_checkpoint_record(
        files.get("pair_metadata"), pair_metadata, "training pair metadata"
    )
    validate_checkpoint_record(
        files.get("fused_sft_reference_lora"), reference_lora, "fixed S3 reference"
    )
    validate_checkpoint_record(
        files.get("initial_rdpo_lora"), initial_lora, "progressive initial policy"
    )
    provenance_contract = files.get("model_provenance_manifest")
    if not isinstance(provenance_contract, dict):
        raise IntegrityError("training contract is missing model provenance")
    require_equal(
        provenance_contract.get("path"),
        str(model_provenance["path"].resolve()),
        "training model provenance path",
    )
    require_equal(
        provenance_contract.get("sha256"),
        model_provenance["sha256"],
        "training model provenance hash",
    )
    require_equal(
        provenance_contract.get("content_fingerprint"),
        model_provenance["content_fingerprint"],
        "training model provenance fingerprint",
    )
    validate_model_provenance_document(
        model_provenance["path"],
        expected_sha256=model_provenance["sha256"],
    )
    runtime = contract.get("runtime", {})
    sampling = runtime.get("sampling", {})
    require_equal(
        sampling.get("world_size"), EXPECTED_WORLD_SIZE, "sampling world size"
    )
    require_equal(
        sampling.get("frame_bucketed_sampling"), True, "frame-bucketed sampling"
    )
    validate_activation_checkpointing_contract(runtime)
    distributed = contract.get("distributed", {})
    require_equal(
        distributed.get("num_processes"), EXPECTED_WORLD_SIZE, "DDP world size"
    )
    require_equal(
        distributed.get("cycles_per_epoch"), EXPECTED_CYCLES, "cycles per epoch"
    )
    require_equal(
        distributed.get("optimizer_updates_per_epoch"),
        EXPECTED_OPTIMIZER_UPDATES,
        "updates per epoch",
    )
    lora_facts = validate_lora_file(required["final_lora"])
    final_sha256 = sha256_file(required["final_lora"])
    if completion.get("final_checkpoint_sha256") is not None:
        require_equal(
            completion.get("final_checkpoint_sha256"), final_sha256, "final LoRA commit"
        )
    contract_sha256 = sha256_file(required["run_contract"])
    if completion.get("run_contract_sha256") is not None:
        require_equal(
            completion.get("run_contract_sha256"),
            contract_sha256,
            "run contract commit",
        )
    return GateResult(
        artifacts=required,
        facts={
            "iteration": iteration,
            "noise": noise,
            "pairs": expected_pairs,
            "cycles": EXPECTED_CYCLES,
            "optimizer_updates": EXPECTED_OPTIMIZER_UPDATES,
            "final_lora_sha256": final_sha256,
            "model_provenance_sha256": model_provenance["sha256"],
            **lora_facts,
        },
    )


def controlled_environment(values: dict[str, str]) -> dict[str, str]:
    return dict(sorted(values.items()))


def phase_fingerprint(phase: Phase) -> tuple[str, dict[str, Any]]:
    inputs: dict[str, dict[str, Any]] = {}
    for path in (*phase.code_inputs, *phase.data_inputs):
        inputs[str(path.resolve())] = file_record(path)
    specification = {
        "phase": phase.name,
        "command": list(phase.command),
        "environment": controlled_environment(phase.environment),
        "inputs": inputs,
    }
    return canonical_sha256(specification), specification


def receipt_path(job_root: Path, phase: Phase) -> Path:
    return job_root / "receipts" / f"{phase.name}.json"


def artifact_records(result: GateResult) -> dict[str, dict[str, Any]]:
    return {name: file_record(path) for name, path in sorted(result.artifacts.items())}


def validate_or_write_receipt(
    job_root: Path,
    phase: Phase,
    fingerprint: str,
    specification: dict[str, Any],
    result: GateResult,
) -> str:
    path = receipt_path(job_root, phase)
    artifacts = artifact_records(result)
    if path.is_file():
        receipt = read_json(path)
        require_equal(receipt.get("complete"), True, f"{phase.name} receipt status")
        require_equal(
            receipt.get("phase_fingerprint"),
            fingerprint,
            f"{phase.name} receipt fingerprint",
        )
        require_equal(
            receipt.get("artifacts"), artifacts, f"{phase.name} artifact hashes"
        )
        require_equal(receipt.get("facts"), result.facts, f"{phase.name} gate facts")
        return "validated"
    receipt = {
        "schema": "biolab-wan22-rdpo-phase-receipt",
        "schema_version": 1,
        "complete": True,
        "phase": phase.name,
        "completed_at_utc": utc_now(),
        "phase_fingerprint": fingerprint,
        "specification": specification,
        "artifacts": artifacts,
        "facts": result.facts,
    }
    atomic_write_json(path, receipt)
    return "adopted"


def run_command(phase: Phase, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(phase.environment)
    environment["PYTHONUNBUFFERED"] = "1"
    with log_path.open("a", encoding="utf-8") as log:
        header = f"\n=== attempt {utc_now()} phase={phase.name} pid={os.getpid()} ===\n"
        log.write(header)
        log.flush()
        sys.stdout.write(header)
        sys.stdout.flush()
        process = subprocess.Popen(
            phase.command,
            cwd=REPO_ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        try:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
            status = process.wait()
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait()
            raise
    if status:
        raise subprocess.CalledProcessError(status, phase.command)


def pair_environment(
    *,
    root: Path,
    stage: str,
    reverse_steps: int,
    args: argparse.Namespace,
    current_high: Path | None = None,
    current_low: Path | None = None,
) -> dict[str, str]:
    values = {
        "ACTION": "all",
        "DIFFSYNTH_MODEL_BASE_PATH": str(args.model_base),
        "DIFFSYNTH_SKIP_DOWNLOAD": "True",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": "17",
        "CUDA_VISIBLE_DEVICES": args.gpus,
        "PAIR_GPUS": args.gpus,
        "MODEL_ID": MODEL_ID,
        "TOKENIZER_PATH": str(args.model_base / MODEL_ID / "google/umt5-xxl"),
        "PAIR_ROOT": str(root),
        "STAGE": stage,
        "DATASET_ROOT": str(args.dataset_root),
        "SOURCE_METADATA": str(args.metadata),
        "S3_ROOT": str(args.s3_root),
        "PRESET_HIGH_LORA": str(
            args.s3_root / "high_noise/stage3_le337f/step-816.safetensors"
        ),
        "PRESET_LOW_LORA": str(
            args.s3_root / "low_noise/stage3_le337f/step-816.safetensors"
        ),
        "CURRENT_RDPO_HIGH_LORA": "",
        "CURRENT_RDPO_LOW_LORA": "",
        "TOTAL_STEPS": "50",
        "REVERSE_STEPS": str(reverse_steps),
        "CANDIDATE_COUNT": str(args.candidate_count),
        "CFG_SCALE": "1.0",
        "SIGMA_SHIFT": "5.0",
        "SWITCH_DIT_BOUNDARY": "0.9",
        "MAX_PAIRS": str(EXPECTED_SOURCE_PAIRS),
        "EXACT_NUM_FRAMES": "0",
        "SEED": "17",
        "SELECTION_SEED": "17",
        "VRAM_LIMIT": str(args.vram_limit),
        "STORE_REAL_LATENT": "0",
        "DECODE_AUDIT": "0",
        "FORCE": "0",
        "DRY_RUN": "0",
    }
    if current_high is not None and current_low is not None:
        values["CURRENT_RDPO_HIGH_LORA"] = str(current_high)
        values["CURRENT_RDPO_LOW_LORA"] = str(current_low)
    return values


def training_environment(
    *,
    pair_root: Path,
    output: Path,
    noise: str,
    args: argparse.Namespace,
    initial_lora: Path | None,
    model_provenance: dict[str, Any],
) -> dict[str, str]:
    preset_sft_lora = args.s3_root / (
        "high_noise/stage3_le337f/step-816.safetensors"
        if noise == "high"
        else "low_noise/stage3_le337f/step-816.safetensors"
    )
    min_timestep, max_timestep = ("0", "0.358") if noise == "high" else ("0.358", "1")
    values = {
        "CUDA_VISIBLE_DEVICES": args.gpus,
        "DIFFSYNTH_MODEL_BASE_PATH": str(args.model_base),
        "DIFFSYNTH_SKIP_DOWNLOAD": "True",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "PYTHONNOUSERSITE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "NCCL_NVLS_ENABLE": "0",
        "MODEL_ID": MODEL_ID,
        "TOKENIZER_PATH": str(args.model_base / MODEL_ID / "google/umt5-xxl"),
        "ACCELERATE_CONFIG": str(args.accelerate_config),
        "DATASET_ROOT": str(args.dataset_root),
        "REAL_METADATA": str(args.metadata),
        "S3_ROOT": str(args.s3_root),
        "PRESET_SFT_LORA": str(preset_sft_lora),
        "MIN_TIMESTEP_BOUNDARY": min_timestep,
        "MAX_TIMESTEP_BOUNDARY": max_timestep,
        "INITIAL_RDPO_LORA": "",
        "PAIR_ROOT": str(pair_root),
        "PAIR_METADATA": str(pair_root / "metadata.jsonl"),
        "WAN_NOISE_STAGE": noise,
        "OUTPUT_PATH": str(output),
        "LORA_RANK": "128",
        "LORA_ALPHA": "128",
        "LORA_DROPOUT": "0.0",
        "LORA_TARGET_MODULES": "q,k,v,o,ffn.0,ffn.2",
        "LEARNING_RATE": "1e-4",
        "WEIGHT_DECAY": "0.01",
        "MAX_GRAD_NORM": "1.0",
        "RDPO_BETA": "500",
        "RDPO_LIKELIHOOD_SCALE": "0.5",
        "NUM_EPOCHS": "1",
        "OPTIMIZER_STEPS_PER_EPOCH": "0",
        "GRADIENT_ACCUMULATION_STEPS": "1",
        "FRAME_BUCKETED_SAMPLING": "1",
        "USE_GRADIENT_CHECKPOINTING": "1",
        "USE_GRADIENT_CHECKPOINTING_OFFLOAD": (
            "1" if EXPECTED_CHECKPOINT_CPU_OFFLOAD else "0"
        ),
        "VERIFY_PAIR_HASHES": "0",
        "PAIR_HASH_VERIFICATION_MODE": "orchestrator-single-process-full-sha256",
        "MODEL_PROVENANCE_MANIFEST": str(model_provenance["path"]),
        "MODEL_PROVENANCE_SHA256": model_provenance["sha256"],
        "TRAIN_SEED": "17",
        "HEIGHT": "384",
        "WIDTH": "512",
        "NUM_FRAMES": "337",
        "MAX_PIXELS": "196608",
        "GRADIENT_CHECKPOINTING_OFFLOAD_MIN_FRAMES": str(
            EXPECTED_CHECKPOINT_CPU_OFFLOAD_MIN_FRAMES
        ),
        "DATA_SEED": "17",
        "SAVE_STEPS": "0",
        "SAVE_EPOCH_CHECKPOINTS": "0",
        "SAVE_TRAINING_STATE": "1",
        "SAVE_TRAINING_STATE_STEPS": str(args.state_steps),
        "MAX_TRAINING_STATES": "2",
        "RESUME_TRAINING_STATE": "auto",
        "DRY_RUN": "0",
    }
    if initial_lora is not None:
        values["INITIAL_RDPO_LORA"] = str(initial_lora)
    return values


def build_phases(
    args: argparse.Namespace,
    paths: PipelinePaths,
    model_provenance: dict[str, Any],
) -> list[Phase]:
    s3_high = args.s3_root / "high_noise/stage3_le337f/step-816.safetensors"
    s3_low = args.s3_root / "low_noise/stage3_le337f/step-816.safetensors"
    iter1_high = paths.train(1, "high") / "final.safetensors"
    iter1_low = paths.train(1, "low") / "final.safetensors"
    iter2_high = paths.train(2, "high") / "final.safetensors"
    iter2_low = paths.train(2, "low") / "final.safetensors"
    pair_code = (PAIR_LAUNCHER, PAIR_SCRIPT, COMMON_SCRIPT)
    train_code = (TRAIN_LAUNCHER, TRAIN_SCRIPT, COMMON_SCRIPT, args.accelerate_config)
    phases: list[Phase] = []

    def add_pair(
        iteration: int,
        root: Path,
        reverse: int,
        current_high: Path | None,
        current_low: Path | None,
    ) -> None:
        stage = f"iter{iteration}"
        phases.append(
            Phase(
                name=f"{stage}_pairs",
                command=("bash", str(PAIR_LAUNCHER)),
                environment=pair_environment(
                    root=root,
                    stage=stage,
                    reverse_steps=reverse,
                    args=args,
                    current_high=current_high,
                    current_low=current_low,
                ),
                code_inputs=pair_code,
                data_inputs=tuple(
                    path
                    for path in (
                        model_provenance["path"],
                        args.metadata,
                        args.curriculum_manifest,
                        s3_high,
                        s3_low,
                        current_high,
                        current_low,
                    )
                    if path is not None
                ),
                gate=lambda root=root, stage=stage, reverse=reverse, current_high=current_high, current_low=current_low: (
                    validate_pair_gate(
                        root,
                        stage=stage,
                        reverse_steps=reverse,
                        expected_high=current_high,
                        expected_low=current_low,
                        metadata_path=args.metadata,
                        s3_high=s3_high,
                        s3_low=s3_low,
                    )
                ),
                requires_model_provenance=True,
            )
        )

    def add_train(
        iteration: int,
        noise: str,
        pair_root: Path,
        initial: Path | None,
        pair_stages: list[str],
    ) -> None:
        output = paths.train(iteration, noise)
        reference = s3_high if noise == "high" else s3_low
        phases.append(
            Phase(
                name=f"iter{iteration}_train_{noise}",
                command=("bash", str(TRAIN_LAUNCHER)),
                environment=training_environment(
                    pair_root=pair_root,
                    output=output,
                    noise=noise,
                    args=args,
                    initial_lora=initial,
                    model_provenance=model_provenance,
                ),
                code_inputs=train_code,
                data_inputs=tuple(
                    path
                    for path in (
                        model_provenance["path"],
                        pair_preflight_receipt_path(
                            paths.job_root,
                            f"iter{iteration}_train_{noise}",
                        ),
                        pair_root / "metadata.jsonl",
                        pair_root / "PAIR_GENERATION_COMPLETE.json",
                        args.metadata,
                        args.curriculum_manifest,
                        reference,
                        initial,
                    )
                    if path is not None
                ),
                gate=lambda output=output, iteration=iteration, noise=noise, pair_root=pair_root, pair_stages=pair_stages, initial=initial, reference=reference: (
                    validate_training_gate(
                        output,
                        iteration=iteration,
                        noise=noise,
                        pair_root=pair_root,
                        expected_pair_stages=pair_stages,
                        initial_lora=initial,
                        reference_lora=reference,
                        model_provenance=model_provenance,
                    )
                ),
                pair_verification_root=pair_root,
                requires_model_provenance=True,
            )
        )

    add_pair(1, paths.iter1_pairs, 42, None, None)
    add_train(1, "high", paths.iter1_pairs, None, ["iter1"])
    add_train(1, "low", paths.iter1_pairs, None, ["iter1"])
    add_pair(2, paths.iter2_pairs, 40, iter1_high, iter1_low)
    add_train(2, "high", paths.iter2_pairs, iter1_high, ["iter2"])
    add_train(2, "low", paths.iter2_pairs, iter1_low, ["iter2"])
    phases.append(
        Phase(
            name="iter3_mix",
            command=(
                str(args.python),
                str(PAIR_SCRIPT),
                "--action",
                "mix",
                "--pair-root",
                str(paths.iter3_mix),
                "--stage",
                "iter3",
                "--source-pair-root",
                str(paths.iter1_pairs),
                "--source-pair-root",
                str(paths.iter2_pairs),
                "--mix-per-root",
                str(MIX_PER_ROOT),
                "--selection-seed",
                "17",
            ),
            environment={"DRY_RUN": "0"},
            code_inputs=(PAIR_SCRIPT, COMMON_SCRIPT),
            data_inputs=(
                paths.iter1_pairs / "metadata.jsonl",
                paths.iter1_pairs / "PAIR_GENERATION_COMPLETE.json",
                paths.iter2_pairs / "metadata.jsonl",
                paths.iter2_pairs / "PAIR_GENERATION_COMPLETE.json",
            ),
            gate=lambda: validate_mix_gate(
                paths.iter1_pairs, paths.iter2_pairs, paths.iter3_mix
            ),
        )
    )
    add_train(3, "high", paths.iter3_mix, iter2_high, ["iter1", "iter2"])
    add_train(3, "low", paths.iter3_mix, iter2_low, ["iter1", "iter2"])
    return phases


def validate_static_configuration(
    args: argparse.Namespace, paths: PipelinePaths
) -> None:
    gpu_ids = args.gpus.split(",")
    if (
        len(gpu_ids) != EXPECTED_WORLD_SIZE
        or len(set(gpu_ids)) != EXPECTED_WORLD_SIZE
        or any(not value.isdigit() for value in gpu_ids)
    ):
        raise ValueError("--gpus must contain exactly six unique numeric GPU ids")
    if args.candidate_count <= 0 or args.vram_limit <= 0 or args.state_steps <= 0:
        raise ValueError(
            "candidate count, VRAM limit, and state interval must be positive"
        )
    roots = {
        paths.pair_output_root.resolve(),
        paths.train_output_root.resolve(),
        paths.job_root.resolve(),
    }
    if len(roots) != 3:
        raise ValueError("pair, training, and job roots must be distinct")
    for required in (
        PRODUCTION_LAUNCHER,
        PAIR_LAUNCHER,
        PAIR_SCRIPT,
        TRAIN_LAUNCHER,
        TRAIN_SCRIPT,
        COMMON_SCRIPT,
        args.accelerate_config,
        args.metadata,
        args.curriculum_manifest,
    ):
        if not required.is_file() or required.stat().st_size <= 0:
            raise FileNotFoundError(required)
    if not args.python.is_file() or not os.access(args.python, os.X_OK):
        raise FileNotFoundError(f"missing executable Python: {args.python}")
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(args.dataset_root)
    s3 = {
        "high": args.s3_root / "high_noise/stage3_le337f/step-816.safetensors",
        "low": args.s3_root / "low_noise/stage3_le337f/step-816.safetensors",
    }
    if not args.dry_run:
        require_equal(
            sha256_file(args.metadata),
            EXPECTED_METADATA_SHA256,
            "curriculum metadata pin",
        )
        require_equal(
            sha256_file(args.curriculum_manifest),
            EXPECTED_CURRICULUM_MANIFEST_SHA256,
            "curriculum manifest pin",
        )
        for noise, path in s3.items():
            require_equal(
                sha256_file(path),
                EXPECTED_S3_SHA256[noise],
                f"S3 {noise} checkpoint pin",
            )


def status_for_phase(phase: Phase) -> tuple[str, str]:
    try:
        phase.gate()
        return "complete", "terminal gate passed"
    except IncompletePhase as error:
        return "incomplete", str(error)
    except Exception as error:
        return "invalid", f"{type(error).__name__}: {error}"


def dry_run_report(phases: list[Phase], paths: PipelinePaths) -> dict[str, Any]:
    return {
        "schema": "biolab-wan22-rdpo-production-dry-run",
        "schema_version": 1,
        "dry_run": True,
        "pair_output_root": str(paths.pair_output_root),
        "train_output_root": str(paths.train_output_root),
        "job_root": str(paths.job_root),
        "schedule": {
            "iter1_reverse_steps": 42,
            "iter2_reverse_steps": 40,
            "iter3_mix_per_root": MIX_PER_ROOT,
            "iter3_pairs": EXPECTED_MIX_PAIRS,
            "world_size": EXPECTED_WORLD_SIZE,
            "fixed_reference": "FineBio Step-2 v5 curriculum S3 step-816",
            "compact_pair_payloads": True,
        },
        "phases": [
            {
                "name": phase.name,
                "command": shlex.join(phase.command),
                "environment": controlled_environment(phase.environment),
            }
            for phase in phases
        ],
    }


def write_status(job_root: Path, state: str, **details: Any) -> None:
    atomic_write_json(
        job_root / "PIPELINE_STATUS.json",
        {
            "schema": "biolab-wan22-rdpo-pipeline-status",
            "schema_version": 1,
            "state": state,
            "updated_at_utc": utc_now(),
            "pid": os.getpid(),
            **details,
        },
    )


def finalize_pipeline(
    phases: list[Phase],
    paths: PipelinePaths,
    args: argparse.Namespace,
    model_provenance: dict[str, Any],
) -> dict[str, Any]:
    receipts: dict[str, dict[str, Any]] = {}
    for phase in phases:
        path = receipt_path(paths.job_root, phase)
        receipt = read_json(path)
        receipts[phase.name] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "phase_fingerprint": receipt["phase_fingerprint"],
            "artifacts": receipt["artifacts"],
            "facts": receipt["facts"],
        }
    final_adapters = {
        noise: file_record(paths.train(3, noise) / "final.safetensors")
        for noise in ("high", "low")
    }
    code = {
        path.name: file_record(path)
        for path in (
            SCRIPT,
            PRODUCTION_LAUNCHER,
            PAIR_LAUNCHER,
            PAIR_SCRIPT,
            TRAIN_LAUNCHER,
            TRAIN_SCRIPT,
            COMMON_SCRIPT,
        )
    }
    payload = {
        "schema": "biolab-wan22-rdpo-production-completion",
        "schema_version": 1,
        "complete": True,
        "paper": "https://arxiv.org/abs/2506.18655",
        "run_name": RUN_NAME,
        "schedule": {
            "iter1": "4895 compact pairs, reverse 42/50, high+low policy training",
            "iter2": "4895 compact pairs from iter1 policies, reverse 40/50, high+low continuation",
            "iter3": "deterministic 2448+2448 mix, high+low continuation",
            "fixed_reference": {
                "high": checkpoint_provenance(
                    args.s3_root / "high_noise/stage3_le337f/step-816.safetensors"
                ),
                "low": checkpoint_provenance(
                    args.s3_root / "low_noise/stage3_le337f/step-816.safetensors"
                ),
            },
            "world_size": EXPECTED_WORLD_SIZE,
            "rank": 128,
            "exact_state_interval": args.state_steps,
            "max_training_states": 2,
        },
        "roots": {
            "pairs": str(paths.pair_output_root),
            "training": str(paths.train_output_root),
            "jobs": str(paths.job_root),
        },
        "source": {
            "metadata": file_record(args.metadata),
            "curriculum_manifest": file_record(args.curriculum_manifest),
            "model_provenance_manifest": {
                **file_record(model_provenance["path"]),
                "content_fingerprint": model_provenance["content_fingerprint"],
                "artifact_count": model_provenance["artifact_count"],
            },
        },
        "phases": receipts,
        "final_adapters": final_adapters,
        "code": code,
    }
    payload["completion_fingerprint"] = canonical_sha256(payload)
    completion_path = paths.job_root / "RDPO_PRODUCTION_COMPLETE.json"
    if completion_path.is_file():
        existing = read_json(completion_path)
        require_equal(
            existing.get("completion_fingerprint"),
            payload["completion_fingerprint"],
            "final completion fingerprint",
        )
        require_equal(existing.get("complete"), True, "final completion status")
        return existing
    result = {**payload, "completed_at_utc": utc_now()}
    atomic_write_json(completion_path, result)
    return result


def run_pipeline(paths: PipelinePaths, args: argparse.Namespace) -> None:
    paths.job_root.mkdir(parents=True, exist_ok=True)
    lock_path = paths.job_root / ".pipeline.lock"
    with lock_path.open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another process holds {lock_path}") from error
        write_status(paths.job_root, "RUNNING", phase="startup")
        try:
            write_status(
                paths.job_root,
                "RUNNING",
                phase="model_provenance_preflight",
            )
            model_provenance = ensure_model_provenance_manifest(args, paths)
            phases = build_phases(args, paths, model_provenance)
            for index, phase in enumerate(phases, start=1):
                if phase.pair_verification_root is not None:
                    write_status(
                        paths.job_root,
                        "RUNNING",
                        phase=f"{phase.name}_pair_verification",
                    )
                    verify_or_write_pair_preflight(paths.job_root, phase)
                if phase.requires_model_provenance:
                    current_provenance = ensure_model_provenance_manifest(args, paths)
                    require_equal(
                        current_provenance,
                        model_provenance,
                        f"{phase.name} model provenance preflight",
                    )
                fingerprint, specification = phase_fingerprint(phase)
                receipt = receipt_path(paths.job_root, phase)
                try:
                    result = phase.gate()
                except IncompletePhase:
                    if receipt.exists():
                        raise IntegrityError(
                            f"{phase.name} has a completion receipt but its gate is incomplete"
                        )
                    write_status(paths.job_root, "RUNNING", phase=phase.name)
                    log_path = paths.job_root / "logs" / f"{index:02d}_{phase.name}.log"
                    run_command(phase, log_path)
                    result = phase.gate()
                    disposition = validate_or_write_receipt(
                        paths.job_root,
                        phase,
                        fingerprint,
                        specification,
                        result,
                    )
                    print(f"[complete] {phase.name} receipt={disposition}", flush=True)
                else:
                    disposition = validate_or_write_receipt(
                        paths.job_root,
                        phase,
                        fingerprint,
                        specification,
                        result,
                    )
                    print(
                        f"[skip] {phase.name} gate=complete receipt={disposition}",
                        flush=True,
                    )
            completion = finalize_pipeline(
                phases,
                paths,
                args,
                model_provenance,
            )
            write_status(
                paths.job_root,
                "COMPLETED",
                completion_manifest=str(
                    paths.job_root / "RDPO_PRODUCTION_COMPLETE.json"
                ),
                completion_fingerprint=completion["completion_fingerprint"],
            )
            print(
                f"RDPO production pipeline complete: "
                f"{paths.job_root / 'RDPO_PRODUCTION_COMPLETE.json'}",
                flush=True,
            )
        except BaseException as error:
            write_status(
                paths.job_root,
                "FAILED",
                error_type=type(error).__name__,
                error=str(error),
            )
            raise


def materialize_model_provenance(
    paths: PipelinePaths, args: argparse.Namespace
) -> None:
    """Create or fully revalidate only the base-model provenance manifest."""

    paths.job_root.mkdir(parents=True, exist_ok=True)
    lock_path = paths.job_root / ".pipeline.lock"
    with lock_path.open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another process holds {lock_path}") from error
        provenance = ensure_model_provenance_manifest(args, paths)
    print(
        json.dumps(
            {
                "schema": "biolab-wan22-rdpo-model-provenance-reference",
                "schema_version": 1,
                "manifest": str(provenance["path"].resolve()),
                "sha256": provenance["sha256"],
                "content_fingerprint": provenance["content_fingerprint"],
                "artifact_count": provenance["artifact_count"],
            },
            indent=2,
            sort_keys=True,
        )
    )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Run the restart-safe FineBio Step-2 -> RDPO paper schedule.",
    )
    result.add_argument(
        "--action",
        choices=("run", "status", "provenance"),
        default="run",
    )
    result.add_argument("--dry-run", action="store_true")
    result.add_argument("--gpus", default="0,1,2,3,4,5")
    result.add_argument("--candidate-count", type=int, default=4)
    result.add_argument("--vram-limit", type=float, default=80.0)
    result.add_argument("--state-steps", type=int, default=25)
    result.add_argument("--python", type=Path, default=Path(sys.executable))
    result.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    result.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    result.add_argument(
        "--curriculum-manifest", type=Path, default=DEFAULT_CURRICULUM_MANIFEST
    )
    result.add_argument("--model-base", type=Path, default=DEFAULT_MODEL_BASE)
    result.add_argument("--s3-root", type=Path, default=DEFAULT_S3_ROOT)
    result.add_argument("--accelerate-config", type=Path, default=ACCELERATE_CONFIG)
    result.add_argument(
        "--pair-output-root", type=Path, default=DEFAULT_PAIR_OUTPUT_ROOT
    )
    result.add_argument(
        "--train-output-root", type=Path, default=DEFAULT_TRAIN_OUTPUT_ROOT
    )
    result.add_argument("--job-root", type=Path, default=DEFAULT_JOB_ROOT)
    return result


def resolve_path_arguments(args: argparse.Namespace) -> None:
    args.python = args.python.expanduser()
    if not args.python.is_absolute():
        args.python = (Path.cwd() / args.python).absolute()
    for name in (
        "dataset_root",
        "metadata",
        "curriculum_manifest",
        "model_base",
        "s3_root",
        "accelerate_config",
        "pair_output_root",
        "train_output_root",
        "job_root",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())


def main() -> None:
    args = parser().parse_args()
    resolve_path_arguments(args)
    paths = PipelinePaths(
        pair_output_root=args.pair_output_root,
        train_output_root=args.train_output_root,
        job_root=args.job_root,
    )
    validate_static_configuration(args, paths)
    if args.dry_run:
        phases = build_phases(
            args,
            paths,
            {
                "path": paths.model_provenance_manifest,
                "sha256": DRY_RUN_PROVENANCE_SHA256,
                "content_fingerprint": None,
                "artifact_count": 0,
            },
        )
        print(json.dumps(dry_run_report(phases, paths), indent=2, sort_keys=True))
        return
    if args.action == "provenance":
        materialize_model_provenance(paths, args)
        return
    if args.action == "status":
        phases = build_phases(
            args,
            paths,
            existing_model_provenance_reference(paths),
        )
        statuses = []
        for phase in phases:
            status, detail = status_for_phase(phase)
            statuses.append({"phase": phase.name, "status": status, "detail": detail})
        print(json.dumps({"phases": statuses}, indent=2))
        return
    run_pipeline(paths, args)


if __name__ == "__main__":
    main()
