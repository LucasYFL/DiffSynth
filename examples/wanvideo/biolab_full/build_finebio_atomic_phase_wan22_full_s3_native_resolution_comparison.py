#!/usr/bin/env python3
"""Build and verify the six-arm FineBio full-weight S3 comparison."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import html
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from examples.wanvideo.biolab_lora import (  # noqa: E402
    build_finebio_atomic_phase_wan22_official_sampler_3seed_comparison as official_builder,
)
from examples.wanvideo.biolab_lora import (  # noqa: E402
    build_finebio_atomic_phase_wan22_step2b_curriculum_s3_native_resolution_comparison as prior_builder,
)

DEFAULT_OUTPUT = (
    REPO / "outputs/finebio_atomic_phase_wan22_full_s3_vs_lora_curriculum_s3_"
    "native_eval_20260807"
)
PRIOR_OUTPUT = (
    REPO / "outputs/finebio_atomic_phase_wan22_step2b_curriculum_s3_vs_step2_vs_"
    "legacy_native_eval_20260801"
)
PRIOR_HASHES = {
    "index.html": "85b06a030eee3f46b8e98a7f705451e4a1889359391d60f3bfaaff9aeecb37ff",
    "review_manifest.json": "a12f4a8c22a9eed3b4e0e05beb2ae250cd899d75244714e47e1b74dd09c45323",
    "report_verification.json": "db234708bdeea66a2daf88f6026088fddcb6927aecdafc0485edc5f36c38d0b3",
}
FULL_ROOT = (
    REPO / "models/train/finebio_step2_v5_512x384_wan22_i2v_a14b_full_zero2_"
    "bf16_6gpu_seed17_length_curriculum_v1"
)
DATASET_ROOT = Path(
    "/workspace/yifu/data/"
    "finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1"
)
METADATA_ROOT = DATASET_ROOT / "curriculum_length_121_161_337_v1"
RECOVERED_EVAL_ROOT = Path(
    "/workspace/yifu/data/finebio_atomic_phase_ltx23_frozen_eval_20_16fps_512x384_v1"
)
RECOVERED_MANIFEST = RECOVERED_EVAL_ROOT / "manifest.json"
RECOVERED_VERIFICATION = RECOVERED_EVAL_ROOT / "verification.json"
RECOVERED_PLAN = RECOVERED_EVAL_ROOT / "dataset_plan.jsonl"
RECOVERED_GROUPS = RECOVERED_EVAL_ROOT / "split_groups.json"
RECOVERED_MEDIA_HASHES = RECOVERED_EVAL_ROOT / "media_sha256.jsonl"
FULL_STAGE_DIRS = {
    expert: FULL_ROOT / expert / "stage3_le337f"
    for expert in ("high_noise", "low_noise")
}
FULL_STAGE2_DIRS = {
    expert: FULL_ROOT / expert / "stage2_le161f"
    for expert in ("high_noise", "low_noise")
}
FULL_CHECKPOINTS = {
    expert: stage / "step-816.safetensors" for expert, stage in FULL_STAGE_DIRS.items()
}
EXPECTED_FULL_SHA256 = {
    "high_noise": "42d9259b5fe352f43cdacadf67aeb23f9393dd2da2e96d7f5e24cc434142ee11",
    "low_noise": "be4e5df8c9c2130ad6e9052246a09d8fd9acc66e437809e4e537d67048b95137",
}
PRIOR_VARIANT_ORDER = (
    "r128_epoch1",
    "curriculum_s3_512",
    "step2_832",
    "r128_epoch2",
    "r256_latest",
)
VARIANT_ORDER = (
    "r128_epoch1",
    "curriculum_s3_512",
    "full_s3_512",
    "step2_832",
    "r128_epoch2",
    "r256_latest",
)
VARIANTS: dict[str, dict[str, Any]] = {}
for name in VARIANT_ORDER:
    if name == "full_s3_512":
        VARIANTS[name] = {
            "origin": "current",
            "role": "primary_full_weight",
            "label": "Full-weight curriculum S3 final · 512×384",
            "short": "Full-weight S3 512",
            "training": (
                "Full BF16 DiT · local step 816 · 1,712 cumulative updates/expert"
            ),
            "native": "generated 512×384 · stretch conditioning",
            "width": 512,
            "height": 384,
            "conditioning": "stretch",
            "color": "#c9d7ff",
        }
    else:
        spec = copy.deepcopy(prior_builder.VARIANTS[name])
        if name == "curriculum_s3_512":
            spec["origin"] = "prior"
            spec["role"] = "primary_lora_curriculum"
        VARIANTS[name] = spec

LANDING_PRIMARY_VARIANTS = (
    "base",
    "curriculum_s3_512",
    "full_s3_512",
)
LANDING_SECONDARY_VARIANTS = (
    "r128_epoch1",
    "step2_832",
    "r128_epoch2",
    "r256_latest",
)
LANDING_VARIANT_ORDER = LANDING_PRIMARY_VARIANTS + LANDING_SECONDARY_VARIANTS
LANDING_VARIANTS = {
    "base": {
        "short": "Base Wan 2.2",
        "label": "Base Wan 2.2 · official sampler",
        "native": "generated 512×384 · no LoRA or full checkpoint",
        "width": 512,
        "height": 384,
        "color": "#dbeaf5",
    },
    **{name: VARIANTS[name] for name in VARIANT_ORDER},
}
LANDING_LABEL_OVERRIDES = {
    "curriculum_s3_512": {
        "label": "LoRA curriculum S3 final · 512×384",
        "short": "LoRA curriculum S3",
    },
    "full_s3_512": {
        "label": "Full-weight curriculum S3 final · 512×384",
        "short": "Full-weight curriculum S3",
    },
}

SEED_OFFSETS = (0, 1, 2)
EXPECTED_SAMPLES = 20
EXPECTED_GENERATED_MP4S = len(VARIANTS) * EXPECTED_SAMPLES * len(SEED_OFFSETS)
EXPECTED_LANDING_GENERATED_PATHS = (
    len(LANDING_VARIANT_ORDER) * EXPECTED_SAMPLES * len(SEED_OFFSETS)
)
EXPECTED_LANDING_VIDEO_ELEMENTS = (1 + len(LANDING_VARIANT_ORDER)) * EXPECTED_SAMPLES
EXPECTED_LANDING_VISIBLE_VIDEO_ELEMENTS = (
    1 + len(LANDING_PRIMARY_VARIANTS)
) * EXPECTED_SAMPLES
EXPECTED_GROUND_TRUTH_MP4S = EXPECTED_SAMPLES
OFFICIAL_SAMPLER = dict(prior_builder.OFFICIAL_SAMPLER)
FROZEN_TILING = dict(prior_builder.FROZEN_TILING)
IDENTITY_FIELDS = prior_builder.IDENTITY_FIELDS
FPS = prior_builder.FPS
SEED_MODULUS = prior_builder.SEED_MODULUS
BENCHMARK_CAVEATS = {
    **prior_builder.BENCHMARK_CAVEATS,
    "full_vs_lora": (
        "Full-weight and LoRA curriculum arms share data, resolution, sampler, "
        "length stages, local step count, and seeds, but differ in trainable "
        "parameterization and optimizer dynamics."
    ),
    "recovered_reference_media": (
        "The 20 deleted historical LTX conditioning/ground-truth files were "
        "regenerated from hash-verified original sources with the exact "
        "planner boundaries and extraction recipe. Their deleted historical "
        "bytes had no recorded hashes, so byte identity to those unavailable "
        "files is not provable."
    ),
}

# Reuse the prior, thoroughly audited native HTML/media implementation with a
# process-local six-arm contract. The prior source and its artifacts are not edited.
prior_builder.VARIANTS = VARIANTS
prior_builder.BENCHMARK_CAVEATS = BENCHMARK_CAVEATS
prior_builder.EXPECTED_GENERATED_MP4S = EXPECTED_GENERATED_MP4S


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(16 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def parse_marker(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for row in path.read_text(encoding="utf-8").splitlines():
        if not row or "=" not in row:
            raise ValueError(f"Malformed marker row in {path}: {row!r}")
        key, value = row.split("=", 1)
        if not key or key in result:
            raise ValueError(f"Duplicate/empty marker key in {path}: {key!r}")
        result[key] = value
    return result


def read_sha_sidecar(path: Path) -> tuple[str, str]:
    rows = [row for row in path.read_text(encoding="utf-8").splitlines() if row]
    if len(rows) != 1 or len(rows[0].split()) != 2:
        raise ValueError(f"Malformed SHA sidecar: {path}")
    digest, name = rows[0].split()
    return digest, name


def validate_prior() -> tuple[dict[str, Any], dict[str, Any]]:
    status = PRIOR_OUTPUT / "status/overall.status"
    if not status.is_file() or status.read_text(encoding="utf-8").strip() != "complete":
        raise ValueError(f"Prior comparison is not complete: {PRIOR_OUTPUT}")
    for name, expected in PRIOR_HASHES.items():
        path = PRIOR_OUTPUT / name
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Prior immutable artifact hash mismatch: {path}")
    report = read_json(PRIOR_OUTPUT / "report_verification.json")
    if (
        report.get("complete") is not True
        or report.get("errors")
        or int(report.get("generated_mp4s_total", 0)) != 300
        or int(report.get("ground_truth_mp4s", 0)) != 20
    ):
        raise ValueError("Prior five-arm report no longer verifies")
    review = read_json(PRIOR_OUTPUT / "review_manifest.json")
    if tuple(review.get("display_order", ())) != PRIOR_VARIANT_ORDER:
        raise ValueError("Prior display order drifted")
    if tuple(review.get("seed_offsets", ())) != SEED_OFFSETS:
        raise ValueError("Prior seed offsets drifted")
    samples = review.get("samples")
    if not isinstance(samples, list) or len(samples) != EXPECTED_SAMPLES:
        raise ValueError("Prior review does not contain exactly 20 samples")
    return review, report


def validate_recovered_sources(
    prior_review: dict[str, Any],
) -> list[dict[str, Any]]:
    artifacts = (
        RECOVERED_MANIFEST,
        RECOVERED_VERIFICATION,
        RECOVERED_PLAN,
        RECOVERED_GROUPS,
        RECOVERED_MEDIA_HASHES,
    )
    for path in artifacts:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Recovered provenance must be a regular file: {path}")
    verification = read_json(RECOVERED_VERIFICATION)
    expected_hashes = {
        "manifest_sha256": sha256_file(RECOVERED_MANIFEST),
        "dataset_plan_sha256": sha256_file(RECOVERED_PLAN),
        "split_groups_sha256": sha256_file(RECOVERED_GROUPS),
        "media_sha256_sha256": sha256_file(RECOVERED_MEDIA_HASHES),
    }
    expected_fields = {
        "complete": True,
        "errors": [],
        "policy_version": "finebio-ltx23-frozen-eval-media-recovery-v1",
        "artifact_origin": "regenerated_from_hash_verified_original_sources",
        "historical_output_byte_identity": (
            "unverifiable_deleted_outputs_had_no_recorded_hashes"
        ),
        "selected_rows": EXPECTED_SAMPLES,
        "samples": {"train": 10, "test": 10},
        "dimensions": [512, 384],
        "fps": 16.0,
    }
    bad = {
        key: (verification.get(key), value)
        for key, value in {**expected_fields, **expected_hashes}.items()
        if verification.get(key) != value
    }
    extraction = verification.get("extraction", {})
    if (
        extraction.get("frame_zero_jpeg_exact_replay") is not True
        or extraction.get("regular_files_only") is not True
    ):
        bad["extraction"] = extraction
    source_authority = str(DATASET_ROOT / "source_media_sha256.jsonl")
    if verification.get("authorities_sha256", {}).get(source_authority) != (
        "06602e38cff1b68940b3a1003294b5784959a7052ccc0fa90b8ce1a8952ab31b"
    ):
        bad["source_media_authority"] = verification.get("authorities_sha256", {}).get(
            source_authority
        )
    if bad:
        raise ValueError(f"Recovered frozen evaluation media do not verify: {bad}")
    recovered = read_json(RECOVERED_MANIFEST)
    if (
        not isinstance(recovered, list)
        or len(recovered) != EXPECTED_SAMPLES
        or len({row["clip_id"] for row in recovered}) != EXPECTED_SAMPLES
    ):
        raise ValueError("Recovered manifest must contain 20 unique rows")
    prior_by_clip = {row["clip_id"]: row for row in prior_review["samples"]}
    if set(prior_by_clip) != {row["clip_id"] for row in recovered}:
        raise ValueError("Recovered clip IDs differ from the prior frozen review")
    path_fields = {"input_image", "ground_truth"}
    for row in recovered:
        prior = prior_by_clip[row["clip_id"]]
        bad = {
            field: (row.get(field), prior.get(field))
            for field in IDENTITY_FIELDS
            if field not in path_fields and row.get(field) != prior.get(field)
        }
        if bad:
            raise ValueError(f"{row['clip_id']}: recovered identity drift: {bad}")
        for field in path_fields:
            declared = Path(row[field])
            path = declared.resolve()
            if (
                declared.is_symlink()
                or not declared.is_file()
                or declared != path
                or not path.is_relative_to(RECOVERED_EVAL_ROOT)
            ):
                raise ValueError(f"{row['clip_id']}: invalid recovered {field}: {path}")
    return recovered


def rebase_prior_sources(
    prior_review: dict[str, Any], recovered: list[dict[str, Any]]
) -> None:
    recovered_by_clip = {row["clip_id"]: row for row in recovered}
    for row in prior_review["samples"]:
        source = recovered_by_clip[row["clip_id"]]
        row["input_image"] = source["input_image"]
        row["ground_truth"] = source["ground_truth"]


def validate_full_stage(expert: str) -> dict[str, Any]:
    stage = FULL_STAGE_DIRS[expert]
    predecessor = FULL_STAGE2_DIRS[expert]
    checkpoint = FULL_CHECKPOINTS[expert]
    final_link = stage / "final.safetensors"
    marker_path = stage / "COMPLETED"
    sidecar_path = stage / "final.safetensors.sha256"
    predecessor_checkpoint = predecessor / "step-637.safetensors"
    predecessor_marker_path = predecessor / "COMPLETED"
    predecessor_sidecar_path = predecessor / "final.safetensors.sha256"
    training_args_path = stage / "training_args.json"
    for required in (
        checkpoint,
        final_link,
        marker_path,
        sidecar_path,
        predecessor_checkpoint,
        predecessor_marker_path,
        predecessor_sidecar_path,
        training_args_path,
    ):
        if not required.is_file():
            raise FileNotFoundError(required)
    if final_link.resolve() != checkpoint.resolve():
        raise ValueError(f"Final checkpoint symlink drifted: {final_link}")

    noise = expert.removesuffix("_noise")
    predecessor_marker = parse_marker(predecessor_marker_path)
    expected_predecessor = {
        "completion_version": "1",
        "training_mode": "full_weight",
        "trainable_precision": "bf16",
        "noise_stage": noise,
        "curriculum_stage": "2",
        "curriculum_max_frames": "161",
        "optimizer_steps": "637",
        "final_checkpoint": "step-637.safetensors",
        "complete_training_state": "not_saved",
    }
    bad = {
        key: (predecessor_marker.get(key), value)
        for key, value in expected_predecessor.items()
        if predecessor_marker.get(key) != value
    }
    if bad:
        raise ValueError(f"{predecessor_marker_path}: predecessor mismatch: {bad}")
    predecessor_actual = sha256_file(predecessor_checkpoint)
    predecessor_sidecar_hash, predecessor_sidecar_name = read_sha_sidecar(
        predecessor_sidecar_path
    )
    if (
        predecessor_sidecar_name != predecessor_checkpoint.name
        or predecessor_sidecar_hash != predecessor_actual
        or predecessor_marker.get("final_checkpoint_sha256") != predecessor_actual
    ):
        raise ValueError(f"Full {expert} S2 checkpoint provenance mismatch")

    marker = parse_marker(marker_path)
    expected_marker = {
        "completion_version": "1",
        "training_mode": "full_weight",
        "trainable_precision": "bf16",
        "noise_stage": noise,
        "curriculum_stage": "3",
        "curriculum_max_frames": "337",
        "optimizer_steps": "816",
        "optimizer_param_group_max_numel": "500000000",
        "final_checkpoint": "step-816.safetensors",
        "complete_training_state": "not_saved",
    }
    bad = {
        key: (marker.get(key), value)
        for key, value in expected_marker.items()
        if marker.get(key) != value
    }
    if bad:
        raise ValueError(f"{marker_path}: completion mismatch: {bad}")
    if marker.get("warm_start_checkpoint_sha256") != predecessor_actual:
        raise ValueError(f"{marker_path}: S3 warm start does not bind S2")
    actual = sha256_file(checkpoint)
    sidecar_hash, sidecar_name = read_sha_sidecar(sidecar_path)
    if (
        sidecar_name != checkpoint.name
        or sidecar_hash != actual
        or marker.get("final_checkpoint_sha256") != actual
        or actual != EXPECTED_FULL_SHA256[expert]
    ):
        raise ValueError(f"Full {expert} S3 checkpoint SHA mismatch")

    args = read_json(training_args_path)
    boundaries = (0.0, 0.358) if noise == "high" else (0.358, 1.0)
    expected_args = {
        "width": 512,
        "height": 384,
        "num_frames": 337,
        "frame_bucketed_sampling": True,
        "trainable_models": "dit",
        "learning_rate": 1e-6,
        "true_constant_lr": True,
        "optimizer_param_group_max_numel": 500000000,
        "min_timestep_boundary": boundaries[0],
        "max_timestep_boundary": boundaries[1],
        "dataset_metadata_path": str(METADATA_ROOT / "metadata_train_le337.csv"),
        "validation_dataset_metadata_path": str(
            METADATA_ROOT / "metadata_validation_fixed48.csv"
        ),
        "resume_from_checkpoint": str(predecessor / "final.safetensors"),
        "output_path": str(stage),
        "lora_base_model": None,
        "lora_checkpoint": None,
        "preset_lora_model": None,
        "preset_lora_path": None,
        "fp8_models": None,
        "save_training_state": False,
        "fail_on_nonfinite_loss": True,
    }
    bad_args = {
        key: (args.get(key), value)
        for key, value in expected_args.items()
        if args.get(key) != value
    }
    if bad_args:
        raise ValueError(f"{training_args_path}: full-training mismatch: {bad_args}")
    model_pattern = (
        f"Wan-AI/Wan2.2-I2V-A14B:{expert}_model/"
        "diffusion_pytorch_model*.safetensors,"
        "Wan-AI/Wan2.2-I2V-A14B:models_t5_umt5-xxl-enc-bf16.pth,"
        "Wan-AI/Wan2.2-I2V-A14B:Wan2.1_VAE.pth"
    )
    if args.get("model_id_with_origin_paths") != model_pattern:
        raise ValueError(f"{training_args_path}: base model binding drifted")
    return {
        "path": str(checkpoint.resolve()),
        "sha256": actual,
        "completion_marker": str(marker_path.resolve()),
        "completion": marker,
        "training_args": str(training_args_path.resolve()),
        "warm_start": {
            "path": str(predecessor_checkpoint.resolve()),
            "sha256": predecessor_actual,
            "completion_marker": str(predecessor_marker_path.resolve()),
        },
        "local_optimizer_steps": 816,
        "cumulative_optimizer_steps": 1712,
        "training_resolution": [512, 384],
        "training_mode": "full_weight",
        "trainable_precision": "bf16",
    }


def validate_full_checkpoints() -> dict[str, Any]:
    result = {
        expert: validate_full_stage(expert) for expert in ("high_noise", "low_noise")
    }
    for field in ("metadata_sha256", "validation_metadata_sha256"):
        if result["high_noise"]["completion"].get(field) != result["low_noise"][
            "completion"
        ].get(field):
            raise ValueError(f"Full high/low {field} mismatch")
    return result


def read_checksum_tsv(path: Path) -> dict[Path, str]:
    rows = [row for row in path.read_text(encoding="utf-8").splitlines() if row]
    if not rows or rows[0].split("\t") != ["sha256", "path"]:
        raise ValueError(f"Malformed checksum TSV: {path}")
    result: dict[Path, str] = {}
    for row in rows[1:]:
        fields = row.split("\t")
        if len(fields) != 2:
            raise ValueError(f"Malformed checksum row: {row!r}")
        digest, raw_path = fields
        resolved = Path(raw_path).expanduser().resolve()
        if resolved in result:
            raise ValueError(f"Duplicate checkpoint in {path}: {resolved}")
        result[resolved] = digest
    return result


def validate_output_checkpoint_bindings(
    output: Path, provenance: dict[str, Any]
) -> None:
    expected = {
        Path(record["path"]).resolve(): record["sha256"]
        for record in provenance.values()
    }
    observed = read_checksum_tsv(output / "checkpoint_sha256.tsv")
    if observed != expected:
        raise ValueError("Output checksum TSV does not exactly bind both full experts")


def batch_root(output: Path, offset: int) -> Path:
    return output / "full_s3_512" / f"seed_offset_{offset:02d}"


def checked_full_batch(
    output: Path, offset: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = batch_root(output, offset)
    required = tuple(
        root / name
        for name in (
            "verification.json",
            "generation_config.json",
            "manifest.json",
            "GENERATION_COMPLETE.json",
        )
    )
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete full generation batch: {missing}")
    report = read_json(root / "verification.json")
    if (
        report.get("complete") is not True
        or report.get("errors")
        or int(report.get("wan_full_weight_videos", 0)) != EXPECTED_SAMPLES
    ):
        raise ValueError(f"Unverified full generation batch: {root}")
    config = read_json(root / "generation_config.json")
    generation = config.get("generation", {})
    expected_generation = {
        **OFFICIAL_SAMPLER,
        **FROZEN_TILING,
        "width": 512,
        "height": 384,
        "conditioning_image_policy": "stretch",
        "framewise_decoding": False,
    }
    bad = {
        key: (generation.get(key), value)
        for key, value in expected_generation.items()
        if generation.get(key) != value
    }
    if bad:
        raise ValueError(f"{root}: generation contract drift: {bad}")
    if config.get("lora") is not None:
        raise ValueError(f"{root}: full inference unexpectedly declares LoRA")
    expected_full = {
        "high_noise": str(FULL_CHECKPOINTS["high_noise"].resolve()),
        "low_noise": str(FULL_CHECKPOINTS["low_noise"].resolve()),
    }
    if config.get("full_weight") != expected_full:
        raise ValueError(f"{root}: exact full-checkpoint pair mismatch")
    if config.get("model", {}).get("variant") != "FineBio atomic-phase full weight":
        raise ValueError(f"{root}: wrong model variant")
    if int(config.get("seed_protocol", {}).get("offset", -1)) != offset:
        raise ValueError(f"{root}: seed offset mismatch")
    if config.get("source_manifest") != str(RECOVERED_MANIFEST.resolve()):
        raise ValueError(f"{root}: recovered source manifest mismatch")
    if config.get("source_verification") != str(RECOVERED_VERIFICATION.resolve()):
        raise ValueError(f"{root}: recovered source verification mismatch")
    rows = read_json(root / "manifest.json")
    if (
        len(rows) != EXPECTED_SAMPLES
        or len({row["clip_id"] for row in rows}) != EXPECTED_SAMPLES
    ):
        raise ValueError(f"{root}: manifest size/identity mismatch")
    return rows, config


def validate_launch_matrix(output: Path) -> list[dict[str, str]]:
    path = output / "launch_matrix.tsv"
    columns = [
        "variant",
        "seed_offset",
        "rank",
        "world_size",
        "gpu",
        "width",
        "height",
        "conditioning_policy",
        "tile_size",
        "tile_stride",
        "framewise_decoding",
        "steps",
        "cfg",
        "boundary",
        "sigma_shift",
        "quality",
        "high_full",
        "low_full",
        "output",
    ]
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != columns:
            raise ValueError(f"Malformed launch matrix columns: {reader.fieldnames}")
        rows = list(reader)
    if len(rows) != 6:
        raise ValueError(f"Launch matrix must contain six workers, got {len(rows)}")
    observed: set[tuple[int, int]] = set()
    for row in rows:
        key = (int(row["seed_offset"]), int(row["rank"]))
        if key in observed or key[0] not in SEED_OFFSETS or key[1] not in (0, 1):
            raise ValueError(f"Unexpected/duplicate launch row: {key}")
        observed.add(key)
        offset, rank = key
        expected = {
            "variant": "full_s3_512",
            "world_size": "2",
            "gpu": str(offset * 2 + rank),
            "width": "512",
            "height": "384",
            "conditioning_policy": "stretch",
            "tile_size": "30,52",
            "tile_stride": "15,26",
            "framewise_decoding": "false",
            "steps": "40",
            "cfg": "3.5",
            "boundary": "0.9",
            "sigma_shift": "5",
            "quality": "9",
            "high_full": str(FULL_CHECKPOINTS["high_noise"].resolve()),
            "low_full": str(FULL_CHECKPOINTS["low_noise"].resolve()),
            "output": str(batch_root(output, offset).resolve()),
        }
        bad = {
            name: (row.get(name), value)
            for name, value in expected.items()
            if row.get(name) != value
        }
        if bad:
            raise ValueError(f"{key}: launch matrix drift: {bad}")
    if observed != {(offset, rank) for offset in SEED_OFFSETS for rank in (0, 1)}:
        raise ValueError("Launch matrix is missing a seed/rank pair")
    return rows


def assemble_rows(
    output: Path,
    prior_review: dict[str, Any],
    recovered: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    review = copy.deepcopy(prior_review)
    rebase_prior_sources(review, recovered)
    rows = review["samples"]
    by_clip = {row["clip_id"]: row for row in rows}
    if len(by_clip) != EXPECTED_SAMPLES:
        raise ValueError("Prior review has duplicate clip IDs")
    configs: dict[int, dict[str, Any]] = {}
    for offset in SEED_OFFSETS:
        full_rows, config = checked_full_batch(output, offset)
        configs[offset] = config
        full_by_clip = {row["clip_id"]: row for row in full_rows}
        if set(full_by_clip) != set(by_clip):
            raise ValueError(f"Full offset {offset} clip IDs differ from prior review")
        for clip_id, item in by_clip.items():
            row = full_by_clip[clip_id]
            for field in IDENTITY_FIELDS:
                if row[field] != item[field]:
                    raise ValueError(
                        f"{clip_id}/{offset}: identity mismatch in {field}"
                    )
            expected_seed = (int(item["seed"]) + offset) % SEED_MODULUS
            actual_seed = int(row.get("wan_seed", row["seed"]))
            if actual_seed != expected_seed:
                raise ValueError(f"{clip_id}/{offset}: effective seed mismatch")
            if offset and int(row.get("seed_offset", -1)) != offset:
                raise ValueError(f"{clip_id}/{offset}: missing seed provenance")
            if (
                int(row["wan_width"]) != 512
                or int(row["wan_height"]) != 384
                or int(row["wan_num_frames"]) != int(item["num_frames"])
                or abs(float(row["wan_fps"]) - FPS) > 0.01
            ):
                raise ValueError(f"{clip_id}/{offset}: shape/time mismatch")
            video = Path(row["wan_video"]).expanduser().resolve()
            if not video.is_file() or not video.is_relative_to(
                batch_root(output, offset).resolve()
            ):
                raise ValueError(f"{clip_id}/{offset}: invalid full video origin")
            videos = item["videos"][str(offset)]
            if set(videos) != set(PRIOR_VARIANT_ORDER):
                raise ValueError(f"{clip_id}/{offset}: prior arm set drifted")
            videos["full_s3_512"] = str(video)
            if set(videos) != set(VARIANT_ORDER):
                raise AssertionError(videos)
    canonical_negative = prior_review["generation"]["negative_prompt"]
    for offset, config in configs.items():
        if config["generation"].get("negative_prompt") != canonical_negative:
            raise ValueError(f"Full offset {offset}: negative prompt drifted")
    return rows, configs


def checked_base_videos(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, str]], dict[str, Any], dict[str, Any]]:
    """Validate the existing fair Base arm without changing the six-arm review."""
    expected_by_clip = {row["clip_id"]: row for row in rows}
    if len(expected_by_clip) != EXPECTED_SAMPLES:
        raise ValueError("Landing-page source rows contain duplicate clip IDs")
    base_videos = {clip_id: {} for clip_id in expected_by_clip}
    receipts: dict[str, Any] = {}
    reference_generation: dict[str, Any] | None = None
    identity_fields = tuple(
        field
        for field in IDENTITY_FIELDS
        if field not in {"input_image", "ground_truth"}
    )
    for offset in SEED_OFFSETS:
        archived, config = official_builder.checked_batch("base", offset)
        archived_by_clip = {row["clip_id"]: row for row in archived}
        if set(archived_by_clip) != set(expected_by_clip):
            raise ValueError(
                f"Base offset {offset}: clip IDs differ from six-arm review"
            )
        if config.get("lora") is not None or "base" not in str(
            config.get("model", {}).get("variant", "")
        ):
            raise ValueError(f"Base offset {offset}: configuration is not base mode")
        generation = config["generation"]
        if reference_generation is None:
            reference_generation = generation
        elif generation != reference_generation:
            raise ValueError("Base generation settings differ across seed offsets")
        root = official_builder.batch_root("base", offset).resolve()
        for clip_id, expected in expected_by_clip.items():
            row = archived_by_clip[clip_id]
            for field in identity_fields:
                if row[field] != expected[field]:
                    raise ValueError(
                        f"{clip_id}: base/{offset} identity mismatch in {field}"
                    )
            for field in ("input_image", "ground_truth"):
                if Path(row[field]).name != Path(expected[field]).name:
                    raise ValueError(
                        f"{clip_id}: base/{offset} recovered {field} identity mismatch"
                    )
            effective_seed = (int(expected["seed"]) + offset) % SEED_MODULUS
            if int(row.get("wan_seed", row["seed"])) != effective_seed:
                raise ValueError(f"{clip_id}: base/{offset} effective seed mismatch")
            if offset and int(row.get("seed_offset", -1)) != offset:
                raise ValueError(f"{clip_id}: base/{offset} missing seed provenance")
            if (
                int(row["wan_width"]) != 512
                or int(row["wan_height"]) != 384
                or int(row["wan_num_frames"]) != int(expected["num_frames"])
                or abs(float(row["wan_fps"]) - FPS) > 0.01
            ):
                raise ValueError(f"{clip_id}: base/{offset} shape/time mismatch")
            video = Path(row["wan_video"]).expanduser().resolve()
            if not video.is_file() or not video.is_relative_to(root):
                raise ValueError(f"{clip_id}: base/{offset} invalid video origin")
            base_videos[clip_id][str(offset)] = str(video)
        receipts[str(offset)] = {
            "root": str(root),
            "manifest_sha256": sha256_file(root / "manifest.json"),
            "verification_sha256": sha256_file(root / "verification.json"),
            "generation_config_sha256": sha256_file(root / "generation_config.json"),
            "videos": len(archived),
        }
    if reference_generation is None:
        raise AssertionError("No Base generation configuration was loaded")
    return base_videos, reference_generation, receipts


def relative(page: Path, path: str | Path) -> str:
    value = os.path.relpath(Path(path), page.parent).replace(os.sep, "/")
    return html.escape(value, quote=True)


def landing_generated_figure(
    page: Path,
    row: dict[str, Any],
    base_videos: dict[str, dict[str, str]],
    variant: str,
    primary: bool,
) -> str:
    spec = LANDING_VARIANTS[variant]
    copy_spec = LANDING_LABEL_OVERRIDES.get(variant, spec)
    paths = (
        base_videos[row["clip_id"]]
        if variant == "base"
        else {
            str(offset): row["videos"][str(offset)][variant] for offset in SEED_OFFSETS
        }
    )
    source_attributes = " ".join(
        f'data-src-{offset}="{relative(page, paths[str(offset)])}"'
        for offset in SEED_OFFSETS
    )
    kind = "primary-generated" if primary else "secondary-generated"
    preload = "metadata" if primary else "none"
    return f"""<figure class="generated variant-{variant}" data-variant="{variant}" style="--label-color:{spec["color"]}">
<figcaption title="{html.escape(copy_spec["label"], quote=True)}">{html.escape(copy_spec["short"])}</figcaption>
<video class="seeded {kind}" controls muted loop playsinline preload="{preload}" data-variant="{variant}" {source_attributes} data-active-offset="0"><source src="{relative(page, paths["0"])}" type="video/mp4"></video></figure>"""


def landing_document(
    page: Path,
    rows: list[dict[str, Any]],
    base_videos: dict[str, dict[str, str]],
) -> str:
    sections: list[str] = []
    for split in ("train", "test"):
        cards: list[str] = []
        for row in (candidate for candidate in rows if candidate["split"] == split):
            original = relative(page, row["ground_truth"])
            condition = relative(page, row["input_image"])
            primary = "".join(
                landing_generated_figure(page, row, base_videos, variant, True)
                for variant in LANDING_PRIMARY_VARIANTS
            )
            secondary = "".join(
                landing_generated_figure(page, row, base_videos, variant, False)
                for variant in LANDING_SECONDARY_VARIANTS
            )
            seed_attributes = " ".join(
                f'data-seed-{offset}="{row["effective_seeds"][str(offset)]}"'
                for offset in SEED_OFFSETS
            )
            cards.append(
                f"""<article class="sample {split}" data-clip="{html.escape(row["clip_id"], quote=True)}">
<header><h3>{html.escape(row["clip_id"])}</h3><dl><dt>source</dt><dd>{html.escape(row["source_video_id"])}</dd>
<dt>seed</dt><dd class="effective-seed" {seed_attributes}>{row["effective_seeds"]["0"]}</dd>
<dt>shape</dt><dd>512×384 · {row["num_frames"]}f @ {FPS:g}fps</dd><dt>protocol</dt><dd>{html.escape(row["protocol_title"])}</dd>
<dt>step</dt><dd>{row["step_order"]}/{row["total_steps"]}</dd><dt>phase</dt><dd>{row["phase_index"]}/{row["phase_count"]}</dd></dl></header>
<div class="grid primary-grid"><figure class="original" data-variant="original" style="--label-color:#ececec"><figcaption>Original clip</figcaption>
<video class="original-video" controls muted loop playsinline preload="metadata"><source src="{original}" type="video/mp4"></video></figure>{primary}</div>
<details class="additional-baselines"><summary>Additional baselines · Step-2 and legacy checkpoints</summary><div class="grid secondary-grid">{secondary}</div></details>
<details class="prompt-details"><summary>Conditioning frame and exact shared prompt</summary><img class="conditioning" src="{condition}" loading="lazy" alt="conditioning frame for {html.escape(row["clip_id"], quote=True)}"><p><strong>{row["atomic_actions"]} atomic annotations · {row["prompt_words"]} words</strong></p><pre>{html.escape(row["prompt"])}</pre></details></article>"""
            )
        sections.append(
            f'<section id="{split}"><h2>{split.title()} · {len(cards)} samples</h2>{"".join(cards)}</section>'
        )
    caveats = "".join(
        f"<li>{html.escape(value)}</li>" for value in BENCHMARK_CAVEATS.values()
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FineBio Wan2.2 · full-weight versus LoRA</title><style>
:root{{--ink:#172019;--muted:#637068;--line:#d7ddd8;--paper:#fff;--wash:#f2f5f1}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--wash);color:var(--ink);font-family:Inter,ui-sans-serif,system-ui,sans-serif}}main{{width:min(2200px,calc(100% - 28px));margin:24px auto 50px}}
.notice{{background:#eef7ff;border:1px solid #a9cce4;border-radius:10px;line-height:1.5;padding:12px;max-width:1750px}}nav{{display:flex;flex-wrap:wrap;gap:10px;margin:16px 0;align-items:center}}nav a,nav button{{background:#fff;border:1px solid var(--line);border-radius:999px;color:var(--ink);font:inherit;padding:7px 13px;text-decoration:none}}nav button{{cursor:pointer}}nav button[aria-pressed="true"]{{background:#172019;color:#fff}}#seed-status{{color:var(--muted);font-size:12px;font-weight:700}}
.methodology{{background:#fff;border:1px solid var(--line);border-radius:10px;margin:12px 0;padding:10px 12px;max-width:1750px}}.methodology p,.methodology li{{line-height:1.5}}.sample{{background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:14px;margin:17px 0;box-shadow:0 3px 14px #19251c0c}}header{{display:flex;align-items:baseline;justify-content:space-between;gap:12px;flex-wrap:wrap}}h3{{font-size:16px;margin:0}}
dl{{display:grid;grid-template-columns:repeat(3,auto auto);gap:4px 8px;font-size:12px;margin:0}}dt{{color:var(--muted)}}dd{{font-weight:700;margin:0}}.grid{{display:grid;grid-template-columns:repeat(4,minmax(250px,1fr));gap:10px;margin-top:12px}}
figure{{background:#101310;border:1px solid var(--line);border-radius:8px;overflow:hidden;margin:0}}figcaption{{background:var(--label-color);font-size:12px;font-weight:750;min-height:36px;padding:8px 9px}}video{{aspect-ratio:4/3;background:#0d100e;display:block;object-fit:contain;width:100%}}details{{margin-top:12px}}summary{{cursor:pointer;font-weight:700}}.conditioning{{background:#111;display:block;margin-top:10px;max-height:240px;max-width:320px;object-fit:contain}}pre{{background:#edf1ec;border-radius:7px;line-height:1.45;padding:11px;white-space:pre-wrap}}.additional-baselines{{border-top:1px solid var(--line);padding-top:10px}}
@media(max-width:1100px){{.grid{{grid-template-columns:repeat(2,minmax(250px,1fr))}}}}@media(max-width:650px){{.grid{{grid-template-columns:1fr}}dl{{grid-template-columns:auto 1fr}}}}</style></head>
<body><main><h1>FineBio Wan2.2: full-weight versus LoRA curriculum S3</h1><p class="notice"><strong>Frozen 20-sample comparison: 10 train and 10 held out.</strong> Original, Base Wan 2.2, LoRA curriculum S3, and full-weight curriculum S3 form the primary row. Choose one matched seed at a time; Step-2 and legacy checkpoints remain available under each card.</p>
<nav><a href="#train">Train</a><a href="#test">Test</a><button class="seed-button" type="button" data-seed-offset="0" aria-pressed="true">Seed 1</button><button class="seed-button" type="button" data-seed-offset="1" aria-pressed="false">Seed 2</button><button class="seed-button" type="button" data-seed-offset="2" aria-pressed="false">Seed 3</button><span id="seed-status">Showing seed offset 0</span><a href="extended_matrix.html">Extended native matrix</a><a href="visual_audit_storyboards/index.html">Storyboards</a><a href="temporal_diagnostics/temporal_diagnostics_summary.json">Diagnostics</a></nav>
<details class="methodology"><summary>Methodology, provenance, and caveats</summary><p>The primary page follows the earlier responsive epoch-comparison layout. Base Wan 2.2 is a supplemental fair-sampler arm; the certified six-arm benchmark and all three seeds remain in the extended native matrix. Media are linked in place and are never copied, cropped, or transcoded for this page.</p><ul>{caveats}</ul></details>{"".join(sections)}</main><script>
function activateVideo(video,offset){{const source=video.querySelector('source');const next=video.getAttribute('data-src-'+offset);if(!next||source.getAttribute('src')===next)return;video.pause();source.setAttribute('src',next);video.load();}}
function selectSeed(offset){{document.querySelectorAll('.seed-button').forEach(button=>button.setAttribute('aria-pressed',String(Number(button.getAttribute('data-seed-offset'))===offset)));document.getElementById('seed-status').textContent='Showing seed offset '+offset;document.querySelectorAll('.effective-seed').forEach(value=>value.textContent=value.getAttribute('data-seed-'+offset));document.querySelectorAll('video.seeded').forEach(video=>{{video.setAttribute('data-active-offset',String(offset));const details=video.closest('details.additional-baselines');if(!details||details.open)activateVideo(video,offset);}});}}
document.querySelectorAll('.seed-button').forEach(button=>button.addEventListener('click',()=>selectSeed(Number(button.getAttribute('data-seed-offset')))));document.querySelectorAll('details.additional-baselines').forEach(details=>details.addEventListener('toggle',()=>{{if(details.open)details.querySelectorAll('video.seeded').forEach(video=>activateVideo(video,Number(video.getAttribute('data-active-offset'))));}}));
</script></body></html>"""


def validate_landing_html(
    page: Path,
    rows: list[dict[str, Any]],
    base_videos: dict[str, dict[str, str]],
) -> dict[str, Any]:
    text = page.read_text(encoding="utf-8") if page.is_file() else ""
    errors: list[str] = []
    checks = {
        "sample_cards": (text.count('data-clip="'), EXPECTED_SAMPLES),
        "video_elements": (text.count("<video "), EXPECTED_LANDING_VIDEO_ELEMENTS),
        "original_elements": (text.count('class="original-video"'), EXPECTED_SAMPLES),
        "primary_generated_elements": (
            text.count('class="seeded primary-generated"'),
            len(LANDING_PRIMARY_VARIANTS) * EXPECTED_SAMPLES,
        ),
        "secondary_generated_elements": (
            text.count('class="seeded secondary-generated"'),
            len(LANDING_SECONDARY_VARIANTS) * EXPECTED_SAMPLES,
        ),
        "seed_controls": (text.count('class="seed-button"'), len(SEED_OFFSETS)),
        "conditioning_images": (text.count('class="conditioning"'), EXPECTED_SAMPLES),
    }
    for name, (actual, expected) in checks.items():
        if actual != expected:
            errors.append(f"Landing {name} {actual} != {expected}")
    required = (
        "grid-template-columns:repeat(4,minmax(250px,1fr))",
        "@media(max-width:1100px)",
        "@media(max-width:650px)",
        "extended_matrix.html",
        "data-src-0",
        "data-src-1",
        "data-src-2",
        "aria-pressed",
    )
    for token in required:
        if token not in text:
            errors.append(f"Landing page lacks required contract token: {token}")
    declared: set[str] = set()
    for row in rows:
        clip = html.escape(row["clip_id"], quote=True)
        marker = f'data-clip="{clip}"'
        start = text.find(marker)
        stop = text.find("</article>", start)
        if start < 0 or stop < 0:
            errors.append(f"{row['clip_id']}: landing card is absent")
            continue
        card = text[start:stop]
        expected_order = ("original",) + LANDING_VARIANT_ORDER
        positions = [
            card.find(f'data-variant="{variant}"') for variant in expected_order
        ]
        if any(position < 0 for position in positions) or positions != sorted(
            positions
        ):
            errors.append(f"{row['clip_id']}: landing variant order mismatch")
        condition = relative(page, row["input_image"])
        ground_truth = relative(page, row["ground_truth"])
        if card.count(f'src="{condition}"') != 1:
            errors.append(f"{row['clip_id']}: conditioning path mismatch")
        if card.count(f'<source src="{ground_truth}"') != 1:
            errors.append(f"{row['clip_id']}: ground-truth path mismatch")
        seed_token = " ".join(
            f'data-seed-{offset}="{row["effective_seeds"][str(offset)]}"'
            for offset in SEED_OFFSETS
        )
        if card.count(seed_token) != 1:
            errors.append(f"{row['clip_id']}: effective-seed header mismatch")
        for variant in LANDING_VARIANT_ORDER:
            paths = (
                base_videos[row["clip_id"]]
                if variant == "base"
                else {
                    str(offset): row["videos"][str(offset)][variant]
                    for offset in SEED_OFFSETS
                }
            )
            path_token = " ".join(
                f'data-src-{offset}="{relative(page, paths[str(offset)])}"'
                for offset in SEED_OFFSETS
            )
            identity = f'data-variant="{variant}" {path_token}'
            if card.count(identity) != 1:
                errors.append(f"{row['clip_id']}: {variant} seed-path mapping mismatch")
            declared.update(str(Path(value).resolve()) for value in paths.values())
    if len(declared) != EXPECTED_LANDING_GENERATED_PATHS:
        errors.append(
            f"Landing generated-path union {len(declared)} != "
            f"{EXPECTED_LANDING_GENERATED_PATHS}"
        )
    return {
        "complete": not errors,
        "errors": errors,
        **{name: actual for name, (actual, _) in checks.items()},
        "default_visible_video_elements": EXPECTED_LANDING_VISIBLE_VIDEO_ELEMENTS,
        "declared_generated_paths": len(declared),
        "seed_offsets": list(SEED_OFFSETS),
        "primary_variant_order": ["original", *LANDING_PRIMARY_VARIANTS],
        "secondary_variant_order": list(LANDING_SECONDARY_VARIANTS),
    }


def write_text_atomic(path: Path, value: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def write_extended_html(output: Path, rows: list[dict[str, Any]]) -> Path:
    generated = prior_builder.write_html(output, rows)
    text = generated.read_text(encoding="utf-8")
    replacements = {
        "FineBio Wan2.2 · Step-2b curriculum S3 comparison": (
            "FineBio Wan2.2 · full-weight versus LoRA curriculum S3 comparison"
        ),
        "FineBio Wan2.2: Step-2b curriculum S3 comparison": (
            "FineBio Wan2.2: full-weight versus LoRA curriculum S3 comparison"
        ),
        "This report shows 300 generated MP4s (5 arms × 20 conditions × 3 seeds) plus 20 ground-truth MP4s.": (
            "This report shows 360 generated MP4s (6 arms × 20 conditions × 3 seeds) plus 20 ground-truth MP4s."
        ),
        "The final Step-2b arm is local stage step 816 after 1,712 cumulative updates per expert and uses matched high/low S3 checkpoints.": (
            "The full-weight and LoRA curriculum arms both use matched high/low S3 checkpoints at local stage step 816 after 1,712 cumulative updates per expert."
        ),
        "The new 512×384 arm uses stretch conditioning; Step-2 832 uses fit-black.": (
            "Both curriculum S3 arms use 512×384 stretch conditioning; Step-2 832 uses fit-black."
        ),
    }
    for old, new in replacements.items():
        if old not in text:
            raise ValueError(f"Native report template drifted: {old}")
        text = text.replace(old, new)
    page = output / "extended_matrix.html"
    write_text_atomic(page, text)
    return page


def write_html(
    output: Path,
    rows: list[dict[str, Any]],
    base_videos: dict[str, dict[str, str]],
) -> tuple[Path, Path]:
    extended = write_extended_html(output, rows)
    page = output / "index.html"
    write_text_atomic(page, landing_document(page, rows, base_videos))
    return page, extended


def write_canonical_json(path: Path, value: Any) -> None:
    """Preserve byte-stable canonical inputs once storyboards bind their hashes."""
    if path.is_file():
        if read_json(path) != value:
            raise ValueError(f"Refusing to rewrite drifted canonical artifact: {path}")
        return
    prior_builder.write_json(path, value)


def audit_existing_sources() -> None:
    review, report = validate_prior()
    recovered = validate_recovered_sources(review)
    rebase_prior_sources(review, recovered)
    media = prior_builder.verify_media(review["samples"], PRIOR_VARIANT_ORDER)
    payload = {
        **media,
        "audit": "immutable prior five-arm comparison",
        "origin": str(PRIOR_OUTPUT),
        "artifact_sha256": PRIOR_HASHES,
        "prior_report_generated_mp4s": report["generated_mp4s_total"],
        "expected_generated_mp4s": 300,
    }
    print(json.dumps(payload, indent=2))
    if not payload["complete"] or payload["generated_mp4s_total"] != 300:
        raise SystemExit(1)


def preflight() -> None:
    review, _ = validate_prior()
    recovered = validate_recovered_sources(review)
    full = validate_full_checkpoints()
    print(
        json.dumps(
            {
                "complete": True,
                "prior_output": str(PRIOR_OUTPUT),
                "prior_artifact_sha256": PRIOR_HASHES,
                "full_checkpoint_provenance": full,
                "recovered_eval": {
                    "root": str(RECOVERED_EVAL_ROOT),
                    "manifest_sha256": sha256_file(RECOVERED_MANIFEST),
                    "samples": len(recovered),
                },
                "new_generated_mp4s": 60,
                "final_generated_mp4s": 360,
            },
            indent=2,
        )
    )


def build(output: Path) -> None:
    if not output.is_dir():
        raise FileNotFoundError(output)
    prior_review, _ = validate_prior()
    recovered = validate_recovered_sources(prior_review)
    full = validate_full_checkpoints()
    validate_output_checkpoint_bindings(output, full)
    launch_matrix = validate_launch_matrix(output)
    rows, configs = assemble_rows(output, prior_review, recovered)
    base_videos, base_generation, base_receipts = checked_base_videos(rows)
    canonical_negative = configs[0]["generation"]["negative_prompt"]
    if base_generation.get("negative_prompt") != canonical_negative:
        raise ValueError("Supplemental Base arm uses a different negative prompt")
    page, extended_page = write_html(output, rows, base_videos)
    media = prior_builder.verify_media(rows, VARIANT_ORDER, extended_page)
    landing = validate_landing_html(page, rows, base_videos)
    if not landing["complete"]:
        raise ValueError("; ".join(landing["errors"]))
    report = {
        **media,
        "samples": {
            split: sum(row["split"] == split for row in rows)
            for split in ("train", "test")
        },
        "sampler": OFFICIAL_SAMPLER,
        "tiling": FROZEN_TILING,
        "variant_roles": {name: spec["role"] for name, spec in VARIANTS.items()},
        "checkpoint_provenance": {
            "prior_comparison": {
                "root": str(PRIOR_OUTPUT),
                "artifact_sha256": PRIOR_HASHES,
            },
            "full_s3": full,
            "recovered_eval": {
                "root": str(RECOVERED_EVAL_ROOT),
                "manifest": str(RECOVERED_MANIFEST),
                "manifest_sha256": sha256_file(RECOVERED_MANIFEST),
                "verification": str(RECOVERED_VERIFICATION),
                "verification_sha256": sha256_file(RECOVERED_VERIFICATION),
            },
        },
        "expected_media_counts": {
            "generated_mp4s": EXPECTED_GENERATED_MP4S,
            "ground_truth_mp4s": EXPECTED_GROUND_TRUTH_MP4S,
            "displayed_mp4s_total": (
                EXPECTED_GENERATED_MP4S + EXPECTED_GROUND_TRUTH_MP4S
            ),
            "formula": "6 variants x 20 samples x 3 seeds + 20 ground truth",
        },
        "display": {
            "default": "native_1_to_1",
            "native_1_to_1_browser_zoom_percent": 100,
            "fit_changes_display_only": True,
            "media_copied_or_transcoded": False,
            "direct_original_links": True,
        },
        "benchmark_caveats": BENCHMARK_CAVEATS,
    }
    write_canonical_json(output / "report_verification.json", report)
    if not media["complete"]:
        raise ValueError("; ".join(media["errors"]))
    artifact_origins = dict(prior_review["artifact_origins"])
    artifact_origins["full_s3_512"] = str(output)
    review = {
        "title": "FineBio Wan2.2 full-weight versus LoRA curriculum S3 comparison",
        "experiment_root": str(output),
        "artifact_origins": artifact_origins,
        "models": VARIANTS,
        "display_order": list(VARIANT_ORDER),
        "seed_offsets": list(SEED_OFFSETS),
        "generation": {
            **OFFICIAL_SAMPLER,
            **FROZEN_TILING,
            "negative_prompt": canonical_negative,
            "frame_count": "exact frozen source-row length",
            "framewise_decoding": False,
            "conditioning": {
                "legacy_512": "historical default stretch; source already 512x384",
                "curriculum_s3_512": "stretch; source already 512x384",
                "full_s3_512": "stretch; source already 512x384",
                "step2_832": "fit-black; 640x480 active image plus 96px pillars per side",
            },
        },
        "checkpoint_provenance": report["checkpoint_provenance"],
        "launch_matrix": launch_matrix,
        "media_counts": report["expected_media_counts"],
        "media_policy": report["display"],
        "benchmark_caveats": BENCHMARK_CAVEATS,
        "samples": rows,
    }
    write_canonical_json(output / "review_manifest.json", review)
    visualization = {
        "schema_version": 1,
        "tool": str(Path(__file__).resolve()),
        "complete": True,
        "errors": [],
        "inputs": {
            "review_manifest": {
                "path": str((output / "review_manifest.json").resolve()),
                "sha256": sha256_file(output / "review_manifest.json"),
            },
            "report_verification": {
                "path": str((output / "report_verification.json").resolve()),
                "sha256": sha256_file(output / "report_verification.json"),
            },
        },
        "primary": {
            **landing,
            "path": str(page.resolve()),
            "sha256": sha256_file(page),
            "layout": "reference_epoch_card_responsive_4_2_1",
            "initial_seed_offset": 0,
            "generated_variants": list(LANDING_VARIANT_ORDER),
            "supplemental_base_paths": EXPECTED_SAMPLES * len(SEED_OFFSETS),
        },
        "extended": {
            "path": str(extended_page.resolve()),
            "sha256": sha256_file(extended_page),
            "layout": "native_exhaustive_six_arm_matrix",
            "video_elements": EXPECTED_GENERATED_MP4S + EXPECTED_GROUND_TRUTH_MP4S,
            "generated_paths": EXPECTED_GENERATED_MP4S,
            "ground_truth_paths": EXPECTED_GROUND_TRUTH_MP4S,
        },
        "supplemental_base": {
            "root": str((official_builder.OUTPUT / "base").resolve()),
            "mode": "base; no LoRA or full checkpoint",
            "videos": EXPECTED_SAMPLES * len(SEED_OFFSETS),
            "batches": base_receipts,
        },
        "media_policy": {
            "media_copied_or_transcoded": False,
            "primary_display": "responsive equal 4:3 cells; object-fit contain",
            "extended_display": "native 1:1 exhaustive matrix",
        },
    }
    prior_builder.write_json(output / "visualization_verification.json", visualization)
    print(json.dumps(report, indent=2))
    print(f"Wrote {page}")
    print(f"Wrote {extended_page}")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--output",
        type=lambda value: Path(value).expanduser().resolve(),
        default=DEFAULT_OUTPUT,
    )
    result.add_argument("--audit-existing-sources", action="store_true")
    result.add_argument("--preflight", action="store_true")
    return result


def main() -> None:
    args = parser().parse_args()
    if args.audit_existing_sources:
        audit_existing_sources()
    elif args.preflight:
        preflight()
    else:
        build(args.output.resolve())


if __name__ == "__main__":
    main()
