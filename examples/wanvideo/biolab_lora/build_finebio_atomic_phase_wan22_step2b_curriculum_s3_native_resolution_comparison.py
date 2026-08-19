#!/usr/bin/env python3
"""Build and verify the native Step-2b curriculum-S3 comparison report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable


REPO = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = (
    REPO / "outputs/"
    "finebio_atomic_phase_wan22_step2b_curriculum_s3_vs_step2_vs_legacy_"
    "native_eval_20260801"
)
HISTORICAL_OUTPUT = (
    REPO / "outputs/finebio_atomic_phase_wan22_official_sampler_3seed_eval_20260728"
)
STEP2_OUTPUT = (
    REPO
    / "outputs/finebio_atomic_phase_wan22_step2_vs_legacy_lora_native_eval_20260730"
)
CURRICULUM_ROOT = (
    REPO / "models/train/"
    "finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_"
    "length_curriculum_v1_20260731"
)
DATASET_ROOT = Path(
    "/workspace/yifu/data/"
    "finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1"
)
CURRICULUM_METADATA_ROOT = DATASET_ROOT / "curriculum_length_121_161_337_v1"
DIRECT_RESUME_ROOT = Path(
    "/workspace/yifu/job_logs/finebio_v5_512_curriculum_20260731/"
    "resume_low_s3_from_step500_v1"
)
CURRICULUM_STAGE_DIRS = {
    "high_noise": CURRICULUM_ROOT / "high_noise/stage3_le337f",
    "low_noise": CURRICULUM_ROOT / "low_noise/stage3_le337f",
}
CURRICULUM_STAGE2_DIRS = {
    expert: CURRICULUM_ROOT / expert / "stage2_le161f"
    for expert in ("high_noise", "low_noise")
}
CURRICULUM_CHECKPOINTS = {
    expert: stage / "step-816.safetensors"
    for expert, stage in CURRICULUM_STAGE_DIRS.items()
}

LEGACY_ROOT = (
    REPO / "models/train/finebio_atomic_phase_wan22_i2v_a14b_r128_512x384_16fps_gbs5"
)
R256_ROOT = (
    REPO / "models/train/finebio_atomic_phase_wan22_i2v_a14b_r256_a256_drop005_"
    "512x384_16fps_gbs5"
)
STEP2_ROOT = (
    REPO / "models/train/finebio_step2_v5_wan22_i2v_a14b_r128_832x480_337f_"
    "6gpu_seed17_20260729T083041Z"
)

ARCHIVED_BINDINGS: dict[str, dict[str, Any]] = {
    "r128_epoch1": {
        "high_noise": {
            "path": LEGACY_ROOT / "high_noise/step-1170.safetensors",
            "sha256": "29d6fa687c08cbf04bdee5c0fc92c54f5707baadc76276586a977696146efc4f",
        },
        "low_noise": {
            "path": LEGACY_ROOT / "low_noise/step-1170.safetensors",
            "sha256": "f72489cd842c476f9f55704f12d02e7e7ec7bfdd5b6bc7f8093cedc3a38dd220",
        },
        "alpha": 1.0,
    },
    "step2_832": {
        "high_noise": {
            "path": STEP2_ROOT / "high_noise/step-816.safetensors",
            "sha256": "c14abf0177998db1dc1903483724c2c9687873bfa9ad1dae6d25c964803c5d86",
        },
        "low_noise": {
            "path": STEP2_ROOT / "low_noise/step-816.safetensors",
            "sha256": "866984a6379845797036dc2d52e1124035cfacc18a021a865dc92efd57a00a1f",
        },
        "alpha": 1.0,
    },
    "r128_epoch2": {
        "high_noise": {
            "path": LEGACY_ROOT / "high_noise/step-2340.safetensors",
            "sha256": "d0fe3d8994a378cba4fc13e5ffd2be15ee9593d694dd2f91091012d0ab6ca153",
        },
        "low_noise": {
            "path": LEGACY_ROOT / "low_noise/step-2340.safetensors",
            "sha256": "3f9357a58312cc2bdebbbee0a84d7d289e23f6b38bbd04c8acfc39130e992766",
        },
        "alpha": 1.0,
    },
    "r256_latest": {
        "high_noise": {
            "path": R256_ROOT / "high_noise/step-1170.safetensors",
            "sha256": "57009cbde296a9de117687d53efd2f4fe83a5d6d36fd7f124e0c18900eb861d5",
        },
        "low_noise": {
            "path": R256_ROOT / "low_noise/step-1000.safetensors",
            "sha256": "3d1e01809a242f2f599e8e25531fe6cdcb776b50e26f7b76faa180f35201d3a3",
        },
        "alpha": 1.0,
    },
}

FPS = 16.0
EXPECTED_SAMPLES = 20
SEED_OFFSETS = (0, 1, 2)
SEED_MODULUS = 2**32
OFFICIAL_SAMPLER = {
    "num_inference_steps": 40,
    "cfg_scale": 3.5,
    "switch_dit_boundary": 0.9,
    "sigma_shift": 5.0,
    "quality": 9,
    "save_fps": FPS,
}
FROZEN_TILING = {
    "tile_size": [30, 52],
    "tile_stride": [15, 26],
    "vae_tiled": True,
}
IDENTITY_FIELDS = (
    "split",
    "sample_id",
    "clip_id",
    "ordinal",
    "source_video_id",
    "seed",
    "prompt",
    "prompt_sha256",
    "input_image",
    "ground_truth",
    "num_frames",
    "protocol_title",
    "step_order",
    "total_steps",
    "phase_index",
    "phase_count",
    "atomic_actions",
)

# Dict insertion order is the report's required left-to-right model order.
VARIANTS: dict[str, dict[str, Any]] = {
    "r128_epoch1": {
        "origin": "historical",
        "role": "primary_legacy",
        "label": "Legacy r128 epoch 1 · primary · 512×384",
        "short": "Legacy r128 e1",
        "training": "Clone-padded data · 1,170 updates/expert",
        "native": "generated 512×384",
        "width": 512,
        "height": 384,
        "conditioning": "historical-stretch",
        "color": "#dff0e1",
    },
    "curriculum_s3_512": {
        "origin": "current",
        "role": "primary_curriculum",
        "label": "Step-2b curriculum S3 final · 512×384",
        "short": "Curriculum S3 512",
        "training": (
            "No-padding v5 · local step 816 · 1,712 cumulative updates/expert"
        ),
        "native": "generated 512×384 · stretch conditioning",
        "width": 512,
        "height": 384,
        "conditioning": "stretch",
        "color": "#bfe3f0",
    },
    "step2_832": {
        "origin": "step2",
        "role": "primary_step2_832",
        "label": "Step-2 r128 step 816 · 832×480",
        "short": "Step-2 832",
        "training": "No-padding v5 · 816 updates/expert",
        "native": "generated 832×480 · fit-black conditioning",
        "width": 832,
        "height": 480,
        "conditioning": "fit-black",
        "color": "#f2c9cf",
    },
    "r128_epoch2": {
        "origin": "historical",
        "role": "secondary_legacy",
        "label": "Legacy r128 epoch 2 · secondary · 512×384",
        "short": "Legacy r128 e2",
        "training": "Clone-padded data · 2,340 updates/expert",
        "native": "generated 512×384",
        "width": 512,
        "height": 384,
        "conditioning": "historical-stretch",
        "color": "#ebdef8",
    },
    "r256_latest": {
        "origin": "historical",
        "role": "secondary_legacy",
        "label": "Legacy r256 latest · secondary · 512×384",
        "short": "Legacy r256",
        "training": "Clone-padded data · asymmetric checkpoint steps",
        "native": "generated 512×384",
        "width": 512,
        "height": 384,
        "conditioning": "historical-stretch",
        "color": "#f8e5bd",
    },
}
EXISTING_VARIANTS = tuple(
    name for name, spec in VARIANTS.items() if spec["origin"] != "current"
)
EXPECTED_GENERATED_MP4S = len(VARIANTS) * EXPECTED_SAMPLES * len(SEED_OFFSETS)
EXPECTED_GROUND_TRUTH_MP4S = EXPECTED_SAMPLES

BENCHMARK_CAVEATS = {
    "legacy_ground_truth": (
        "The frozen benchmark and ground truth come from the legacy comparison "
        "and may contain clone-padded tails."
    ),
    "exposure": (
        "The final curriculum arm has 1,712 cumulative updates/expert; it is not "
        "exposure-matched to legacy epoch 1 (1,170) or Step-2 832 (816)."
    ),
    "seed_shape": (
        "Curriculum S3 and legacy 512 use the same latent shape and integer seed. "
        "The 832 arm has a different latent shape, so its seed is only a paired label."
    ),
    "attribution": (
        "The comparison does not isolate curriculum, data grouping, padding, "
        "resolution, or optimization exposure as single causal factors."
    ),
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(16 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def parse_marker(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw or "=" not in raw:
            raise ValueError(f"Malformed completion marker row in {path}: {raw!r}")
        key, value = raw.split("=", 1)
        if not key or key in result:
            raise ValueError(
                f"Duplicate/empty completion marker key in {path}: {key!r}"
            )
        result[key] = value
    return result


def read_sha_sidecar(path: Path) -> tuple[str, str]:
    rows = [row for row in path.read_text(encoding="utf-8").splitlines() if row]
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one SHA sidecar row: {path}")
    fields = rows[0].split()
    if len(fields) != 2:
        raise ValueError(f"Malformed SHA sidecar: {path}")
    return fields[0], fields[1]


def read_checksum_tsv(path: Path) -> dict[Path, str]:
    lines = [row for row in path.read_text(encoding="utf-8").splitlines() if row]
    if not lines or lines[0].split("\t") != ["sha256", "path"]:
        raise ValueError(f"Malformed checksum TSV header: {path}")
    result: dict[Path, str] = {}
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) != 2:
            raise ValueError(f"Malformed checksum TSV row in {path}: {line}")
        digest, raw_path = fields
        checkpoint = Path(raw_path).expanduser().resolve()
        if checkpoint in result:
            raise ValueError(f"Duplicate checkpoint in {path}: {checkpoint}")
        result[checkpoint] = digest
    return result


def validate_archive_status(root: Path) -> None:
    status = root / "status/overall.status"
    report_path = root / "report_verification.json"
    if not status.is_file() or status.read_text(encoding="utf-8").strip() != "complete":
        raise ValueError(f"Archived report is not complete: {root}")
    report = read_json(report_path)
    if report.get("complete") is not True or report.get("errors"):
        raise ValueError(f"Archived report is not verified: {report_path}")


def validate_archived_checkpoints() -> dict[str, Any]:
    validate_archive_status(HISTORICAL_OUTPUT)
    validate_archive_status(STEP2_OUTPUT)
    expected_historical: dict[Path, str] = {}
    expected_step2: dict[Path, str] = {}
    result: dict[str, Any] = {}
    for variant, binding in ARCHIVED_BINDINGS.items():
        current: dict[str, Any] = {"alpha": binding["alpha"]}
        expected_map = expected_step2 if variant == "step2_832" else expected_historical
        for expert in ("high_noise", "low_noise"):
            record = binding[expert]
            path = Path(record["path"]).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            actual = sha256_file(path)
            if actual != record["sha256"]:
                raise ValueError(
                    f"Archived {variant}/{expert} checkpoint hash mismatch"
                )
            expected_map[path] = actual
            current[expert] = {"path": str(path), "sha256": actual}
        result[variant] = current
    observed_historical = read_checksum_tsv(HISTORICAL_OUTPUT / "checkpoint_sha256.tsv")
    observed_step2 = read_checksum_tsv(STEP2_OUTPUT / "checkpoint_sha256.tsv")
    if observed_historical != expected_historical:
        raise ValueError(
            "Historical checkpoint_sha256.tsv does not match all six LoRAs"
        )
    if observed_step2 != expected_step2:
        raise ValueError("Step-2 checkpoint_sha256.tsv does not match the final pair")
    return result


def validate_curriculum_stage(expert: str) -> dict[str, Any]:
    stage = CURRICULUM_STAGE_DIRS[expert]
    predecessor = CURRICULUM_STAGE2_DIRS[expert]
    marker_path = stage / "COMPLETED"
    sidecar_path = stage / "final.safetensors.sha256"
    checkpoint = CURRICULUM_CHECKPOINTS[expert]
    training_args_path = stage / "training_args.json"
    predecessor_marker_path = predecessor / "COMPLETED"
    predecessor_sidecar_path = predecessor / "final.safetensors.sha256"
    predecessor_checkpoint = predecessor / "step-637.safetensors"
    for path in (
        marker_path,
        sidecar_path,
        checkpoint,
        training_args_path,
        predecessor_marker_path,
        predecessor_sidecar_path,
        predecessor_checkpoint,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Incomplete curriculum S3 {expert}: {path}")
    predecessor_marker = parse_marker(predecessor_marker_path)
    expected_predecessor = {
        "completion_version": "1",
        "noise_stage": expert.removesuffix("_noise"),
        "curriculum_stage": "2",
        "curriculum_max_frames": "161",
        "optimizer_steps": "637",
        "final_checkpoint": "step-637.safetensors",
        "latest_training_state": "training_state-step-637",
    }
    bad_predecessor = {
        key: (predecessor_marker.get(key), value)
        for key, value in expected_predecessor.items()
        if predecessor_marker.get(key) != value
    }
    if bad_predecessor:
        raise ValueError(
            f"{predecessor_marker_path}: S2 predecessor mismatch: {bad_predecessor}"
        )
    predecessor_sidecar_hash, predecessor_sidecar_name = read_sha_sidecar(
        predecessor_sidecar_path
    )
    predecessor_actual = sha256_file(predecessor_checkpoint)
    if (
        predecessor_sidecar_name != predecessor_checkpoint.name
        or predecessor_sidecar_hash != predecessor_actual
        or predecessor_marker.get("final_checkpoint_sha256") != predecessor_actual
    ):
        raise ValueError(f"Curriculum S2 {expert} predecessor hash mismatch")
    marker = parse_marker(marker_path)
    expected_marker = {
        "completion_version": "1",
        "noise_stage": expert.removesuffix("_noise"),
        "curriculum_stage": "3",
        "curriculum_max_frames": "337",
        "optimizer_steps": "816",
        "final_checkpoint": "step-816.safetensors",
        "latest_training_state": "training_state-step-816",
    }
    bad_marker = {
        key: (marker.get(key), value)
        for key, value in expected_marker.items()
        if marker.get(key) != value
    }
    if bad_marker:
        raise ValueError(f"{marker_path}: completion mismatch: {bad_marker}")
    if marker.get("warm_start_checkpoint_sha256") != predecessor_actual:
        raise ValueError(
            f"{marker_path}: S3 warm-start does not bind the S2 predecessor"
        )
    sidecar_hash, sidecar_name = read_sha_sidecar(sidecar_path)
    actual = sha256_file(checkpoint)
    if (
        sidecar_name != checkpoint.name
        or sidecar_hash != actual
        or marker.get("final_checkpoint_sha256") != actual
    ):
        raise ValueError(f"Curriculum S3 {expert} final checkpoint hash mismatch")
    args = read_json(training_args_path)
    noise = expert.removesuffix("_noise")
    model_paths = (
        f"Wan-AI/Wan2.2-I2V-A14B:{expert}_model/"
        "diffusion_pytorch_model*.safetensors,"
        "Wan-AI/Wan2.2-I2V-A14B:models_t5_umt5-xxl-enc-bf16.pth,"
        "Wan-AI/Wan2.2-I2V-A14B:Wan2.1_VAE.pth"
    )
    boundaries = (0.0, 0.358) if noise == "high" else (0.358, 1.0)
    expected_args = {
        "width": 512,
        "height": 384,
        "num_frames": 337,
        "lora_rank": 128,
        "lora_alpha": 128,
        "frame_bucketed_sampling": True,
        "model_id_with_origin_paths": model_paths,
        "min_timestep_boundary": boundaries[0],
        "max_timestep_boundary": boundaries[1],
        "dataset_metadata_path": str(
            CURRICULUM_METADATA_ROOT / "metadata_train_le337.csv"
        ),
        "validation_dataset_metadata_path": str(
            CURRICULUM_METADATA_ROOT / "metadata_validation_fixed48.csv"
        ),
        "lora_checkpoint": str(predecessor / "final.safetensors"),
        "output_path": str(stage),
    }
    bad_args = {
        key: (args.get(key), value)
        for key, value in expected_args.items()
        if args.get(key) != value
    }
    if bad_args:
        raise ValueError(f"{training_args_path}: mismatch: {bad_args}")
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
    }


def validate_direct_resume() -> dict[str, Any]:
    completed_path = DIRECT_RESUME_ROOT / "RESUME_COMPLETED"
    status_path = DIRECT_RESUME_ROOT / "RESUME_STATUS"
    if not completed_path.is_file() or completed_path.stat().st_size != 0:
        raise ValueError(
            f"Direct low-S3 resume is not authoritatively complete: {completed_path}"
        )
    if not status_path.is_file():
        raise FileNotFoundError(status_path)
    status = parse_marker(status_path)
    expected = {
        "resume_state": "COMPLETED",
        "resume_from_step": "500",
        "final_step": "816",
    }
    expected_keys = {*expected, "updated_at_utc"}
    if set(status) != expected_keys:
        raise ValueError(
            f"{status_path}: expected exactly {sorted(expected_keys)}, "
            f"got {sorted(status)}"
        )
    bad = {
        key: (status.get(key), value)
        for key, value in expected.items()
        if status.get(key) != value
    }
    import re

    if (
        bad
        or re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", status["updated_at_utc"]
        )
        is None
    ):
        raise ValueError(f"{status_path}: invalid completion status: {bad}")
    return {
        "completion_marker": str(completed_path.resolve()),
        "status_path": str(status_path.resolve()),
        "status": status,
    }


def validate_curriculum_checkpoints(output: Path) -> dict[str, Any]:
    result = {
        expert: validate_curriculum_stage(expert)
        for expert in ("high_noise", "low_noise")
    }
    high = result["high_noise"]["completion"]
    low = result["low_noise"]["completion"]
    for field in ("metadata_sha256", "validation_metadata_sha256"):
        if high.get(field) != low.get(field):
            raise ValueError(f"Curriculum S3 high/low {field} mismatch")
    expected = {
        Path(record["path"]).resolve(): str(record["sha256"])
        for record in result.values()
    }
    observed = read_checksum_tsv(output / "checkpoint_sha256.tsv")
    if observed != expected:
        raise ValueError(
            "Current checkpoint_sha256.tsv does not exactly bind S3 high+low"
        )
    result["direct_resume"] = validate_direct_resume()
    return result


def batch_root(output: Path | None, variant: str, offset: int) -> Path:
    origin = VARIANTS[variant]["origin"]
    if origin == "historical":
        parent = HISTORICAL_OUTPUT
    elif origin == "step2":
        parent = STEP2_OUTPUT
    elif origin == "current" and output is not None:
        parent = output
    else:
        raise ValueError(f"No current output supplied for {variant}")
    return parent / variant / f"seed_offset_{offset:02d}"


def expected_binding(variant: str) -> dict[str, Any]:
    if variant in ARCHIVED_BINDINGS:
        return ARCHIVED_BINDINGS[variant]
    if variant == "curriculum_s3_512":
        return {
            "high_noise": {"path": CURRICULUM_CHECKPOINTS["high_noise"]},
            "low_noise": {"path": CURRICULUM_CHECKPOINTS["low_noise"]},
            "alpha": 1.0,
        }
    raise KeyError(variant)


def checked_batch(
    output: Path | None, variant: str, offset: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = batch_root(output, variant, offset)
    required = (
        root / "verification.json",
        root / "generation_config.json",
        root / "manifest.json",
        root / "GENERATION_COMPLETE.json",
    )
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete generation batch {root}: {missing}")
    report = read_json(root / "verification.json")
    if (
        report.get("complete") is not True
        or report.get("errors")
        or int(report.get("wan_lora_videos", 0)) != EXPECTED_SAMPLES
    ):
        raise ValueError(f"Unverified generation batch: {root}")
    config = read_json(root / "generation_config.json")
    generation = config.get("generation", {})
    spec = VARIANTS[variant]
    expected_generation = {
        **OFFICIAL_SAMPLER,
        **FROZEN_TILING,
        "width": spec["width"],
        "height": spec["height"],
    }
    mismatches = {
        key: (generation.get(key), value)
        for key, value in expected_generation.items()
        if generation.get(key) != value
    }
    if mismatches:
        raise ValueError(f"{root}: sampler/shape mismatch: {mismatches}")
    origin = spec["origin"]
    conditioning = generation.get("conditioning_image_policy")
    if origin == "current" and conditioning != "stretch":
        raise ValueError(f"{root}: curriculum S3 must use stretch conditioning")
    if origin == "step2" and conditioning != "fit-black":
        raise ValueError(f"{root}: Step-2 832 must use fit-black conditioning")
    if origin == "historical" and conditioning not in (None, "stretch"):
        raise ValueError(f"{root}: unexpected historical conditioning policy")
    framewise = generation.get("framewise_decoding")
    if origin in ("current", "step2") and framewise is not False:
        raise ValueError(f"{root}: framewise_decoding must be false")
    if origin == "historical" and framewise not in (None, False):
        raise ValueError(f"{root}: invalid historical framewise_decoding")
    if config.get("model", {}).get("id") != "Wan-AI/Wan2.2-I2V-A14B":
        raise ValueError(f"{root}: wrong Wan model")
    if int(config.get("seed_protocol", {}).get("offset", -1)) != offset:
        raise ValueError(f"{root}: seed-offset mismatch")
    lora = config.get("lora")
    binding = expected_binding(variant)
    expected_lora = {
        "high_noise": str(Path(binding["high_noise"]["path"]).resolve()),
        "low_noise": str(Path(binding["low_noise"]["path"]).resolve()),
        "alpha": binding["alpha"],
    }
    normalized_lora = None
    if isinstance(lora, dict):
        normalized_lora = {
            "high_noise": str(Path(lora["high_noise"]).expanduser().resolve()),
            "low_noise": str(Path(lora["low_noise"]).expanduser().resolve()),
            "alpha": float(lora["alpha"]),
        }
    if normalized_lora != expected_lora:
        raise ValueError(f"{root}: exact LoRA-pair provenance mismatch")
    rows = read_json(root / "manifest.json")
    if (
        len(rows) != EXPECTED_SAMPLES
        or len({row["clip_id"] for row in rows}) != EXPECTED_SAMPLES
    ):
        raise ValueError(f"{root}: invalid manifest size or duplicate clip IDs")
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
        "high_lora",
        "low_lora",
        "output",
    ]
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != columns:
            raise ValueError(f"Malformed launch-matrix columns: {reader.fieldnames}")
        rows = list(reader)
    if len(rows) != 6:
        raise ValueError(f"Launch matrix must have six rows, got {len(rows)}")
    expected_keys = {
        ("curriculum_s3_512", offset, rank)
        for offset in SEED_OFFSETS
        for rank in (0, 1)
    }
    observed: set[tuple[str, int, int]] = set()
    for row in rows:
        key = (row["variant"], int(row["seed_offset"]), int(row["rank"]))
        if key not in expected_keys or key in observed:
            raise ValueError(f"Unexpected/duplicate launch row: {key}")
        observed.add(key)
        _, offset, rank = key
        expected = {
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
            "high_lora": str(CURRICULUM_CHECKPOINTS["high_noise"].resolve()),
            "low_lora": str(CURRICULUM_CHECKPOINTS["low_noise"].resolve()),
            "output": str(batch_root(output, key[0], offset).resolve()),
        }
        bad = {
            field: (row.get(field), value)
            for field, value in expected.items()
            if row.get(field) != value
        }
        if bad:
            raise ValueError(f"{key}: launch-matrix drift: {bad}")
    if observed != expected_keys:
        raise ValueError(f"Launch matrix missing rows: {expected_keys - observed}")
    return rows


def assemble_rows(
    output: Path | None, variants: Iterable[str]
) -> tuple[list[dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
    selected = tuple(variants)
    batches: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    configs: dict[tuple[str, int], dict[str, Any]] = {}
    for variant in selected:
        for offset in SEED_OFFSETS:
            rows, config = checked_batch(output, variant, offset)
            batches[(variant, offset)] = {row["clip_id"]: row for row in rows}
            configs[(variant, offset)] = config
    canonical = sorted(
        batches[("r128_epoch1", 0)].values(), key=lambda row: int(row["ordinal"])
    )
    clip_ids = {row["clip_id"] for row in canonical}
    if any(set(batch) != clip_ids for batch in batches.values()):
        raise ValueError("Model/seed manifests have different clip IDs")
    canonical_negative = configs[("r128_epoch1", 0)]["generation"]["negative_prompt"]
    result: list[dict[str, Any]] = []
    for source in canonical:
        clip_id = source["clip_id"]
        if (
            source["prompt_sha256"]
            != hashlib.sha256(source["prompt"].encode("utf-8")).hexdigest()
        ):
            raise ValueError(f"{clip_id}: prompt hash mismatch")
        item = dict(source)
        item["effective_seeds"] = {}
        item["videos"] = {}
        for offset in SEED_OFFSETS:
            expected_seed = (int(source["seed"]) + offset) % SEED_MODULUS
            item["effective_seeds"][str(offset)] = expected_seed
            item["videos"][str(offset)] = {}
            for variant in selected:
                row = batches[(variant, offset)][clip_id]
                for field in IDENTITY_FIELDS:
                    if row[field] != source[field]:
                        raise ValueError(
                            f"{clip_id}: {variant}/{offset} identity mismatch in {field}"
                        )
                actual_seed = int(row.get("wan_seed", row["seed"]))
                if actual_seed != expected_seed:
                    raise ValueError(f"{clip_id}: {variant}/{offset} seed mismatch")
                if offset and int(row.get("seed_offset", -1)) != offset:
                    raise ValueError(
                        f"{clip_id}: {variant}/{offset} offset provenance missing"
                    )
                spec = VARIANTS[variant]
                if (
                    int(row["wan_num_frames"]) != int(source["num_frames"])
                    or int(row["wan_width"]) != spec["width"]
                    or int(row["wan_height"]) != spec["height"]
                    or abs(float(row["wan_fps"]) - FPS) > 0.01
                ):
                    raise ValueError(
                        f"{clip_id}: {variant}/{offset} shape/time mismatch"
                    )
                video = Path(row["wan_video"]).expanduser().resolve()
                if not video.is_file() or not video.is_relative_to(
                    batch_root(output, variant, offset).resolve()
                ):
                    raise ValueError(
                        f"{clip_id}: invalid video origin for {variant}/{offset}"
                    )
                item["videos"][str(offset)][variant] = str(video)
        result.append(item)
    for key, config in configs.items():
        if config["generation"].get("negative_prompt") != canonical_negative:
            raise ValueError(f"{key}: negative prompt differs from canonical batch")
    return result, configs


def relative(page: Path, path: str | Path) -> str:
    return html.escape(
        os.path.relpath(Path(path), page.parent).replace(os.sep, "/"), quote=True
    )


def media_figure(
    page: Path,
    path: str | Path,
    label: str,
    detail: str,
    width: int,
    height: int,
    color: str,
    css: str = "",
) -> str:
    source = relative(page, path)
    fit_height = round(320 * height / width)
    return f"""<figure class="media {css}" style="--native-w:{width}px;--native-h:{height}px;
--fit-h:{fit_height}px;--label-color:{color}"><figcaption><strong>{html.escape(label)}</strong>
<span>{html.escape(detail)}</span></figcaption><video controls muted loop playsinline
preload="metadata" width="{width}" height="{height}"><source src="{source}" type="video/mp4">
</video><div class="media-link"><a href="{source}" target="_blank" rel="noopener">Open original MP4</a>
<span>{width}×{height}</span></div></figure>"""


def write_html(output: Path, rows: list[dict[str, Any]]) -> Path:
    page = output / "index.html"
    columns = "112px " + " ".join(f"{spec['width']}px" for spec in VARIANTS.values())
    fit_columns = f"112px repeat({len(VARIANTS)},320px)"
    headers = "".join(
        f"""<div class="model-head" style="--label-color:{spec["color"]}">
<strong>{html.escape(spec["label"])}</strong><span>{html.escape(spec["training"])}</span>
<em>{html.escape(spec["native"])}</em></div>"""
        for spec in VARIANTS.values()
    )
    sections: list[str] = []
    for split in ("train", "test"):
        cards: list[str] = []
        for row in (candidate for candidate in rows if candidate["split"] == split):
            seed_rows: list[str] = []
            for offset in SEED_OFFSETS:
                seed = row["effective_seeds"][str(offset)]
                cells = "".join(
                    media_figure(
                        page,
                        row["videos"][str(offset)][variant],
                        spec["short"],
                        f"{spec['native']} · effective seed {seed}",
                        spec["width"],
                        spec["height"],
                        spec["color"],
                        f"variant-{variant}",
                    )
                    for variant, spec in VARIANTS.items()
                )
                seed_rows.append(
                    f'<div class="seed-head"><strong>Seed {offset + 1}</strong>'
                    f"<span>offset {offset}</span><code>{seed}</code></div>{cells}"
                )
            condition = relative(page, row["input_image"])
            ground_truth = media_figure(
                page,
                row["ground_truth"],
                "Ground-truth clip",
                "Frozen 512×384 reference",
                512,
                384,
                "#e7e7e7",
                "ground-truth",
            )
            cards.append(
                f"""<article class="sample {split}" data-clip="{html.escape(row["clip_id"])}">
<header><div><span class="split">{split}</span><h3>{html.escape(row["clip_id"])}</h3></div>
<dl><dt>source</dt><dd>{html.escape(row["source_video_id"])}</dd>
<dt>duration</dt><dd>{row["num_frames"]}f @ 16fps</dd>
<dt>protocol</dt><dd>{html.escape(row["protocol_title"])}</dd>
<dt>step</dt><dd>{row["step_order"]}/{row["total_steps"]}</dd>
<dt>phase</dt><dd>{row["phase_index"]}/{row["phase_count"]}</dd>
<dt>actions</dt><dd>{row["atomic_actions"]}</dd></dl></header>
<div class="reference"><figure class="media condition" style="--native-w:512px;--native-h:384px;--fit-h:240px">
<figcaption><strong>Conditioning frame</strong><span>Frozen source identity</span></figcaption>
<img src="{condition}" width="512" height="384" loading="lazy" alt="conditioning frame">
<div class="media-link"><a href="{condition}" target="_blank" rel="noopener">Open original image</a>
<span>512×384</span></div></figure>{ground_truth}<div class="actions"><strong>Matched playback</strong>
<button type="button" onclick="cardAction(this,'play')">Play all generated</button>
<button type="button" onclick="cardAction(this,'pause')">Pause all</button>
<button type="button" onclick="cardAction(this,'reset')">Reset all</button>
<p>Each seed row shares identity, prompt, frame count, FPS, and effective integer seed.</p></div></div>
<div class="compare-scroll"><div class="compare"><div class="corner">matched seed</div>{headers}
{"".join(seed_rows)}</div></div><details><summary>Exact shared prompt</summary>
<pre>{html.escape(row["prompt"])}</pre></details></article>"""
            )
        sections.append(
            f'<section id="{split}"><h2>{split.title()} split · {len(cards)} clips</h2>'
            f"{''.join(cards)}</section>"
        )
    caveats = " ".join(html.escape(value) for value in BENCHMARK_CAVEATS.values())
    document = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FineBio Wan2.2 · Step-2b curriculum S3 comparison</title><style>
:root{{--ink:#19221d;--muted:#667169;--line:#d5ddd7;--paper:#fff;--wash:#f1f5f1}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--wash);color:var(--ink);font-family:Inter,system-ui,sans-serif}}
main{{margin:22px 14px 60px}}.notice{{background:#eef8f2;border:1px solid #a9d0b8;border-radius:12px;line-height:1.55;max-width:1600px;padding:13px 15px}}
.toolbar{{align-items:center;display:flex;gap:9px;position:sticky;top:0;z-index:5;background:#f1f5f1ed;padding:12px 0}}
.toolbar a,.toolbar button,.actions button{{background:#fff;border:1px solid var(--line);border-radius:8px;color:var(--ink);padding:7px 12px;text-decoration:none}}
.sample{{background:#fff;border:1px solid var(--line);border-radius:14px;margin:18px 0;padding:14px}}.sample.test{{border-left:5px solid #5378a6}}
header{{align-items:start;display:flex;gap:18px;justify-content:space-between;flex-wrap:wrap}}h3{{font-size:16px;margin:4px 0}}.split{{font-size:10px;font-weight:800;text-transform:uppercase}}
dl{{display:grid;grid-template-columns:repeat(3,auto auto);gap:4px 9px;font-size:12px;margin:0}}dt{{color:var(--muted)}}dd{{font-weight:700;margin:0}}
.reference{{align-items:start;display:flex;gap:12px;margin-top:12px;overflow-x:auto}}.actions{{align-self:center;min-width:250px;padding:8px}}.actions p{{color:var(--muted);font-size:12px}}
.compare-scroll{{overflow-x:auto;padding-bottom:12px}}.compare{{display:grid;grid-template-columns:{columns};gap:9px;margin-top:14px;width:max-content}}
.corner,.model-head,.seed-head{{border-radius:8px;display:flex;font-size:12px;justify-content:center;padding:9px;text-align:center}}.corner{{align-items:center;background:#edf0ed;font-weight:800}}
.model-head{{background:var(--label-color);flex-direction:column;gap:4px}}.model-head span{{font-size:11px;font-weight:600}}.model-head em,.seed-head span,.seed-head code{{color:var(--muted);font-size:10px}}
.seed-head{{align-items:center;background:#f3f5f3;flex-direction:column;gap:5px;font-weight:800}}
figure.media{{background:#101410;margin:0;outline:1px solid var(--line);overflow:visible;width:var(--native-w)}}figure.media figcaption{{background:var(--label-color);display:flex;flex-direction:column;font-size:12px;gap:3px;min-height:49px;padding:8px}}
figure.media video,figure.media img{{background:#0d100e;display:block;height:var(--native-h);max-height:none;max-width:none;object-fit:contain;width:var(--native-w)}}
.media-link{{align-items:center;background:#f7f8f7;display:flex;font-size:11px;justify-content:space-between;padding:7px 9px}}.media-link a{{font-weight:750}}
pre{{background:#edf1ed;border-radius:8px;line-height:1.45;padding:12px;white-space:pre-wrap}}
body.fit-mode .compare{{grid-template-columns:{fit_columns}}}body.fit-mode figure.media{{width:320px}}body.fit-mode figure.media video,body.fit-mode figure.media img{{height:var(--fit-h);width:320px}}
</style></head><body><main><h1>FineBio Wan2.2: Step-2b curriculum S3 comparison</h1>
<p class="notice"><strong>Default display is native 1:1 at 100% browser zoom.</strong>
The table scrolls horizontally. No media were copied or transcoded: every cell links directly to its original MP4.
This report shows 300 generated MP4s (5 arms × 20 conditions × 3 seeds) plus 20 ground-truth MP4s.
The final Step-2b arm is local stage step 816 after 1,712 cumulative updates per expert and uses matched high/low S3 checkpoints.
All arms use 40 steps, CFG 3.5, boundary 0.9, sigma shift 5, quality 9, exact source frame counts, 16fps, and frozen tiling.
The new 512×384 arm uses stretch conditioning; Step-2 832 uses fit-black. {caveats}</p>
<div class="toolbar"><button id="fit-toggle" type="button" onclick="toggleFit()">Fit videos</button>
<a href="#train">Train · 10</a><a href="#test">Held-out test · 10</a><span id="display-mode">Native 1:1 display</span></div>
{"".join(sections)}</main><script>
function toggleFit(){{const e=document.body.classList.toggle('fit-mode');document.getElementById('fit-toggle').textContent=e?'Native 1:1':'Fit videos';document.getElementById('display-mode').textContent=e?'Fit display (files unchanged)':'Native 1:1 display';}}
function cardAction(b,a){{b.closest('.sample').querySelectorAll('.compare video').forEach(v=>{{if(a==='play'){{v.currentTime=0;v.play().catch(()=>{{}})}}if(a==='pause')v.pause();if(a==='reset'){{v.pause();v.currentTime=0}}}})}}
</script></body></html>"""
    page.write_text(document, encoding="utf-8")
    return page


def probe_video(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,codec_tag_string,pix_fmt,width,height,r_frame_rate,nb_frames,nb_read_frames",
        "-of",
        "json",
        str(path),
    ]
    streams = json.loads(subprocess.check_output(command, text=True)).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected exactly one video stream: {path}")
    stream = streams[0]
    return {
        "codec": stream.get("codec_name"),
        "tag": stream.get("codec_tag_string"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "frames": int(stream.get("nb_read_frames") or stream.get("nb_frames")),
        "fps": float(Fraction(stream["r_frame_rate"])),
    }


def probe_image(path: Path) -> dict[str, int]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v",
        "-show_entries",
        "stream=width,height",
        "-of",
        "json",
        str(path),
    ]
    streams = json.loads(subprocess.check_output(command, text=True)).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected exactly one image stream: {path}")
    return {"width": int(streams[0]["width"]), "height": int(streams[0]["height"])}


def verify_media(
    rows: list[dict[str, Any]], variants: Iterable[str], page: Path | None = None
) -> dict[str, Any]:
    selected = tuple(variants)
    errors: list[str] = []
    counts = {
        variant: {str(offset): 0 for offset in SEED_OFFSETS} for variant in selected
    }
    conditioning_images = 0
    ground_truth_mp4s = 0
    for row in rows:
        image_path = Path(row["input_image"])
        try:
            if probe_image(image_path) != {"width": 512, "height": 384}:
                errors.append(
                    f"{row['clip_id']}: conditioning-image dimension mismatch"
                )
            else:
                conditioning_images += 1
        except Exception as error:  # ffprobe failures are collected into the report.
            errors.append(f"{row['clip_id']} conditioning image: {error}")
        media = [("ground_truth", None, None, Path(row["ground_truth"]), 512, 384)]
        media.extend(
            (
                "generated",
                variant,
                offset,
                Path(row["videos"][str(offset)][variant]),
                VARIANTS[variant]["width"],
                VARIANTS[variant]["height"],
            )
            for offset in SEED_OFFSETS
            for variant in selected
        )
        for kind, variant, offset, path, width, height in media:
            try:
                actual = probe_video(path)
            except (
                Exception
            ) as error:  # ffprobe failures are collected into the report.
                errors.append(f"{row['clip_id']} {kind}/{variant}/{offset}: {error}")
                continue
            expected = {
                "codec": "h264",
                "tag": "avc1",
                "pix_fmt": "yuv420p",
                "width": width,
                "height": height,
                "frames": int(row["num_frames"]),
            }
            mismatch = [key for key, value in expected.items() if actual[key] != value]
            if abs(actual["fps"] - FPS) > 0.01:
                mismatch.append("fps")
            if mismatch:
                errors.append(f"{row['clip_id']} {kind}/{variant}/{offset}: {mismatch}")
            elif kind == "ground_truth":
                ground_truth_mp4s += 1
            else:
                counts[str(variant)][str(offset)] += 1
    generated_total = sum(
        value for offsets in counts.values() for value in offsets.values()
    )
    expected_generated = len(selected) * EXPECTED_SAMPLES * len(SEED_OFFSETS)
    if generated_total != expected_generated:
        errors.append(f"generated MP4 total {generated_total} != {expected_generated}")
    if ground_truth_mp4s != EXPECTED_GROUND_TRUTH_MP4S:
        errors.append(
            f"ground-truth total {ground_truth_mp4s} != {EXPECTED_GROUND_TRUTH_MP4S}"
        )
    if page is not None:
        page_text = page.read_text(encoding="utf-8") if page.is_file() else ""
        expected_displayed = expected_generated + EXPECTED_GROUND_TRUTH_MP4S
        if page_text.count("<video ") != expected_displayed:
            errors.append("HTML video count mismatch")
        if page_text.count(">Open original MP4</a>") != expected_displayed:
            errors.append("HTML direct-original-MP4 link count mismatch")
        if "Default display is native 1:1" not in page_text:
            errors.append("HTML lacks native 1:1 default declaration")
    return {
        "complete": not errors,
        "errors": errors,
        "conditioning_images": conditioning_images,
        "ground_truth_mp4s": ground_truth_mp4s,
        "generated_mp4s_total": generated_total,
        "generated_videos": counts,
    }


def audit_existing_sources() -> None:
    checkpoints = validate_archived_checkpoints()
    rows, _ = assemble_rows(None, EXISTING_VARIANTS)
    report = verify_media(rows, EXISTING_VARIANTS)
    report.update(
        {
            "audit": "existing immutable sources only",
            "origins": {
                "historical": str(HISTORICAL_OUTPUT),
                "step2": str(STEP2_OUTPUT),
            },
            "checkpoint_provenance": checkpoints,
            "expected_generated_mp4s": 240,
        }
    )
    print(json.dumps(report, indent=2))
    if not report["complete"] or report["generated_mp4s_total"] != 240:
        raise SystemExit(1)


def build(output: Path) -> None:
    if not output.is_dir():
        raise FileNotFoundError(output)
    archived = validate_archived_checkpoints()
    curriculum = validate_curriculum_checkpoints(output)
    launch_matrix = validate_launch_matrix(output)
    rows, configs = assemble_rows(output, VARIANTS)
    page = write_html(output, rows)
    media = verify_media(rows, VARIANTS, page)
    report = {
        **media,
        "samples": {
            split: sum(row["split"] == split for row in rows)
            for split in ("train", "test")
        },
        "sampler": OFFICIAL_SAMPLER,
        "tiling": FROZEN_TILING,
        "variant_roles": {name: spec["role"] for name, spec in VARIANTS.items()},
        "checkpoint_provenance": {"archived": archived, "curriculum_s3": curriculum},
        "expected_media_counts": {
            "generated_mp4s": EXPECTED_GENERATED_MP4S,
            "ground_truth_mp4s": EXPECTED_GROUND_TRUTH_MP4S,
            "displayed_mp4s_total": EXPECTED_GENERATED_MP4S
            + EXPECTED_GROUND_TRUTH_MP4S,
            "formula": "5 variants x 20 samples x 3 seeds + 20 ground truth",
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
    write_json(output / "report_verification.json", report)
    if not media["complete"]:
        raise ValueError("; ".join(media["errors"]))
    canonical_negative = configs[("r128_epoch1", 0)]["generation"]["negative_prompt"]
    review = {
        "title": "FineBio Wan2.2 Step-2b curriculum S3 comparison",
        "experiment_root": str(output),
        "artifact_origins": {
            "historical": str(HISTORICAL_OUTPUT),
            "step2_832": str(STEP2_OUTPUT),
            "curriculum_s3_512": str(output),
        },
        "models": VARIANTS,
        "display_order": list(VARIANTS),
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
    write_json(output / "review_manifest.json", review)
    print(json.dumps(report, indent=2))
    print(f"Wrote {page}")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--output",
        type=lambda value: Path(value).expanduser().resolve(),
        default=DEFAULT_OUTPUT,
    )
    result.add_argument(
        "--audit-existing-sources",
        action="store_true",
        help="Read-only audit of the 240 archived generated MP4s and 20 references.",
    )
    return result


def main() -> None:
    args = parser().parse_args()
    if args.audit_existing_sources:
        audit_existing_sources()
    else:
        build(args.output.resolve())


if __name__ == "__main__":
    main()
