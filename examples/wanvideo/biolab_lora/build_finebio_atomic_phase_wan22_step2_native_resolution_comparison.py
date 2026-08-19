#!/usr/bin/env python3
"""Build and verify the FineBio Wan2.2 Step2-vs-legacy-LoRA comparison."""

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
from typing import Any


REPO = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = (
    REPO
    / "outputs/finebio_atomic_phase_wan22_step2_vs_legacy_lora_native_eval_20260730"
)
HISTORICAL_OUTPUT = (
    REPO / "outputs/finebio_atomic_phase_wan22_official_sampler_3seed_eval_20260728"
)
TRAIN_ROOT = (
    REPO
    / "models/train/"
    "finebio_step2_v5_wan22_i2v_a14b_r128_832x480_337f_6gpu_seed17_20260729T083041Z"
)
STEP2_CHECKPOINTS = {
    "high_noise": {
        "path": TRAIN_ROOT / "high_noise/step-816.safetensors",
        "sha256": "c14abf0177998db1dc1903483724c2c9687873bfa9ad1dae6d25c964803c5d86",
    },
    "low_noise": {
        "path": TRAIN_ROOT / "low_noise/step-816.safetensors",
        "sha256": "866984a6379845797036dc2d52e1124035cfacc18a021a865dc92efd57a00a1f",
    },
}
HISTORICAL_LORA_LABELS = {
    "r128_epoch1": {
        "high_noise": {
            "path": Path(
                "/workspace/yifu/code/DiffSynth/models/train/"
                "finebio_atomic_phase_wan22_i2v_a14b_r128_512x384_16fps_gbs5/"
                "high_noise/step-1170.safetensors"
            ),
            "sha256": "29d6fa687c08cbf04bdee5c0fc92c54f5707baadc76276586a977696146efc4f",
        },
        "low_noise": {
            "path": Path(
                "/workspace/yifu/code/DiffSynth/models/train/"
                "finebio_atomic_phase_wan22_i2v_a14b_r128_512x384_16fps_gbs5/"
                "low_noise/step-1170.safetensors"
            ),
            "sha256": "f72489cd842c476f9f55704f12d02e7e7ec7bfdd5b6bc7f8093cedc3a38dd220",
        },
        "alpha": 1.0,
    },
    "r128_epoch2": {
        "high_noise": {
            "path": Path(
                "/workspace/yifu/code/DiffSynth/models/train/"
                "finebio_atomic_phase_wan22_i2v_a14b_r128_512x384_16fps_gbs5/"
                "high_noise/step-2340.safetensors"
            ),
            "sha256": "d0fe3d8994a378cba4fc13e5ffd2be15ee9593d694dd2f91091012d0ab6ca153",
        },
        "low_noise": {
            "path": Path(
                "/workspace/yifu/code/DiffSynth/models/train/"
                "finebio_atomic_phase_wan22_i2v_a14b_r128_512x384_16fps_gbs5/"
                "low_noise/step-2340.safetensors"
            ),
            "sha256": "3f9357a58312cc2bdebbbee0a84d7d289e23f6b38bbd04c8acfc39130e992766",
        },
        "alpha": 1.0,
    },
    "r256_latest": {
        "high_noise": {
            "path": Path(
                "/workspace/yifu/code/DiffSynth/models/train/"
                "finebio_atomic_phase_wan22_i2v_a14b_r256_a256_drop005_"
                "512x384_16fps_gbs5/high_noise/step-1170.safetensors"
            ),
            "sha256": "57009cbde296a9de117687d53efd2f4fe83a5d6d36fd7f124e0c18900eb861d5",
        },
        "low_noise": {
            "path": Path(
                "/workspace/yifu/code/DiffSynth/models/train/"
                "finebio_atomic_phase_wan22_i2v_a14b_r256_a256_drop005_"
                "512x384_16fps_gbs5/low_noise/step-1000.safetensors"
            ),
            "sha256": "3d1e01809a242f2f599e8e25531fe6cdcb776b50e26f7b76faa180f35201d3a3",
        },
        "alpha": 1.0,
    },
}

FPS = 16.0
EXPECTED_SAMPLES = 20
SEED_MODULUS = 2**32
SEED_OFFSETS = (0, 1, 2)
OFFICIAL_SAMPLER = {
    "num_inference_steps": 40,
    "cfg_scale": 3.5,
    "switch_dit_boundary": 0.9,
    "sigma_shift": 5.0,
    "quality": 9,
    "save_fps": FPS,
}
FROZEN_TILING = {"tile_size": [30, 52], "tile_stride": [15, 26], "vae_tiled": True}
CONDITIONING_IMAGE_POLICY_METADATA = {
    "historical_512x384": "already matches the 512x384 (4:3) canvas",
    "step2_832x480": "fit-black",
    "fit_black_832x480": (
        "fit 512x384 to 640x480, then add 96px black pillars on each side"
    ),
    "aspect_ratios": {
        "new_832x480": "26:15",
        "historical_512x384": "4:3",
    },
    "training_alignment": (
        "fit-black matches the Step-2 trained-canvas geometry, but the frozen "
        "evaluation source preprocessing is not byte-identical to the Step-2 "
        "training dataset"
    ),
    "comparison_scope": (
        "Step2 vs legacy LoRA bundle comparison"
    ),
    "bundle_changes": (
        "checkpoint, data policy, grouping/distribution, training-set size, "
        "optimization exposure, training canvas/spatial setting, and conditioning "
        "treatment"
    ),
    "attribution_limit": (
        "gains or losses cannot be attributed to resolution or clone padding alone"
    ),
}
BENCHMARK_CAVEATS = {
    "primary_exposure_mismatch": (
        "Both primary checkpoints are labeled one epoch, but legacy r128 epoch 1 "
        "has 1,170 updates versus 816 for Step2; datasets, global batch, "
        "grouping/distribution, training-set size, and optimization exposure differ, "
        "so they are not update- or sample-exposure-matched controls."
    ),
    "legacy_benchmark_and_ground_truth": (
        "The frozen 20-condition benchmark and GT come from the legacy source and "
        "may themselves contain clone-padded tails, so this is not a direct "
        "no-padding held-out benchmark."
    ),
    "paired_seed_labels": (
        "Same integer seeds across 512x384 and 832x480 are paired seed labels but "
        "not identical latent tensors because latent shapes differ."
    ),
    "bundled_change_attribution": (
        "The bundled change includes checkpoint, data policy, grouping/distribution, "
        "training-set size, optimization exposure, training canvas/spatial setting, "
        "and conditioning treatment, so no causal attribution to resolution or "
        "clone padding alone."
    ),
}
FRAMEWISE_DECODING_PROVENANCE = {
    "new_source_batches_required_value": False,
    "historical_field_absence_accepted": True,
}
VARIANTS: dict[str, dict[str, Any]] = {
    "r128_epoch1": {
        "source": "historical",
        "role": "primary_legacy",
        "role_label": "Primary legacy rank-128 one-epoch-labeled reference",
        "label": "Legacy r128 epoch 1 · primary · 512×384",
        "short": "Legacy r128 e1 · primary",
        "count_key": "wan_lora_videos",
        "width": 512,
        "height": 384,
        "training": "Legacy clone-padded data policy · trained 512×384",
        "training_data_policy": "legacy clone-padded",
        "training_canvas": "512×384",
        "native": "historical output 512×384",
        "color": "#dff0e1",
    },
    "step2_832": {
        "source": "new",
        "role": "primary_step2",
        "role_label": "Primary Step-2 rank-128 one-epoch-labeled reference",
        "label": "Step-2 r128 step 816 · primary · 832×480",
        "short": "Step-2 r128 s816 · primary",
        "count_key": "wan_lora_videos",
        "width": 832,
        "height": 480,
        "training": "No-padding v5 variable-length data · trained 832×480",
        "training_data_policy": "no-padding v5 variable-length",
        "training_canvas": "832×480",
        "native": "final paired r128 step 816 · generated 832×480",
        "color": "#f2c9cf",
    },
    "r128_epoch2": {
        "source": "historical",
        "role": "secondary_historical",
        "role_label": "Secondary historical rank-128 context",
        "label": "Legacy r128 epoch 2 · secondary · 512×384",
        "short": "Legacy r128 e2 · secondary",
        "count_key": "wan_lora_videos",
        "width": 512,
        "height": 384,
        "training": "Legacy clone-padded data policy · trained 512×384",
        "training_data_policy": "legacy clone-padded",
        "training_canvas": "512×384",
        "native": "historical output 512×384",
        "color": "#ebdef8",
    },
    "r256_latest": {
        "source": "historical",
        "role": "secondary_historical",
        "role_label": "Secondary historical rank-256 context",
        "label": "Legacy r256 latest · secondary · 512×384",
        "short": "Legacy r256 · secondary",
        "count_key": "wan_lora_videos",
        "width": 512,
        "height": 384,
        "training": "Legacy clone-padded data policy · trained 512×384",
        "training_data_policy": "legacy clone-padded",
        "training_canvas": "512×384",
        "native": "historical output 512×384",
        "color": "#f8e5bd",
    },
}
EXPECTED_GENERATED_MP4S = len(VARIANTS) * EXPECTED_SAMPLES * len(SEED_OFFSETS)
EXPECTED_GROUND_TRUTH_MP4S = EXPECTED_SAMPLES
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


def batch_root(output: Path, variant: str, offset: int) -> Path:
    parent = (
        HISTORICAL_OUTPUT if VARIANTS[variant]["source"] == "historical" else output
    )
    return parent / variant / f"seed_offset_{offset:02d}"


def validate_checkpoint_provenance(output: Path) -> dict[str, Any]:
    expected_by_path: dict[Path, str] = {}
    step2_result: dict[str, dict[str, Any]] = {}
    for expert, record in STEP2_CHECKPOINTS.items():
        path = Path(record["path"]).resolve()
        expected = str(record["sha256"])
        if not path.is_file():
            raise FileNotFoundError(f"Missing final Step-2 {expert} LoRA: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(
                f"Final Step-2 {expert} LoRA hash mismatch: {actual} != {expected}"
            )
        expected_by_path[path] = expected
        step2_result[expert] = {
            "path": str(path),
            "sha256": actual,
            "training_resolution": [832, 480],
            "step": 816,
        }

    provenance_path = output / "checkpoint_sha256.tsv"
    if not provenance_path.is_file():
        raise FileNotFoundError(provenance_path)
    lines = [
        line.strip()
        for line in provenance_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines or lines[0].split() != ["sha256", "path"]:
        raise ValueError(f"Malformed checkpoint provenance header: {provenance_path}")
    observed: dict[Path, str] = {}
    for line in lines[1:]:
        fields = line.split(maxsplit=1)
        if len(fields) != 2:
            raise ValueError(f"Malformed checkpoint provenance row: {line}")
        digest, raw_path = fields
        path = Path(raw_path).expanduser().resolve()
        if path in observed:
            raise ValueError(f"Duplicate checkpoint provenance path: {path}")
        observed[path] = digest
    if observed != expected_by_path:
        raise ValueError(
            "checkpoint_sha256.tsv does not exactly name the final Step-2 pair: "
            f"observed={observed}, expected={expected_by_path}"
        )

    historical_expected: dict[str, str] = {}
    historical_result: dict[str, dict[str, Any]] = {}
    for variant, binding in HISTORICAL_LORA_LABELS.items():
        variant_result: dict[str, Any] = {"alpha": binding["alpha"]}
        for expert in ("high_noise", "low_noise"):
            record = binding[expert]
            path = Path(record["path"])
            expected = str(record["sha256"])
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing historical {variant} {expert} LoRA: {path}"
                )
            actual = sha256_file(path)
            if actual != expected:
                raise ValueError(
                    f"Historical {variant} {expert} LoRA hash mismatch: "
                    f"{actual} != {expected}"
                )
            historical_expected[str(path)] = expected
            variant_result[expert] = {
                "path": str(path),
                "sha256": actual,
            }
        historical_result[variant] = variant_result

    historical_provenance_path = HISTORICAL_OUTPUT / "checkpoint_sha256.tsv"
    if not historical_provenance_path.is_file():
        raise FileNotFoundError(historical_provenance_path)
    historical_lines = [
        line.strip()
        for line in historical_provenance_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    if (
        not historical_lines
        or historical_lines[0].split() != ["sha256", "path"]
    ):
        raise ValueError(
            "Malformed historical checkpoint provenance header: "
            f"{historical_provenance_path}"
        )
    historical_observed: dict[str, str] = {}
    for line in historical_lines[1:]:
        fields = line.split(maxsplit=1)
        if len(fields) != 2:
            raise ValueError(f"Malformed historical checkpoint provenance row: {line}")
        digest, raw_path = fields
        if raw_path in historical_observed:
            raise ValueError(
                f"Duplicate historical checkpoint provenance path: {raw_path}"
            )
        historical_observed[raw_path] = digest
    if historical_observed != historical_expected:
        raise ValueError(
            "Historical checkpoint_sha256.tsv does not exactly equal the six "
            "hard-bound label path/hash pairs: "
            f"observed={historical_observed}, expected={historical_expected}"
        )
    return {
        "step2": step2_result,
        "historical": historical_result,
    }


def validate_launch_matrix(output: Path) -> list[dict[str, str]]:
    path = output / "launch_matrix.tsv"
    if not path.is_file():
        raise FileNotFoundError(path)
    expected_columns = [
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
        if reader.fieldnames != expected_columns:
            raise ValueError(
                "Malformed launch matrix columns: expected exact ordered header "
                f"{expected_columns}, got {reader.fieldnames}"
            )
        rows = list(reader)
    if len(rows) != 6:
        raise ValueError(
            f"Launch matrix must contain exactly six rows, got {len(rows)}"
        )
    if any(
        list(row) != expected_columns or any(value is None for value in row.values())
        for row in rows
    ):
        raise ValueError("Launch matrix contains a row with missing or extra columns")
    expected_keys = {
        ("step2_832", offset, rank)
        for offset in SEED_OFFSETS
        for rank in (0, 1)
    }
    observed_keys: set[tuple[str, int, int]] = set()
    observed_gpus: set[int] = set()
    high = str(Path(STEP2_CHECKPOINTS["high_noise"]["path"]).resolve())
    low = str(Path(STEP2_CHECKPOINTS["low_noise"]["path"]).resolve())
    for row in rows:
        try:
            key = (
                row["variant"],
                int(row["seed_offset"]),
                int(row["rank"]),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"Malformed launch-matrix row key: {row}") from error
        if key not in expected_keys or key in observed_keys:
            raise ValueError(f"Unexpected or duplicate launch-matrix row: {key}")
        observed_keys.add(key)
        variant, offset, rank = key
        try:
            world_size = int(row["world_size"])
            gpu = int(row["gpu"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{key}: malformed world_size or gpu") from error
        if world_size != 2:
            raise ValueError(f"{key}: world_size must be exactly 2")
        expected_gpu = offset * 2 + rank
        if gpu != expected_gpu:
            raise ValueError(
                f"{key}: GPU mapping drift: expected {expected_gpu}, got {gpu}"
            )
        if gpu in observed_gpus:
            raise ValueError(f"{key}: GPU {gpu} is not globally unique")
        observed_gpus.add(gpu)
        if row["framewise_decoding"] != "false":
            raise ValueError("framewise_decoding must be exactly 'false' on every launch row")
        expected_conditioning = {
            "conditioning_policy": "fit-black",
            "tile_size": "30,52",
            "tile_stride": "15,26",
        }
        for column, expected_value in expected_conditioning.items():
            actual_value = row.get(column)
            if actual_value != expected_value:
                raise ValueError(
                    f"Launch matrix {column} drift: expected exactly "
                    f"{expected_value!r}, got {actual_value!r}"
                )
        actual_protocol = {
            "num_inference_steps": int(row["steps"]),
            "cfg_scale": float(row["cfg"]),
            "switch_dit_boundary": float(row["boundary"]),
            "sigma_shift": float(row["sigma_shift"]),
            "quality": int(row["quality"]),
        }
        expected_protocol = {
            key: OFFICIAL_SAMPLER[key]
            for key in (
                "num_inference_steps",
                "cfg_scale",
                "switch_dit_boundary",
                "sigma_shift",
                "quality",
            )
        }
        if actual_protocol != expected_protocol:
            raise ValueError(f"{key}: launch-matrix sampler drift: {actual_protocol}")
        if (int(row["width"]), int(row["height"])) != (832, 480):
            raise ValueError(f"{key}: launch-matrix resolution drift")
        expected_output = batch_root(output, variant, offset).resolve()
        if Path(row["output"]).expanduser().resolve() != expected_output:
            raise ValueError(f"{key}: launch-matrix output drift")
        expected_loras = (high, low)
        if (row["high_lora"], row["low_lora"]) != expected_loras:
            raise ValueError(f"{key}: launch-matrix LoRA path drift")
    if observed_keys != expected_keys:
        raise ValueError(f"Launch matrix is incomplete: {expected_keys - observed_keys}")
    if observed_gpus != set(range(6)):
        raise ValueError(f"Launch matrix GPU set drift: {observed_gpus}")
    return rows


def checked_batch(
    output: Path, variant: str, offset: int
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
    count_key = VARIANTS[variant]["count_key"]
    if (
        report.get("complete") is not True
        or report.get("errors")
        or int(report.get(count_key, 0)) != EXPECTED_SAMPLES
    ):
        raise ValueError(f"Unverified generation batch: {root}")

    config = read_json(root / "generation_config.json")
    generation = config["generation"]
    spec = VARIANTS[variant]
    expected = {
        **OFFICIAL_SAMPLER,
        **FROZEN_TILING,
        "width": spec["width"],
        "height": spec["height"],
    }
    mismatches = {
        key: (generation.get(key), value)
        for key, value in expected.items()
        if generation.get(key) != value
    }
    if mismatches:
        raise ValueError(f"{root}: official-sampler config mismatch: {mismatches}")
    if (
        spec["source"] == "new"
        and generation.get("conditioning_image_policy") != "fit-black"
    ):
        raise ValueError(
            f"{root}: new batches require generation conditioning_image_policy "
            "to be 'fit-black'"
        )
    if (
        spec["source"] == "new"
        and generation.get("framewise_decoding") is not False
    ):
        raise ValueError(
            f"{root}: new batches require generation.framewise_decoding "
            "to be exactly false"
        )
    if (
        spec["source"] == "historical"
        and "framewise_decoding" in generation
        and generation["framewise_decoding"] is not False
    ):
        raise ValueError(
            f"{root}: historical batches may omit generation.framewise_decoding, "
            "but when present it must be exactly false"
        )
    if config.get("model", {}).get("id") != "Wan-AI/Wan2.2-I2V-A14B":
        raise ValueError(f"{root}: wrong Wan model")
    if int(config["seed_protocol"]["offset"]) != offset:
        raise ValueError(f"{root}: seed offset mismatch")

    lora = config.get("lora")
    if lora is None:
        raise ValueError(f"{root}: every displayed variant requires LoRA provenance")
    if variant in HISTORICAL_LORA_LABELS:
        historical_binding = HISTORICAL_LORA_LABELS[variant]
        if (
            lora.get("high_noise")
            != str(historical_binding["high_noise"]["path"])
            or lora.get("low_noise")
            != str(historical_binding["low_noise"]["path"])
            or lora.get("alpha") != historical_binding["alpha"]
        ):
            raise ValueError(
                f"{root}: historical {variant} LoRA label/path/alpha "
                "provenance mismatch"
            )
    elif variant == "step2_832":
        expected_high = Path(STEP2_CHECKPOINTS["high_noise"]["path"]).resolve()
        expected_low = Path(STEP2_CHECKPOINTS["low_noise"]["path"]).resolve()
        if (
            Path(lora["high_noise"]).expanduser().resolve() != expected_high
            or Path(lora["low_noise"]).expanduser().resolve() != expected_low
            or float(lora["alpha"]) != 1.0
        ):
            raise ValueError(f"{root}: final Step-2 LoRA-pair provenance mismatch")
    else:
        raise ValueError(f"{root}: variant has no exact LoRA provenance binding")

    rows = read_json(root / "manifest.json")
    if (
        len(rows) != EXPECTED_SAMPLES
        or len({row["clip_id"] for row in rows}) != EXPECTED_SAMPLES
    ):
        raise ValueError(f"{root}: invalid manifest size or duplicate clip IDs")
    return rows, config


def assemble_rows(
    output: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    batches: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    configs: dict[tuple[str, int], dict[str, Any]] = {}
    for variant in VARIANTS:
        for offset in SEED_OFFSETS:
            rows, config = checked_batch(output, variant, offset)
            batches[(variant, offset)] = {row["clip_id"]: row for row in rows}
            configs[(variant, offset)] = config

    canonical = sorted(
        batches[("r128_epoch1", 0)].values(), key=lambda row: int(row["ordinal"])
    )
    clip_ids = {row["clip_id"] for row in canonical}
    if any(set(rows) != clip_ids for rows in batches.values()):
        raise ValueError("Historical/new model/seed manifests have different clip IDs")

    canonical_negative = configs[("r128_epoch1", 0)]["generation"][
        "negative_prompt"
    ]
    result: list[dict[str, Any]] = []
    for source in canonical:
        clip_id = source["clip_id"]
        if source["prompt_sha256"] != hashlib.sha256(
            source["prompt"].encode()
        ).hexdigest():
            raise ValueError(f"{clip_id}: prompt hash mismatch")
        item = dict(source)
        item["effective_seeds"] = {}
        item["videos"] = {}
        for offset in SEED_OFFSETS:
            expected_seed = (int(source["seed"]) + offset) % SEED_MODULUS
            item["effective_seeds"][str(offset)] = expected_seed
            item["videos"][str(offset)] = {}
            for variant, spec in VARIANTS.items():
                row = batches[(variant, offset)][clip_id]
                for field in IDENTITY_FIELDS:
                    if row[field] != source[field]:
                        raise ValueError(
                            f"{clip_id}: {variant}/{offset} identity mismatch in {field}"
                        )
                actual_seed = int(row.get("wan_seed", row["seed"]))
                if actual_seed != expected_seed:
                    raise ValueError(
                        f"{clip_id}: {variant}/{offset} effective seed "
                        f"{actual_seed} != {expected_seed}"
                    )
                if offset and int(row.get("seed_offset", -1)) != offset:
                    raise ValueError(
                        f"{clip_id}: {variant}/{offset} lacks seed-offset provenance"
                    )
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
                        f"{clip_id}: invalid video path for {variant}/{offset}"
                    )
                item["videos"][str(offset)][variant] = str(video)
        result.append(item)

    for key, config in configs.items():
        if config["generation"].get("negative_prompt") != canonical_negative:
            raise ValueError(f"{key}: negative prompt differs from official batches")
    generation = {
        **OFFICIAL_SAMPLER,
        **FROZEN_TILING,
        "negative_prompt": canonical_negative,
        "canonical_identity_and_negative_prompt_source": (
            "historical r128_epoch1 seed_offset_00"
        ),
        "frame_count": "exact source-row length",
        "conditioning_image_policy": CONDITIONING_IMAGE_POLICY_METADATA,
        "framewise_decoding": FRAMEWISE_DECODING_PROVENANCE,
        "benchmark_caveats": BENCHMARK_CAVEATS,
        "resolutions": {
            variant: [spec["width"], spec["height"]]
            for variant, spec in VARIANTS.items()
        },
    }
    return result, generation


def relative(page: Path, media: str | Path) -> str:
    value = os.path.relpath(Path(media), page.parent).replace(os.sep, "/")
    return html.escape(value, quote=True)


def media_figure(
    path: str | Path,
    page: Path,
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
--fit-h:{fit_height}px;--label-color:{color}">
<figcaption><strong>{html.escape(label)}</strong><span>{html.escape(detail)}</span></figcaption>
<video controls muted loop playsinline preload="metadata" width="{width}" height="{height}">
<source src="{source}" type="video/mp4"></video>
<div class="media-link"><a href="{source}" target="_blank" rel="noopener">Open original MP4</a>
<span>{width}×{height}</span></div></figure>"""


def write_html(output: Path, rows: list[dict[str, Any]]) -> Path:
    page = output / "index.html"
    columns = "112px " + " ".join(
        f'{spec["width"]}px' for spec in VARIANTS.values()
    )
    headers = "".join(
        f"""<div class="model-head" style="--label-color:{spec['color']}">
<strong>{html.escape(spec['label'])}</strong>
<span>{html.escape(spec['training'])}</span>
<em>{html.escape(spec['native'])}</em></div>"""
        for spec in VARIANTS.values()
    )
    sections: list[str] = []
    for split in ("train", "test"):
        cards: list[str] = []
        for row in (candidate for candidate in rows if candidate["split"] == split):
            generated_rows: list[str] = []
            for offset in SEED_OFFSETS:
                effective_seed = row["effective_seeds"][str(offset)]
                cells = "".join(
                    media_figure(
                        row["videos"][str(offset)][variant],
                        page,
                        spec["short"],
                        (
                            f'{spec["native"]} · paired effective integer seed '
                            f"{effective_seed}"
                        ),
                        spec["width"],
                        spec["height"],
                        spec["color"],
                        f"variant-{variant}",
                    )
                    for variant, spec in VARIANTS.items()
                )
                generated_rows.append(
                    f"""<div class="seed-head"><strong>Seed {offset + 1}</strong>
<span>offset {offset}</span><code>{effective_seed}</code></div>{cells}"""
                )
            prompt = html.escape(row["prompt"])
            conditioning = relative(page, row["input_image"])
            ground_truth = media_figure(
                row["ground_truth"],
                page,
                "Ground-truth clip",
                "Frozen 512×384 reference",
                512,
                384,
                "#e7e7e7",
                "ground-truth",
            )
            cards.append(
                f"""<article class="sample {split}" data-clip="{html.escape(row['clip_id'])}">
<header><div><span class="split">{split}</span><h3>{html.escape(row['clip_id'])}</h3></div>
<dl><dt>source</dt><dd>{html.escape(row['source_video_id'])}</dd>
<dt>duration</dt><dd>{row['num_frames']}f @ {FPS:g}fps</dd>
<dt>protocol</dt><dd>{html.escape(row['protocol_title'])}</dd>
<dt>step</dt><dd>{row['step_order']}/{row['total_steps']}</dd>
<dt>phase</dt><dd>{row['phase_index']}/{row['phase_count']}</dd>
<dt>actions</dt><dd>{row['atomic_actions']}</dd></dl></header>
<div class="reference">
<figure class="media condition" style="--native-w:512px;--native-h:384px;--fit-h:240px">
<figcaption><strong>Conditioning frame</strong><span>Frozen source identity</span></figcaption>
<img src="{conditioning}" width="512" height="384" loading="lazy" alt="conditioning frame">
<div class="media-link"><a href="{conditioning}" target="_blank" rel="noopener">Open original image</a>
<span>512×384</span></div></figure>{ground_truth}
<div class="actions"><strong>Matched playback</strong>
<button type="button" onclick="cardAction(this,'play')">Play all generated</button>
<button type="button" onclick="cardAction(this,'pause')">Pause all</button>
<button type="button" onclick="cardAction(this,'reset')">Reset all</button>
<p>Every cell in a seed row shares identity, prompt, frame count, FPS, and effective seed.</p>
</div></div>
<div class="compare-scroll"><div class="compare">
<div class="corner">matched seed</div>{headers}{''.join(generated_rows)}</div></div>
<details><summary>Exact shared prompt · {row['prompt_words']} words</summary><pre>{prompt}</pre></details>
</article>"""
            )
        sections.append(
            f'<section id="{split}"><h2>{split.title()} split · {len(cards)} clips</h2>'
            f'{"".join(cards)}</section>'
        )

    benchmark_caveat_notice = " ".join(
        html.escape(caveat) for caveat in BENCHMARK_CAVEATS.values()
    )
    document = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FineBio Wan2.2 · Step2 vs legacy LoRA</title>
<style>
:root{{--ink:#19221d;--muted:#667169;--line:#d5ddd7;--paper:#fff;--wash:#f1f5f1;
--accent:#245a3c}}*{{box-sizing:border-box}}html{{scroll-behavior:smooth}}
body{{margin:0;background:var(--wash);color:var(--ink);
font-family:Inter,ui-sans-serif,system-ui,sans-serif}}
main{{margin:22px 14px 60px;min-width:0}}h1{{margin-bottom:8px}}.notice{{background:#eef8f2;
border:1px solid #a9d0b8;border-radius:12px;line-height:1.55;max-width:1500px;padding:13px 15px}}
.toolbar{{align-items:center;display:flex;gap:9px;position:sticky;top:0;z-index:5;
background:#f1f5f1ed;backdrop-filter:blur(8px);padding:12px 0}}.toolbar a,.toolbar button{{
background:#fff;border:1px solid var(--line);border-radius:999px;color:var(--ink);padding:7px 13px;
text-decoration:none}}button{{cursor:pointer}}.sample{{background:var(--paper);border:1px solid var(--line);
border-radius:14px;box-shadow:0 3px 15px #17251c0b;margin:18px 0;padding:14px}}
.sample.test{{border-left:5px solid #5378a6}}header{{align-items:start;display:flex;gap:18px;
justify-content:space-between;flex-wrap:wrap}}h3{{font-size:16px;margin:4px 0 0}}.split{{
background:#e8eee9;border-radius:999px;color:var(--muted);font-size:10px;font-weight:800;
letter-spacing:.08em;padding:3px 7px;text-transform:uppercase}}dl{{display:grid;
grid-template-columns:repeat(3,auto auto);gap:4px 9px;font-size:12px;margin:0}}dt{{color:var(--muted)}}
dd{{font-weight:750;margin:0}}.reference{{align-items:start;display:flex;gap:12px;margin-top:12px;
overflow-x:auto;padding-bottom:5px}}.actions{{align-self:center;min-width:250px;padding:8px}}
.actions button{{background:#fff;border:1px solid #b9c7bc;border-radius:7px;margin:7px 5px 0 0;
padding:7px 10px}}.actions p{{color:var(--muted);font-size:12px;line-height:1.4}}
.compare-scroll{{overflow-x:auto;overscroll-behavior-inline:contain;padding:0 0 12px}}
.compare{{display:grid;grid-template-columns:{columns};gap:9px;margin-top:14px;width:max-content}}
.corner,.model-head,.seed-head{{border-radius:8px;display:flex;font-size:12px;justify-content:center;
padding:9px;text-align:center}}.corner{{align-items:center;background:#edf0ed;color:var(--muted);
font-weight:800}}.model-head{{background:var(--label-color);flex-direction:column;gap:4px}}
.model-head span{{font-size:11px;font-weight:600}}.model-head em{{color:#4e5a52;font-size:10px}}
.seed-head{{align-items:center;background:#f3f5f3;flex-direction:column;gap:5px;font-weight:800}}
.seed-head span,.seed-head code{{color:var(--muted);font-size:10px;font-weight:550}}
figure.media{{background:#101410;border:0;border-radius:0;flex:0 0 var(--native-w);
margin:0;outline:1px solid var(--line);overflow:visible;width:var(--native-w)}}figure.media figcaption{{background:var(--label-color);
display:flex;flex-direction:column;font-size:12px;gap:3px;min-height:49px;padding:8px 9px}}
figure.media figcaption span{{color:#4e5a52;font-size:10px;font-weight:600}}
figure.media video,figure.media img{{background:#0d100e;display:block;height:var(--native-h);
max-height:none;max-width:none;object-fit:contain;width:var(--native-w)}}
.media-link{{align-items:center;background:#f7f8f7;display:flex;font-size:11px;
justify-content:space-between;padding:7px 9px}}.media-link a{{color:#225b8e;font-weight:750}}
.media-link span{{color:var(--muted)}}details{{margin-top:13px}}summary{{cursor:pointer;font-weight:750}}
pre{{background:#edf1ed;border-radius:8px;line-height:1.45;padding:12px;white-space:pre-wrap}}
body.fit-mode .compare{{grid-template-columns:112px repeat(4,320px)}}
body.fit-mode figure.media{{flex-basis:320px;width:320px}}
body.fit-mode figure.media video,body.fit-mode figure.media img{{height:var(--fit-h);width:320px}}
@media(max-width:750px){{dl{{grid-template-columns:auto 1fr}}main{{margin-inline:8px}}}}</style>
</head><body><main><h1>FineBio Wan2.2: Step2 vs legacy LoRA</h1>
<p class="notice"><strong>At 100% browser zoom, default display is native 1:1
model-output resolution.</strong>
The wide table intentionally scrolls horizontally: 512×384 files render at 512×384 pixels and
832×480 files render at 832×480 pixels. “Fit” changes display only; it does not alter files.
This report displays exactly 240 generated MP4s (4 LoRA variants × 20 samples × 3 paired integer-seed
labels), plus 20 ground-truth MP4s. The primary rank-128 package comparison places legacy
r128 epoch 1 beside Step-2 step 816. Both are labeled one epoch, but legacy r128 epoch 1 has
1,170 updates versus 816 for Step2, and their data, global batch, grouping/distribution,
training-set size, and optimization exposure differ. Legacy r128 epoch 2 and r256 latest are
secondary context. Historical outputs are 512×384 and their LoRAs used the
legacy clone-padded training-data policy. Step-2 outputs are generated at 832×480 and its final
paired LoRAs were trained at 832×480 on no-padding v5 variable-length data.
Historical 512×384 conditioning images already match their 4:3 canvas; Step-2 uses fit-black.
832×480 is 26:15 while the historical 512×384 setting is 4:3. At 832×480, fit-black fits
512×384 to 640×480 and adds 96px black pillars on each side. Fit-black matches the Step-2
trained-canvas geometry, but the frozen evaluation source preprocessing is not byte-identical
to the Step-2 training dataset. {benchmark_caveat_notice}
All rows use the official 40-step schedule, CFG 3.5, expert boundary 0.900, sigma shift 5,
quality 9, exact source frame count, and 16fps, with frozen tiling and framewise-decoding
checks. Historical and Step-2 media are reused in place; this report never copies or transcodes
media, exposes direct links to every original, and probes the conditioning images and MP4s.</p>
<div class="toolbar"><button id="fit-toggle" type="button" aria-pressed="false"
onclick="toggleFit()">Fit videos</button><a href="#train">Train · 10</a>
<a href="#test">Held-out test · 10</a><span id="display-mode">Native 1:1 display</span></div>
{''.join(sections)}</main><script>
function toggleFit() {{
  const enabled = document.body.classList.toggle('fit-mode');
  const button = document.getElementById('fit-toggle');
  button.setAttribute('aria-pressed', String(enabled));
  button.textContent = enabled ? 'Native 1:1' : 'Fit videos';
  document.getElementById('display-mode').textContent =
    enabled ? 'Fit display (files unchanged)' : 'Native 1:1 display';
}}
function cardAction(button, action) {{
  const videos = button.closest('.sample').querySelectorAll('.compare video');
  videos.forEach((video) => {{
    if (action === 'play') {{ video.currentTime = 0; video.play().catch(() => {{}}); }}
    if (action === 'pause') video.pause();
    if (action === 'reset') {{ video.pause(); video.currentTime = 0; }}
  }});
}}
</script></body></html>"""
    page.write_text(document, encoding="utf-8")
    return page


def probe(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        (
            "stream=codec_name,codec_tag_string,pix_fmt,width,height,"
            "r_frame_rate,nb_frames,nb_read_frames"
        ),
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


def probe_conditioning_image(path: Path) -> dict[str, int]:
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
        raise ValueError(f"Expected exactly one video/image stream: {path}")
    return {
        "width": int(streams[0]["width"]),
        "height": int(streams[0]["height"]),
    }


def verify_report(
    output: Path,
    rows: list[dict[str, Any]],
    page: Path,
    checkpoints: dict[str, Any],
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "complete": False,
        "samples": {
            split: sum(row["split"] == split for row in rows)
            for split in ("train", "test")
        },
        "sampler": OFFICIAL_SAMPLER,
        "tiling": FROZEN_TILING,
        "conditioning_image_policy": CONDITIONING_IMAGE_POLICY_METADATA,
        "framewise_decoding": FRAMEWISE_DECODING_PROVENANCE,
        "benchmark_caveats": BENCHMARK_CAVEATS,
        "comparison_scope": {
            "name": CONDITIONING_IMAGE_POLICY_METADATA["comparison_scope"],
            "bundle_changes": CONDITIONING_IMAGE_POLICY_METADATA["bundle_changes"],
            "attribution_limit": CONDITIONING_IMAGE_POLICY_METADATA[
                "attribution_limit"
            ],
        },
        "variant_roles": {
            variant: spec["role_label"] for variant, spec in VARIANTS.items()
        },
        "checkpoint_provenance": checkpoints,
        "display": {
            "default": "native_1_to_1",
            "native_1_to_1_browser_zoom_percent": 100,
            "fit_toggle": True,
            "fit_changes_display_only": True,
            "media_copied_or_transcoded": False,
        },
        "expected_media_counts": {
            "generated_mp4s": EXPECTED_GENERATED_MP4S,
            "ground_truth_mp4s": EXPECTED_GROUND_TRUTH_MP4S,
            "displayed_mp4s_total": (
                EXPECTED_GENERATED_MP4S + EXPECTED_GROUND_TRUTH_MP4S
            ),
            "formula": "4 variants x 20 samples x 3 seeds + 20 ground truth",
        },
        "conditioning_images": 0,
        "ground_truth_mp4s": 0,
        "generated_mp4s_total": 0,
        "generated_videos": {
            variant: {str(offset): 0 for offset in SEED_OFFSETS}
            for variant in VARIANTS
        },
        "errors": [],
    }
    errors: list[str] = report["errors"]
    if not page.is_file():
        errors.append("missing index.html")
    for row in rows:
        conditioning_image = Path(row["input_image"])
        if not conditioning_image.is_file():
            errors.append(f"{row['clip_id']}: missing conditioning image")
        else:
            try:
                actual_conditioning = probe_conditioning_image(conditioning_image)
            except (
                OSError,
                subprocess.SubprocessError,
                ValueError,
                KeyError,
            ) as error:
                errors.append(
                    f"{row['clip_id']} conditioning image: {error}"
                )
            else:
                expected_conditioning = {"width": 512, "height": 384}
                if actual_conditioning != expected_conditioning:
                    errors.append(
                        f"{row['clip_id']} conditioning image dimensions: "
                        f"actual={actual_conditioning}, "
                        f"expected={expected_conditioning}"
                    )
                else:
                    report["conditioning_images"] += 1
        media: list[tuple[str, str | None, int | None, Path, int, int]] = [
            ("original", None, None, Path(row["ground_truth"]), 512, 384)
        ]
        media.extend(
            (
                "generated",
                variant,
                offset,
                Path(row["videos"][str(offset)][variant]),
                spec["width"],
                spec["height"],
            )
            for offset in SEED_OFFSETS
            for variant, spec in VARIANTS.items()
        )
        for kind, variant, offset, path, width, height in media:
            if not path.is_file():
                errors.append(f"{row['clip_id']}: missing {path}")
                continue
            try:
                actual = probe(path)
            except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
                errors.append(f"{row['clip_id']} {kind}/{variant}/{offset}: {error}")
                continue
            expected = {
                "codec": "h264",
                "tag": "avc1",
                "pix_fmt": "yuv420p",
                "width": width,
                "height": height,
                "frames": int(row["num_frames"]),
                "fps": FPS,
            }
            mismatch = [
                key
                for key in ("codec", "tag", "pix_fmt", "width", "height", "frames")
                if actual[key] != expected[key]
            ]
            if abs(actual["fps"] - expected["fps"]) > 0.01:
                mismatch.append("fps")
            if mismatch:
                errors.append(
                    f"{row['clip_id']} {kind}/{variant}/{offset}: "
                    f"{mismatch}; actual={actual}, expected={expected}"
                )
            elif kind == "original":
                report["ground_truth_mp4s"] += 1
            else:
                report["generated_videos"][str(variant)][str(offset)] += 1
    report["generated_mp4s_total"] = sum(
        count
        for offsets in report["generated_videos"].values()
        for count in offsets.values()
    )
    for variant, offsets in report["generated_videos"].items():
        for offset, count in offsets.items():
            if count != EXPECTED_SAMPLES:
                errors.append(
                    f"{variant}/{offset}: generated MP4 count "
                    f"{count} != {EXPECTED_SAMPLES}"
                )
    if report["generated_mp4s_total"] != EXPECTED_GENERATED_MP4S:
        errors.append(
            "generated MP4 total "
            f"{report['generated_mp4s_total']} != {EXPECTED_GENERATED_MP4S}"
        )
    if report["ground_truth_mp4s"] != EXPECTED_GROUND_TRUTH_MP4S:
        errors.append(
            "ground-truth MP4 total "
            f"{report['ground_truth_mp4s']} != {EXPECTED_GROUND_TRUTH_MP4S}"
        )
    if page.is_file():
        page_text = page.read_text(encoding="utf-8")
        expected_displayed = (
            EXPECTED_GENERATED_MP4S + EXPECTED_GROUND_TRUTH_MP4S
        )
        if page_text.count("<video ") != expected_displayed:
            errors.append(
                "HTML displayed MP4 count "
                f"{page_text.count('<video ')} != {expected_displayed}"
            )
        if page_text.count(">Open original MP4</a>") != expected_displayed:
            errors.append(
                "HTML direct MP4 link count "
                f"{page_text.count('>Open original MP4</a>')} "
                f"!= {expected_displayed}"
            )
    report["complete"] = not errors
    write_json(output / "report_verification.json", report)
    if errors:
        raise ValueError("; ".join(errors))
    return report


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--output",
        type=lambda value: Path(value).expanduser().resolve(),
        default=DEFAULT_OUTPUT,
    )
    return result


def main() -> None:
    args = parser().parse_args()
    output = args.output.resolve()
    if not output.is_dir():
        raise FileNotFoundError(output)
    checkpoints = validate_checkpoint_provenance(output)
    launch_matrix = validate_launch_matrix(output)
    rows, generation = assemble_rows(output)
    review = {
        "title": "FineBio Wan2.2 Step2 vs legacy LoRA",
        "experiment_root": str(output),
        "historical_root": str(HISTORICAL_OUTPUT),
        "models": VARIANTS,
        "display_order": list(VARIANTS),
        "comparison_scope": {
            "name": CONDITIONING_IMAGE_POLICY_METADATA["comparison_scope"],
            "bundle_changes": CONDITIONING_IMAGE_POLICY_METADATA["bundle_changes"],
            "attribution_limit": CONDITIONING_IMAGE_POLICY_METADATA[
                "attribution_limit"
            ],
        },
        "benchmark_caveats": BENCHMARK_CAVEATS,
        "seed_offsets": list(SEED_OFFSETS),
        "generation": generation,
        "checkpoint_provenance": checkpoints,
        "launch_matrix": launch_matrix,
        "media_counts": {
            "generated_mp4s": EXPECTED_GENERATED_MP4S,
            "ground_truth_mp4s": EXPECTED_GROUND_TRUTH_MP4S,
            "displayed_mp4s_total": (
                EXPECTED_GENERATED_MP4S + EXPECTED_GROUND_TRUTH_MP4S
            ),
            "formula": "4 variants x 20 samples x 3 seeds + 20 ground truth",
        },
        "media_policy": {
            "historical_media_reused_in_place": True,
            "step2_media_reused_in_place": True,
            "copied": False,
            "transcoded": False,
            "html_default_display": "native_1_to_1",
            "native_1_to_1_browser_zoom_percent": 100,
            "fit_changes_display_only": True,
            "fit_black_is_conditioning_preprocessing_not_media_transcoding": True,
            "direct_original_links": True,
        },
        "samples": rows,
    }
    write_json(output / "review_manifest.json", review)
    page = write_html(output, rows)
    report = verify_report(output, rows, page, checkpoints)
    print(json.dumps(report, indent=2))
    print(f"Wrote {page}")


if __name__ == "__main__":
    main()
