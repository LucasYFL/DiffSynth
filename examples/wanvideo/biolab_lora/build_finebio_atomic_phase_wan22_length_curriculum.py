#!/usr/bin/env python3
"""Build or verify deterministic length-curriculum views of finalized v5 data.

The source dataset is immutable input.  A build requires its finalized
``TRAINING_HANDOFF.json`` and the two metadata files bound by that handoff.  It
publishes the complete curriculum directory with one atomic directory rename;
an existing version is never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


CURRICULUM_SCHEMA_VERSION = 1
CURRICULUM_VERSION = "finebio-wan22-v5-cumulative-length-121-161-337-v1"
OUTPUT_SUBDIR = "curriculum_length_121_161_337_v1"
HANDOFF_FILENAME = "TRAINING_HANDOFF.json"
SOURCE_FILES = {
    "train": "metadata_train.csv",
    "test": "metadata_test.csv",
}
POLICY_VERSION = "finebio-atomic-phase-wan4n1-nopad-target10-min81-sourcepts-v5"
EXPECTED_FPS = 16
EXPECTED_RESOLUTION = [512, 384]
EXPECTED_MIN_FRAMES = 81
FRAME_CEILING = 337
THRESHOLDS = (121, 161, 337)
STAGE_NAMES = tuple(f"le{threshold}" for threshold in THRESHOLDS)
WORLD_SIZE = 6
PER_DEVICE_BATCH_SIZE = 1
GLOBAL_BATCH_SIZE = WORLD_SIZE * PER_DEVICE_BATCH_SIZE
FIXED_VALIDATION_BANDS = (
    ("le121", 12, lambda frames: frames <= 121),
    ("125_to_161", 18, lambda frames: 125 <= frames <= 161),
    ("ge165", 18, lambda frames: 165 <= frames <= FRAME_CEILING),
)
OUTPUT_FILES = (
    *(f"metadata_train_le{threshold}.csv" for threshold in THRESHOLDS),
    *(f"metadata_test_le{threshold}.csv" for threshold in THRESHOLDS),
    "metadata_validation_fixed48.csv",
    "metadata_probe_121.csv",
    "metadata_probe_161.csv",
    "metadata_probe_333.csv",
    "CURRICULUM_MANIFEST.json",
)
CSV_FIELDS = (
    "video",
    "prompt",
    "input_image",
    "clip_id",
    "split",
    "source_video_id",
    "source_protocol_id",
    "step_id",
    "step_order",
    "phase_index",
    "phase_count",
    "num_frames",
    "processed_fps",
    "output_width",
    "output_height",
    "temporal_support_s",
    "num_atomic_actions",
    "atomic_labels_json",
    "atomic_actions_json",
    "prompt_sha256",
    "video_sha256",
    "input_image_sha256",
    "policy_version",
    "policy_fingerprint",
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def path_arg(value: str) -> Path:
    return Path(value).expanduser().resolve()


def json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_sha256(value: Any, description: str) -> str:
    digest = str(value)
    if not SHA256_RE.fullmatch(digest):
        raise ValueError(f"{description} is not a lowercase SHA-256 digest")
    return digest


def require_exact_int(value: Any, description: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{description} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{description} must be an integer") from error
    if isinstance(value, str) and value != str(result):
        raise ValueError(f"{description} is not a canonical integer")
    return result


def require_handoff(dataset_root: Path) -> tuple[dict[str, Any], str]:
    path = dataset_root / HANDOFF_FILENAME
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Missing regular finalized handoff: {path}")
    try:
        handoff = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid {path}") from error
    if not isinstance(handoff, dict):
        raise ValueError(f"{path} must contain a JSON object")

    exact_values = {
        "schema_version": 1,
        "training_handoff_ready": True,
        "training_authorized": False,
        "source_extraction_complete": True,
        "all_exact_decoded_frame0_png_match": True,
        "temporal_padding_frames": 0,
        "policy_version": POLICY_VERSION,
        "fps": EXPECTED_FPS,
        "frame_ceiling": FRAME_CEILING,
    }
    for key, expected in exact_values.items():
        if handoff.get(key) != expected:
            raise ValueError(
                f"{HANDOFF_FILENAME} {key}={handoff.get(key)!r}, expected {expected!r}"
            )
    require_sha256(handoff.get("policy_fingerprint"), "handoff policy_fingerprint")
    resolution = handoff.get("resolution")
    if not isinstance(resolution, list) or len(resolution) != 2:
        raise ValueError("TRAINING_HANDOFF resolution must be [width, height]")
    width, height = (
        require_exact_int(resolution[0], "handoff width"),
        require_exact_int(resolution[1], "handoff height"),
    )
    if [width, height] != EXPECTED_RESOLUTION:
        raise ValueError(
            "TRAINING_HANDOFF resolution must be exactly "
            f"{EXPECTED_RESOLUTION}, got {[width, height]}"
        )
    contract = handoff.get("required_training_contract")
    if not isinstance(contract, dict):
        raise ValueError("TRAINING_HANDOFF required_training_contract is missing")
    required_contract = {
        "batch_size": 1,
        "height_and_width_must_be_explicit": True,
        "resolution_must_equal_materialized_media": True,
        "num_frames_must_be_explicit": True,
        "num_frames_rule": "exact_approved_frame_ceiling_and_4n+1",
        "temporal_truncation_authorized": False,
        "legacy_16n1_adapter_authorized": False,
    }
    for key, expected in required_contract.items():
        if contract.get(key) != expected:
            raise ValueError(f"TRAINING_HANDOFF training contract {key} mismatch")
    hashes = handoff.get("metadata_sha256")
    if not isinstance(hashes, dict):
        raise ValueError("TRAINING_HANDOFF metadata_sha256 is missing")
    for split in SOURCE_FILES:
        require_sha256(hashes.get(split), f"handoff {split} metadata hash")
    return handoff, sha256_file(path)


def read_source_csv(
    dataset_root: Path,
    split: str,
    expected_sha256: str,
) -> list[dict[str, str]]:
    path = dataset_root / SOURCE_FILES[split]
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(f"Missing regular source metadata: {path}")
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"{path}: hash differs from TRAINING_HANDOFF.json")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CSV_FIELDS:
            raise ValueError(
                f"{path}: columns differ from the finalized v5 metadata contract"
            )
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: source metadata is empty")
    for index, row in enumerate(rows, start=2):
        if None in row or set(row) != set(CSV_FIELDS):
            raise ValueError(f"{path}:{index}: malformed CSV row")
    return rows


def safe_relative_media_path(value: str, kind: str, split: str, clip_id: str) -> None:
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or ".." in path.parts
        or path.parts[:2] != (kind, split)
    ):
        raise ValueError(f"{clip_id}: unsafe or split-inconsistent {kind} path")


def row_labels(row: dict[str, str]) -> list[str]:
    clip_id = row["clip_id"]
    try:
        labels = json.loads(row["atomic_labels_json"])
        actions = json.loads(row["atomic_actions_json"])
    except json.JSONDecodeError as error:
        raise ValueError(f"{clip_id}: invalid atomic action JSON") from error
    if (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(label, str) and label for label in labels)
    ):
        raise ValueError(f"{clip_id}: atomic_labels_json must be non-empty strings")
    if not isinstance(actions, list) or len(actions) != len(labels):
        raise ValueError(f"{clip_id}: action and label lengths differ")
    action_labels: list[str] = []
    for action in actions:
        if not isinstance(action, dict) or not isinstance(
            action.get("atomic_label"), str
        ):
            raise ValueError(f"{clip_id}: malformed atomic action")
        action_labels.append(action["atomic_label"])
    if action_labels != labels:
        raise ValueError(f"{clip_id}: atomic action labels differ from label list")
    if require_exact_int(row["num_atomic_actions"], f"{clip_id} action count") != len(
        labels
    ):
        raise ValueError(f"{clip_id}: num_atomic_actions mismatch")
    return labels


def validate_rows(
    rows_by_split: dict[str, list[dict[str, str]]],
    handoff: dict[str, Any],
) -> None:
    width, height = map(int, handoff["resolution"])
    fingerprint = str(handoff["policy_fingerprint"])
    seen_clips: set[str] = set()
    sources_by_split: dict[str, set[str]] = {"train": set(), "test": set()}
    frame_counts: Counter[int] = Counter()

    for declared_split, rows in rows_by_split.items():
        for row in rows:
            clip_id = row["clip_id"]
            if not clip_id or clip_id in seen_clips:
                raise ValueError(f"Missing or duplicate clip_id: {clip_id!r}")
            seen_clips.add(clip_id)
            if row["split"] != declared_split:
                raise ValueError(f"{clip_id}: split differs from source metadata file")
            source_id = row["source_video_id"]
            if not source_id:
                raise ValueError(f"{clip_id}: missing source_video_id")
            sources_by_split[declared_split].add(source_id)
            frames = require_exact_int(row["num_frames"], f"{clip_id} num_frames")
            if (
                frames < EXPECTED_MIN_FRAMES
                or frames > FRAME_CEILING
                or (frames - 1) % 4
            ):
                raise ValueError(f"{clip_id}: num_frames violates v5 4n+1 policy")
            frame_counts[frames] += 1
            if require_exact_int(row["processed_fps"], f"{clip_id} FPS") != EXPECTED_FPS:
                raise ValueError(f"{clip_id}: processed_fps mismatch")
            if (
                require_exact_int(row["output_width"], f"{clip_id} width") != width
                or require_exact_int(row["output_height"], f"{clip_id} height")
                != height
            ):
                raise ValueError(f"{clip_id}: resolution differs from handoff")
            if row["policy_version"] != POLICY_VERSION:
                raise ValueError(f"{clip_id}: policy_version mismatch")
            if row["policy_fingerprint"] != fingerprint:
                raise ValueError(f"{clip_id}: policy_fingerprint mismatch")
            safe_relative_media_path(row["video"], "videos", declared_split, clip_id)
            safe_relative_media_path(
                row["input_image"], "input_images", declared_split, clip_id
            )
            for hash_field in (
                "prompt_sha256",
                "video_sha256",
                "input_image_sha256",
            ):
                require_sha256(row[hash_field], f"{clip_id} {hash_field}")
            row_labels(row)

    if sources_by_split["train"] & sources_by_split["test"]:
        raise ValueError("Source-video leakage between train and test metadata")
    all_rows = rows_by_split["train"] + rows_by_split["test"]
    if len(all_rows) != require_exact_int(handoff.get("clips"), "handoff clips"):
        raise ValueError("Source row count differs from TRAINING_HANDOFF")
    expected_split_counts = handoff.get("clips_by_split")
    if expected_split_counts != {
        split: len(rows_by_split[split]) for split in ("test", "train")
    }:
        raise ValueError("Source split counts differ from TRAINING_HANDOFF")
    expected_source_counts = handoff.get("source_videos_by_split")
    if expected_source_counts != {
        split: len(sources_by_split[split]) for split in ("train", "test")
    }:
        raise ValueError("Source-video counts differ from TRAINING_HANDOFF")
    expected_buckets = {
        str(frames): count for frames, count in sorted(frame_counts.items())
    }
    if handoff.get("frame_buckets") != expected_buckets:
        raise ValueError("Source frame buckets differ from TRAINING_HANDOFF")
    if min(frame_counts) != EXPECTED_MIN_FRAMES:
        raise ValueError(f"Expected finalized v5 minimum of {EXPECTED_MIN_FRAMES} frames")
    if handoff.get("min_num_frames") != min(frame_counts):
        raise ValueError("Minimum frame count differs from TRAINING_HANDOFF")
    if handoff.get("max_num_frames") != max(frame_counts):
        raise ValueError("Maximum frame count differs from TRAINING_HANDOFF")


def load_source(
    dataset_root: Path,
) -> tuple[dict[str, Any], str, dict[str, list[dict[str, str]]]]:
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root is not a directory: {dataset_root}")
    handoff, handoff_sha256 = require_handoff(dataset_root)
    rows_by_split = {
        split: read_source_csv(
            dataset_root,
            split,
            str(handoff["metadata_sha256"][split]),
        )
        for split in ("train", "test")
    }
    validate_rows(rows_by_split, handoff)
    return handoff, handoff_sha256, rows_by_split


def stable_hash_rank(salt: str, clip_id: str) -> str:
    return hashlib.sha256(f"{salt}\0{clip_id}".encode("utf-8")).hexdigest()


def stable_select(
    rows: list[dict[str, str]],
    count: int,
    *,
    salt: str,
) -> list[dict[str, str]]:
    if len(rows) < count:
        raise ValueError(f"{salt}: need {count} rows, found {len(rows)}")
    indices = sorted(
        range(len(rows)),
        key=lambda index: (stable_hash_rank(salt, rows[index]["clip_id"]), index),
    )[:count]
    return [rows[index] for index in sorted(indices)]


def source_diverse_select(
    rows: list[dict[str, str]],
    count: int,
    *,
    salt: str,
) -> list[dict[str, str]]:
    """Select deterministically, maximizing distinct sources before repeats."""
    if len(rows) < count:
        raise ValueError(f"{salt}: need {count} rows, found {len(rows)}")
    ranked = sorted(
        range(len(rows)),
        key=lambda index: (stable_hash_rank(salt, rows[index]["clip_id"]), index),
    )
    selected: list[int] = []
    used_sources: set[str] = set()
    for index in ranked:
        source_id = rows[index]["source_video_id"]
        if source_id not in used_sources:
            selected.append(index)
            used_sources.add(source_id)
            if len(selected) == count:
                break
    if len(selected) < count:
        selected_set = set(selected)
        selected.extend(
            index
            for index in ranked
            if index not in selected_set
        )
        selected = selected[:count]
    return [rows[index] for index in sorted(selected)]


def build_fixed_validation(test_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    selected_ids: set[str] = set()
    selected: list[dict[str, str]] = []
    for band_name, count, predicate in FIXED_VALIDATION_BANDS:
        candidates = [
            row for row in test_rows if predicate(int(row["num_frames"]))
        ]
        band_rows = source_diverse_select(
            candidates,
            count,
            salt=f"{CURRICULUM_VERSION}:fixed48:{band_name}",
        )
        selected.extend(band_rows)
        selected_ids.update(row["clip_id"] for row in band_rows)
    if len(selected_ids) != 48:
        raise ValueError("Fixed validation bands do not produce 48 distinct clips")
    return [row for row in test_rows if row["clip_id"] in selected_ids]


def build_probe_121(train_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    exact = [row for row in train_rows if int(row["num_frames"]) == 121]
    if len(exact) >= 12:
        return stable_select(
            exact, 12, salt=f"{CURRICULUM_VERSION}:probe121:exact"
        )
    eligible = [row for row in train_rows if int(row["num_frames"]) <= 121]
    exact_ids = {row["clip_id"] for row in exact}
    fallback = [row for row in eligible if row["clip_id"] not in exact_ids]
    ranked_fallback = sorted(
        fallback,
        key=lambda row: (
            -int(row["num_frames"]),
            stable_hash_rank(f"{CURRICULUM_VERSION}:probe121:fallback", row["clip_id"]),
        ),
    )
    chosen_ids = exact_ids | {
        row["clip_id"] for row in ranked_fallback[: 12 - len(exact)]
    }
    if len(chosen_ids) != 12:
        raise ValueError("probe121 requires at least 12 train rows at or below 121")
    return [row for row in train_rows if row["clip_id"] in chosen_ids]


def build_probe_161(train_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    exact = [row for row in train_rows if int(row["num_frames"]) == 161]
    return stable_select(exact, 12, salt=f"{CURRICULUM_VERSION}:probe161:exact")


def build_probe_333(train_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    if max(int(row["num_frames"]) for row in train_rows) != 333:
        raise ValueError("probe333 requires the finalized train maximum to be 333")
    ranked = sorted(
        range(len(train_rows)),
        key=lambda index: (
            -int(train_rows[index]["num_frames"]),
            stable_hash_rank(
                f"{CURRICULUM_VERSION}:probe333:longest",
                train_rows[index]["clip_id"],
            ),
        ),
    )
    selected = ranked[:12]
    if len(selected) != 12 or not any(
        int(train_rows[index]["num_frames"]) == 333 for index in selected
    ):
        raise ValueError("probe333 must contain 12 rows and include max-333 media")
    return [train_rows[index] for index in sorted(selected)]


def expected_views(
    rows_by_split: dict[str, list[dict[str, str]]],
) -> dict[str, list[dict[str, str]]]:
    views: dict[str, list[dict[str, str]]] = {}
    for split in ("train", "test"):
        for threshold in THRESHOLDS:
            views[f"metadata_{split}_le{threshold}.csv"] = [
                row
                for row in rows_by_split[split]
                if int(row["num_frames"]) <= threshold
            ]
    views["metadata_validation_fixed48.csv"] = build_fixed_validation(
        rows_by_split["test"]
    )
    views["metadata_probe_121.csv"] = build_probe_121(rows_by_split["train"])
    views["metadata_probe_161.csv"] = build_probe_161(rows_by_split["train"])
    views["metadata_probe_333.csv"] = build_probe_333(rows_by_split["train"])
    validate_nested_views(views)
    return views


def validate_nested_views(views: dict[str, list[dict[str, str]]]) -> None:
    for split in ("train", "test"):
        previous: set[str] = set()
        source_order = {
            row["clip_id"]: index
            for index, row in enumerate(views[f"metadata_{split}_le337.csv"])
        }
        for threshold in THRESHOLDS:
            rows = views[f"metadata_{split}_le{threshold}.csv"]
            ids = [row["clip_id"] for row in rows]
            if previous - set(ids):
                raise ValueError(f"{split} cumulative stage sets are not nested")
            if ids != sorted(ids, key=source_order.__getitem__):
                raise ValueError(f"{split} cumulative stage changed source row order")
            if any(int(row["num_frames"]) > threshold for row in rows):
                raise ValueError(f"{split} stage le{threshold} exceeds threshold")
            previous = set(ids)


def render_csv(rows: list[dict[str, str]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=CSV_FIELDS,
        lineterminator="\r\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def clip_set_sha256(rows: Iterable[dict[str, str]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(row["clip_id"].encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def summarize_rows(
    filename: str,
    rows: list[dict[str, str]],
    metadata_sha256: str,
) -> dict[str, Any]:
    frame_counts = Counter(int(row["num_frames"]) for row in rows)
    label_counts: Counter[str] = Counter()
    for row in rows:
        label_counts.update(json.loads(row["atomic_labels_json"]))
    return {
        "filename": filename,
        "metadata_sha256": metadata_sha256,
        "rows": len(rows),
        "source_videos": len({row["source_video_id"] for row in rows}),
        "total_frames": sum(
            frames * count for frames, count in frame_counts.items()
        ),
        "min_num_frames": min(frame_counts) if frame_counts else None,
        "max_num_frames": max(frame_counts) if frame_counts else None,
        "frame_buckets": {
            str(frames): count for frames, count in sorted(frame_counts.items())
        },
        "atomic_action_occurrences": sum(label_counts.values()),
        "unique_atomic_labels": len(label_counts),
        "atomic_label_counts": dict(sorted(label_counts.items())),
        "ordered_clip_ids_sha256": clip_set_sha256(rows),
    }


def six_gpu_ledger(rows: list[dict[str, str]]) -> dict[str, Any]:
    steps = math.ceil(len(rows) / GLOBAL_BATCH_SIZE)
    sampler_slots = steps * GLOBAL_BATCH_SIZE
    padding_slots = sampler_slots - len(rows)
    return {
        "world_size": WORLD_SIZE,
        "per_device_batch_size": PER_DEVICE_BATCH_SIZE,
        "global_batch_size": GLOBAL_BATCH_SIZE,
        "source_rows_per_epoch": len(rows),
        "source_frames_per_epoch": sum(int(row["num_frames"]) for row in rows),
        "source_atomic_action_occurrences_per_epoch": sum(
            int(row["num_atomic_actions"]) for row in rows
        ),
        "optimizer_steps_per_epoch": steps,
        "sampler_slots_per_epoch": sampler_slots,
        "sampler_padding_slots_per_epoch": padding_slots,
        "sampler_padding_fraction": {
            "numerator": padding_slots,
            "denominator": sampler_slots,
        },
        "padding_clip_identities": (
            "assigned by the seeded distributed sampler, not by metadata"
        ),
    }


def exposure_summary(
    train_rows: list[dict[str, str]],
    stage_ledgers: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    band_specs = (
        ("le121", lambda frames: frames <= 121, 3),
        ("125_to_161", lambda frames: 125 <= frames <= 161, 2),
        ("165_to_337", lambda frames: 165 <= frames <= FRAME_CEILING, 1),
    )
    band_summaries: dict[str, Any] = {}
    exposed_label_counts: Counter[str] = Counter()
    source_row_exposures = 0
    source_frame_exposures = 0
    source_action_exposures = 0
    exposure_histogram: Counter[int] = Counter()
    for band_name, predicate, stage_count in band_specs:
        rows = [row for row in train_rows if predicate(int(row["num_frames"]))]
        labels: Counter[str] = Counter()
        for row in rows:
            labels.update(json.loads(row["atomic_labels_json"]))
        row_exposures = len(rows) * stage_count
        frame_exposures = (
            sum(int(row["num_frames"]) for row in rows) * stage_count
        )
        action_exposures = sum(labels.values()) * stage_count
        source_row_exposures += row_exposures
        source_frame_exposures += frame_exposures
        source_action_exposures += action_exposures
        exposure_histogram[stage_count] += len(rows)
        exposed_label_counts.update(
            {label: count * stage_count for label, count in labels.items()}
        )
        band_summaries[band_name] = {
            "train_rows": len(rows),
            "stages_seen_per_clip": stage_count,
            "source_row_exposures": row_exposures,
            "source_frame_exposures": frame_exposures,
            "source_atomic_action_exposures": action_exposures,
            "unique_atomic_labels": len(labels),
        }
    expected_row_exposures = sum(
        ledger["source_rows_per_epoch"] for ledger in stage_ledgers.values()
    )
    if expected_row_exposures != source_row_exposures:
        raise ValueError("Curriculum source-exposure accounting mismatch")
    return {
        "assumption": "one_epoch_per_cumulative_stage_in_stage_order",
        "stage_epochs": {name: 1 for name in STAGE_NAMES},
        "eligibility_bands": band_summaries,
        "per_clip_stage_exposure_histogram": {
            str(count): clips for count, clips in sorted(exposure_histogram.items())
        },
        "source_train_row_exposures": source_row_exposures,
        "source_train_frame_exposures": source_frame_exposures,
        "source_atomic_action_exposures": source_action_exposures,
        "atomic_label_exposure_counts": dict(sorted(exposed_label_counts.items())),
        "six_gpu_optimizer_steps": sum(
            ledger["optimizer_steps_per_epoch"] for ledger in stage_ledgers.values()
        ),
        "six_gpu_sampler_slot_exposures": sum(
            ledger["sampler_slots_per_epoch"] for ledger in stage_ledgers.values()
        ),
        "six_gpu_sampler_padding_slot_exposures": sum(
            ledger["sampler_padding_slots_per_epoch"]
            for ledger in stage_ledgers.values()
        ),
        "note": (
            "Source exposures exclude distributed-sampler padding because the "
            "duplicated clip identities depend on the launcher's seeded sampler."
        ),
    }


def fixed_validation_band_counts(
    rows: list[dict[str, str]],
) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for name, wanted, predicate in FIXED_VALIDATION_BANDS:
        band_rows = [row for row in rows if predicate(int(row["num_frames"]))]
        if len(band_rows) != wanted:
            raise ValueError(f"Fixed validation {name} count mismatch")
        result[name] = {
            "rows": len(band_rows),
            "unique_source_videos": len(
                {row["source_video_id"] for row in band_rows}
            ),
        }
    return result


def build_manifest(
    handoff: dict[str, Any],
    handoff_sha256: str,
    rows_by_split: dict[str, list[dict[str, str]]],
    views: dict[str, list[dict[str, str]]],
    view_hashes: dict[str, str],
) -> dict[str, Any]:
    stages: dict[str, Any] = {}
    stage_ledgers: dict[str, dict[str, Any]] = {}
    for threshold, stage_name in zip(THRESHOLDS, STAGE_NAMES):
        train_name = f"metadata_train_le{threshold}.csv"
        test_name = f"metadata_test_le{threshold}.csv"
        ledger = six_gpu_ledger(views[train_name])
        stage_ledgers[stage_name] = ledger
        stages[stage_name] = {
            "stage_index": len(stages) + 1,
            "max_num_frames": threshold,
            "cumulative": True,
            "train": summarize_rows(
                train_name, views[train_name], view_hashes[train_name]
            ),
            "test": summarize_rows(
                test_name, views[test_name], view_hashes[test_name]
            ),
            "six_gpu_one_epoch": ledger,
        }
    fixed_name = "metadata_validation_fixed48.csv"
    fixed_rows = views[fixed_name]
    probes: dict[str, Any] = {}
    for frames in (121, 161, 333):
        name = f"metadata_probe_{frames}.csv"
        probes[str(frames)] = {
            **summarize_rows(name, views[name], view_hashes[name]),
            "purpose": "two_global_six_gpu_steps_only",
            "six_gpu_optimizer_steps": 2,
            "selection": {
                121: "prefer_exact_121_then_closest_shorter",
                161: "exact_161",
                333: "twelve_longest_including_max_333",
            }[frames],
        }
    return {
        "schema_version": CURRICULUM_SCHEMA_VERSION,
        "curriculum_version": CURRICULUM_VERSION,
        "output_subdir": OUTPUT_SUBDIR,
        "training_authorized": False,
        "stage_order": list(STAGE_NAMES),
        "thresholds": list(THRESHOLDS),
        "columns": list(CSV_FIELDS),
        "source_dataset": {
            "handoff": HANDOFF_FILENAME,
            "handoff_sha256": handoff_sha256,
            "metadata_train_sha256": handoff["metadata_sha256"]["train"],
            "metadata_test_sha256": handoff["metadata_sha256"]["test"],
            "clips": handoff["clips"],
            "resolution": handoff["resolution"],
            "fps": handoff["fps"],
            "frame_ceiling": handoff["frame_ceiling"],
            "policy_version": handoff["policy_version"],
            "policy_fingerprint": handoff["policy_fingerprint"],
            "temporal_padding_frames": 0,
        },
        "invariants": {
            "source_row_order_and_columns_preserved": True,
            "unique_clip_ids_across_splits": True,
            "source_video_disjoint_train_test": True,
            "all_frame_counts_4n1": True,
            "all_rows_match_handoff_resolution_fps_policy": True,
            "cumulative_train_sets_nested": True,
            "cumulative_test_sets_nested": True,
            "le337_equals_full_finalized_split": True,
        },
        "stages": stages,
        "fixed_validation": {
            **summarize_rows(fixed_name, fixed_rows, view_hashes[fixed_name]),
            "split": "test",
            "constant_for_all_stages": True,
            "global_batch_divisible": len(fixed_rows) % GLOBAL_BATCH_SIZE == 0,
            "selection": (
                "stable_sha256_rank_with_distinct_source_video_first_per_band"
            ),
            "bands": fixed_validation_band_counts(fixed_rows),
        },
        "probes": probes,
        "curriculum_exposure": exposure_summary(
            rows_by_split["train"], stage_ledgers
        ),
        "files_sha256": dict(sorted(view_hashes.items())),
        "builder": {
            "path": (
                "examples/wanvideo/biolab_lora/"
                "build_finebio_atomic_phase_wan22_length_curriculum.py"
            ),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
    }


def expected_artifacts(
    handoff: dict[str, Any],
    handoff_sha256: str,
    rows_by_split: dict[str, list[dict[str, str]]],
) -> tuple[dict[str, list[dict[str, str]]], dict[str, bytes], dict[str, Any]]:
    views = expected_views(rows_by_split)
    rendered = {filename: render_csv(rows) for filename, rows in views.items()}
    hashes = {
        filename: sha256_bytes(content) for filename, content in rendered.items()
    }
    manifest = build_manifest(
        handoff,
        handoff_sha256,
        rows_by_split,
        views,
        hashes,
    )
    rendered["CURRICULUM_MANIFEST.json"] = json_bytes(manifest)
    return views, rendered, manifest


def write_durable(path: Path, content: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def verify_directory(
    output_dir: Path,
    expected_rendered: dict[str, bytes],
    expected_manifest: dict[str, Any],
) -> None:
    if not output_dir.is_dir() or output_dir.is_symlink():
        raise FileNotFoundError(f"Missing regular curriculum directory: {output_dir}")
    actual_names = {path.name for path in output_dir.iterdir()}
    if actual_names != set(OUTPUT_FILES):
        missing = sorted(set(OUTPUT_FILES) - actual_names)
        extra = sorted(actual_names - set(OUTPUT_FILES))
        raise ValueError(
            f"{output_dir}: artifact set drift; missing={missing}, extra={extra}"
        )
    for filename, expected in expected_rendered.items():
        path = output_dir / filename
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"{path}: expected a regular file")
        actual = path.read_bytes()
        if actual != expected:
            raise ValueError(f"{path}: deterministic artifact drift")
    actual_manifest = json.loads(
        (output_dir / "CURRICULUM_MANIFEST.json").read_text(encoding="utf-8")
    )
    if actual_manifest != expected_manifest:
        raise ValueError(f"{output_dir}: curriculum manifest drift")


def build_curriculum(dataset_root: Path) -> dict[str, Any]:
    dataset_root = dataset_root.resolve()
    handoff, handoff_sha256, rows_by_split = load_source(dataset_root)
    _, rendered, manifest = expected_artifacts(
        handoff, handoff_sha256, rows_by_split
    )
    output_dir = dataset_root / OUTPUT_SUBDIR
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(
            f"Refusing existing immutable curriculum directory: {output_dir}; "
            "run --action verify"
        )
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{OUTPUT_SUBDIR}.tmp-", dir=dataset_root)
    )
    try:
        for filename in OUTPUT_FILES:
            write_durable(temporary / filename, rendered[filename])
        fsync_directory(temporary)
        verify_directory(temporary, rendered, manifest)
        os.replace(temporary, output_dir)
        fsync_directory(dataset_root)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return manifest


def verify_curriculum(dataset_root: Path) -> dict[str, Any]:
    dataset_root = dataset_root.resolve()
    handoff, handoff_sha256, rows_by_split = load_source(dataset_root)
    _, rendered, manifest = expected_artifacts(
        handoff, handoff_sha256, rows_by_split
    )
    verify_directory(dataset_root / OUTPUT_SUBDIR, rendered, manifest)
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--action",
        choices=("build", "verify"),
        default="verify",
        help="Atomically build the immutable view directory, or verify it.",
    )
    parser.add_argument(
        "--dataset-root",
        type=path_arg,
        required=True,
        help="Finalized FineBio Step-2 v5 dataset root.",
    )
    args = parser.parse_args(argv)
    manifest = (
        build_curriculum(args.dataset_root)
        if args.action == "build"
        else verify_curriculum(args.dataset_root)
    )
    stages = manifest["stages"]
    action_word = "Built" if args.action == "build" else "Verified"
    print(
        f"{action_word} {CURRICULUM_VERSION}: "
        + ", ".join(
            f"{name}={stages[name]['train']['rows']} train/"
            f"{stages[name]['test']['rows']} test/"
            f"{stages[name]['six_gpu_one_epoch']['optimizer_steps_per_epoch']} steps"
            for name in manifest["stage_order"]
        )
        + "; fixed validation=48; probes=12/12/12."
    )


if __name__ == "__main__":
    main()
