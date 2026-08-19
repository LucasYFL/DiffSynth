#!/usr/bin/env python3
"""Finalize and verify the materialized FineBio Step-2 v5 training handoff.

This script does not extract media.  It accepts only a completed, exhaustively
verified exact-PTS extraction, converts its rows to DiffSynth metadata, and
writes a final commit marker used by the dedicated training launcher.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
POLICY_VERSION = "finebio-atomic-phase-wan4n1-nopad-target10-min81-sourcepts-v5"
EXTRACTION_POLICY_VERSION = "finebio-wan22-step2-exact-pts-full-v1"
APPROVAL_SCOPE = "full_exact_pts_materialization_only_no_training"
SPLITS = ("train", "test")
PLAN_MANIFEST = "PLAN.json"
PLAN_ROWS = "plan.jsonl"
EXTRACTION_MANIFEST = "FULL_EXTRACTION.json"
EXTRACTION_PROFILE = "EXTRACTION_PROFILE.json"
EXTRACTION_RUN = "EXTRACTION_RUN.json"
EXTRACTED_ROWS = "extracted_rows.jsonl"
SOURCE_MEDIA_MANIFEST = "source_media_sha256.jsonl"
HANDOFF_MANIFEST = "TRAINING_HANDOFF.json"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
PINNED_COLOR_POLICY = {
    "name": "bt709-limited-yuv420p-v1",
    "pixel_format": "yuv420p",
    "color_range": "tv",
    "color_space": "bt709",
    "color_primaries": "bt709",
    "color_transfer": "bt709",
    "chroma_location": "left",
    "scale_flags": "lanczos+accurate_rnd+full_chroma_int",
    "pad_color": "black",
    "source_pixel_format": "yuvj420p",
    "source_color_range": "pc",
    "source_chroma_location": "left",
    "source_color_matrix_assumption": "bt709",
}
REQUIRED_PROFILE_CONTRACT = {
    "full_plan_required": True,
    "frame_ceiling_policy": "reject_if_any_planned_clip_exceeds_ceiling",
    "spatial_policy": "approved_profile_must_match_plan_frame_policy",
    "source_selection": "select_exact_planned_raw_pts",
    "temporal_padding": False,
    "video_encoder": "libx264",
    "video_encoder_preset": "medium",
    "video_qp": 0,
    "conditioning_image_format": "png",
    "training_authorized": False,
}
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


def path_arg(value: str) -> Path:
    return Path(value).expanduser().resolve()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_csv_atomic(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def require_sha256(value: Any, description: str) -> str:
    digest = str(value)
    if not SHA256_RE.fullmatch(digest):
        raise ValueError(f"{description} is not a lowercase SHA-256 digest")
    return digest


def require_true(payload: dict[str, Any], key: str, description: str) -> None:
    if payload.get(key) is not True:
        raise ValueError(f"{description}: {key} must be exactly true")


def require_false(payload: dict[str, Any], key: str, description: str) -> None:
    if payload.get(key) is not False:
        raise ValueError(f"{description}: {key} must be exactly false")


def require_zero(payload: dict[str, Any], key: str, description: str) -> None:
    if payload.get(key) != 0:
        raise ValueError(f"{description}: {key} must be exactly zero")


def file_within_dataset(dataset_root: Path, value: Any, expected: Path) -> Path:
    relative = Path(str(value))
    if relative.is_absolute():
        raise ValueError(f"Materialized path must be dataset-relative: {relative}")
    if relative.as_posix() != expected.as_posix():
        raise ValueError(f"Expected materialized path {expected}, got {relative}")
    resolved = (dataset_root / relative).resolve()
    try:
        resolved.relative_to(dataset_root)
    except ValueError as error:
        raise ValueError(f"Materialized path escapes dataset root: {relative}") from error
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def require_files(dataset_root: Path, names: tuple[str, ...]) -> None:
    missing = [dataset_root / name for name in names if not (dataset_root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required v5 handoff inputs: " + ", ".join(map(str, missing))
        )


def load_plan(dataset_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    require_files(dataset_root, (PLAN_MANIFEST, PLAN_ROWS))
    manifest_path = dataset_root / PLAN_MANIFEST
    rows_path = dataset_root / PLAN_ROWS
    manifest = read_json(manifest_path)
    rows = read_jsonl(rows_path)
    description = "Step-2 plan"

    if manifest.get("policy_version") != POLICY_VERSION:
        raise ValueError(f"{description}: unexpected policy_version")
    require_false(manifest, "media_extracted", description)
    require_false(manifest, "bulk_media_extraction_authorized", description)
    require_false(manifest, "generic_fps_filter_authorized", description)
    if manifest.get("source_extraction_contract") != "select_exact_planned_raw_pts":
        raise ValueError(f"{description}: exact raw-PTS extraction is not required")
    if manifest.get("source_sample_selection") != "first_source_pts_gte_nominal":
        raise ValueError(f"{description}: source sampling rule drift")
    frame_policy = manifest.get("frame_policy", {})
    if frame_policy.get("divisor") != 4 or frame_policy.get("remainder") != 1:
        raise ValueError(f"{description}: expected a 4n+1 frame policy")
    if manifest.get("plan_jsonl_sha256") != sha256_file(rows_path):
        raise ValueError(f"{description}: plan.jsonl hash mismatch")

    stats = manifest.get("stats", {})
    for key in (
        "temporal_clone_padding_frames",
        "physical_source_oob_samples",
        "physical_source_duplicate_samples",
        "physical_unlisted_action_hit_samples",
    ):
        require_zero(stats, key, f"{description} stats")
    if len(rows) != int(stats.get("clips", -1)):
        raise ValueError(f"{description}: planned clip count mismatch")

    seen: set[str] = set()
    errors: list[str] = []
    for row in rows:
        clip_id = str(row.get("clip_id", "unknown"))
        if clip_id in seen:
            errors.append(f"{clip_id}: duplicate plan clip ID")
        seen.add(clip_id)
        frames = int(row.get("num_frames", 0))
        prompt = str(row.get("caption", ""))
        if row.get("policy_version") != POLICY_VERSION:
            errors.append(f"{clip_id}: plan policy mismatch")
        if row.get("policy_fingerprint") != manifest.get("policy_fingerprint"):
            errors.append(f"{clip_id}: plan policy fingerprint mismatch")
        if row.get("split") not in SPLITS:
            errors.append(f"{clip_id}: invalid split")
        if int(row.get("processed_fps", 0)) != int(frame_policy.get("fps", 0)):
            errors.append(f"{clip_id}: planned FPS differs from frame policy")
        if int(row.get("output_width", 0)) != int(frame_policy.get("width", 0)):
            errors.append(f"{clip_id}: planned width differs from frame policy")
        if int(row.get("output_height", 0)) != int(frame_policy.get("height", 0)):
            errors.append(f"{clip_id}: planned height differs from frame policy")
        if frames < 1 or (frames - 1) % 4:
            errors.append(f"{clip_id}: planned frame count is not 4n+1")
        if frames > int(frame_policy.get("max_frames", 0)):
            errors.append(f"{clip_id}: planned frame count exceeds frame policy")
        if row.get("temporal_padding") is not False:
            errors.append(f"{clip_id}: temporal_padding is not false")
        if row.get("temporal_padding_frames") != 0:
            errors.append(f"{clip_id}: temporal padding frames are not zero")
        if not prompt or row.get("caption_sha256") != sha256_text(prompt):
            errors.append(f"{clip_id}: invalid caption hash")
    if errors:
        raise ValueError("; ".join(errors[:30]))
    return manifest, rows


def validate_source_media_manifest(
    dataset_root: Path,
    extraction_manifest: dict[str, Any],
    extracted_rows: list[dict[str, Any]],
) -> int:
    path = dataset_root / SOURCE_MEDIA_MANIFEST
    expected_hash = require_sha256(
        extraction_manifest.get("source_media_sha256_jsonl_sha256"),
        "FULL_EXTRACTION source media manifest hash",
    )
    if sha256_file(path) != expected_hash:
        raise ValueError("source_media_sha256.jsonl hash mismatch")
    if extraction_manifest.get("source_media_sha256_manifest") != SOURCE_MEDIA_MANIFEST:
        raise ValueError("FULL_EXTRACTION source-media manifest filename mismatch")
    if extraction_manifest.get("source_media_manifest_canonical_sha256") != expected_hash:
        raise ValueError("FULL_EXTRACTION canonical source-media hash mismatch")
    rows = read_jsonl(path)
    if not rows:
        raise ValueError("source_media_sha256.jsonl is empty")
    expected_sources: dict[str, tuple[str, str, str]] = {}
    for extracted in extracted_rows:
        source_id = str(extracted["source_video_id"])
        identity = (
            str(Path(str(extracted["source_video_path"])).expanduser().resolve()),
            str(extracted["source_full_pts_sha256"]),
            require_sha256(
                extracted.get("source_video_sha256"),
                f"{source_id} extracted source-video hash",
            ),
        )
        previous = expected_sources.get(source_id)
        if previous is not None and previous != identity:
            raise ValueError(f"{source_id}: inconsistent source identity in extracted rows")
        expected_sources[source_id] = identity
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        source_id = str(row.get("source_video_id", ""))
        if not source_id or source_id in by_id:
            raise ValueError("source_media_sha256.jsonl has missing or duplicate IDs")
        require_sha256(row.get("source_video_sha256"), f"{source_id} source media hash")
        source_probe = row.get("source_color_probe")
        expected_source_probe = {
            "pix_fmt": PINNED_COLOR_POLICY["source_pixel_format"],
            "color_range": PINNED_COLOR_POLICY["source_color_range"],
            "chroma_location": PINNED_COLOR_POLICY["source_chroma_location"],
            "input_color_matrix_used": PINNED_COLOR_POLICY[
                "source_color_matrix_assumption"
            ],
        }
        if not isinstance(source_probe, dict) or any(
            source_probe.get(key) != value
            for key, value in expected_source_probe.items()
        ):
            raise ValueError(f"{source_id}: source color probe mismatch")
        source_path = Path(str(row.get("source_video_path", ""))).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        if expected_sources.get(source_id) != (
            str(source_path),
            str(row.get("source_full_pts_sha256", "")),
            str(row.get("source_video_sha256", "")),
        ):
            raise ValueError(
                f"{source_id}: source path or full-PTS hash differs from extracted rows"
            )
        by_id[source_id] = row
    if set(by_id) != set(expected_sources):
        raise ValueError("source media manifest does not exactly cover extracted sources")
    return len(rows)


def validate_output_probe(
    row: dict[str, Any],
    *,
    clip_id: str,
    width: int,
    height: int,
    fps: int,
    frames: int,
) -> None:
    probe = row.get("output_probe")
    if not isinstance(probe, dict):
        raise ValueError(f"{clip_id}: missing output_probe")
    expected = {
        "codec_name": "h264",
        "pix_fmt": PINNED_COLOR_POLICY["pixel_format"],
        "width": width,
        "height": height,
        "nb_read_frames": str(frames),
        "color_range": PINNED_COLOR_POLICY["color_range"],
        "color_space": PINNED_COLOR_POLICY["color_space"],
        "color_transfer": PINNED_COLOR_POLICY["color_transfer"],
        "color_primaries": PINNED_COLOR_POLICY["color_primaries"],
        "chroma_location": PINNED_COLOR_POLICY["chroma_location"],
    }
    for key, value in expected.items():
        actual: Any = probe.get(key)
        if key in {"width", "height"} and actual is not None:
            actual = int(actual)
        elif key == "nb_read_frames" and actual is not None:
            actual = str(actual)
        if actual != value:
            raise ValueError(
                f"{clip_id}: output_probe {key}={actual!r}, expected {value!r}"
            )
    wanted_fps = Fraction(fps, 1)
    for key in ("r_frame_rate", "avg_frame_rate"):
        try:
            actual_fps = Fraction(str(probe[key]))
        except (KeyError, ValueError, ZeroDivisionError) as error:
            raise ValueError(f"{clip_id}: invalid output_probe {key}") from error
        if actual_fps != wanted_fps:
            raise ValueError(f"{clip_id}: output_probe {key} is not {wanted_fps}")


def compare_materialized_to_plan(
    dataset_root: Path,
    plan_manifest: dict[str, Any],
    plan_rows: list[dict[str, Any]],
    extraction_manifest: dict[str, Any],
    extracted_rows: list[dict[str, Any]],
    *,
    rehash_media: bool,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    plan_by_id = {str(row["clip_id"]): row for row in plan_rows}
    extracted_by_id: dict[str, dict[str, Any]] = {}
    for row in extracted_rows:
        clip_id = str(row.get("clip_id", ""))
        if not clip_id or clip_id in extracted_by_id:
            raise ValueError("extracted_rows.jsonl has missing or duplicate clip IDs")
        extracted_by_id[clip_id] = row
    if set(extracted_by_id) != set(plan_by_id):
        missing = sorted(set(plan_by_id) - set(extracted_by_id))
        extra = sorted(set(extracted_by_id) - set(plan_by_id))
        raise ValueError(
            "Extraction does not exactly cover plan rows; "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )

    ordered: list[dict[str, Any]] = []
    dimensions: set[tuple[int, int]] = set()
    errors: list[str] = []
    for planned in plan_rows:
        clip_id = str(planned["clip_id"])
        row = extracted_by_id[clip_id]
        for field, planned_value in planned.items():
            if field in {"video", "input_image"}:
                continue
            if row.get(field) != planned_value:
                errors.append(f"{clip_id}: materialized {field} differs from plan")
        if row.get("planned_video") != planned.get("video"):
            errors.append(f"{clip_id}: planned_video provenance mismatch")
        if row.get("planned_input_image") != planned.get("input_image"):
            errors.append(f"{clip_id}: planned_input_image provenance mismatch")
        if row.get("planned_output_width") != planned.get("output_width"):
            errors.append(f"{clip_id}: planned_output_width provenance mismatch")
        if row.get("planned_output_height") != planned.get("output_height"):
            errors.append(f"{clip_id}: planned_output_height provenance mismatch")
        if row.get("output_width") != planned.get("output_width"):
            errors.append(f"{clip_id}: materialized width differs from plan")
        if row.get("output_height") != planned.get("output_height"):
            errors.append(f"{clip_id}: materialized height differs from plan")
        if row.get("materialization_profile_sha256") != extraction_manifest.get(
            "profile_sha256"
        ):
            errors.append(f"{clip_id}: materialization profile hash mismatch")
        for flag in (
            "source_selection_exact_match",
            "source_selected_frames_strictly_increasing",
            "lossless_pixel_match",
            "exact_decoded_frame0_png_match",
        ):
            if row.get(flag) is not True:
                errors.append(f"{clip_id}: {flag} is not true")
        if row.get("temporal_padding") is not False:
            errors.append(f"{clip_id}: temporal_padding is not false")
        if row.get("temporal_padding_frames") != 0:
            errors.append(f"{clip_id}: temporal_padding_frames is not zero")

        frames = int(row.get("num_frames", 0))
        width = int(row.get("output_width", 0))
        height = int(row.get("output_height", 0))
        fps = int(row.get("processed_fps", 0))
        if frames < 1 or (frames - 1) % 4:
            errors.append(f"{clip_id}: materialized frame count is not 4n+1")
        if width < 1 or height < 1 or width % 16 or height % 16:
            errors.append(f"{clip_id}: materialized dimensions are not positive multiples of 16")
        if fps < 1:
            errors.append(f"{clip_id}: invalid processed_fps")
        dimensions.add((width, height))

        video_relative = Path("videos") / str(row.get("split")) / f"{clip_id}.mp4"
        image_relative = (
            Path("input_images") / str(row.get("split")) / f"{clip_id}.png"
        )
        try:
            video_path = file_within_dataset(
                dataset_root, row.get("video"), video_relative
            )
            image_path = file_within_dataset(
                dataset_root, row.get("input_image"), image_relative
            )
            video_hash = require_sha256(
                row.get("video_sha256"), f"{clip_id} video hash"
            )
            image_hash = require_sha256(
                row.get("input_image_sha256"), f"{clip_id} input-image hash"
            )
            if rehash_media:
                if sha256_file(video_path) != video_hash:
                    errors.append(f"{clip_id}: video content hash mismatch")
                if sha256_file(image_path) != image_hash:
                    errors.append(f"{clip_id}: input-image content hash mismatch")
            validate_output_probe(
                row,
                clip_id=clip_id,
                width=width,
                height=height,
                fps=fps,
                frames=frames,
            )
        except (FileNotFoundError, ValueError) as error:
            errors.append(str(error))
        ordered.append(row)

    if errors:
        raise ValueError("; ".join(errors[:30]))
    if len(dimensions) != 1:
        raise ValueError(f"Expected one materialized resolution, found {dimensions}")
    width, height = next(iter(dimensions))
    if [
        extraction_manifest.get("width"),
        extraction_manifest.get("height"),
    ] != [width, height]:
        raise ValueError(
            "FULL_EXTRACTION resolution does not match materialized rows: "
            f"{[extraction_manifest.get('width'), extraction_manifest.get('height')]!r} "
            f"vs {[width, height]!r}"
        )
    if extraction_manifest.get("fps") != int(ordered[0]["processed_fps"]):
        raise ValueError("FULL_EXTRACTION fps does not match materialized rows")
    if extraction_manifest.get("step2_policy_version") != POLICY_VERSION:
        raise ValueError("FULL_EXTRACTION step2_policy_version mismatch")
    if extraction_manifest.get("step2_policy_fingerprint") != plan_manifest.get(
        "policy_fingerprint"
    ):
        raise ValueError("FULL_EXTRACTION step2_policy_fingerprint mismatch")
    return ordered, {"width": width, "height": height}


def load_and_validate(
    dataset_root: Path,
    *,
    rehash_media: bool,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, int],
    dict[str, str],
]:
    require_files(
        dataset_root,
        (
            EXTRACTION_MANIFEST,
            EXTRACTION_PROFILE,
            EXTRACTION_RUN,
            EXTRACTED_ROWS,
            SOURCE_MEDIA_MANIFEST,
        ),
    )
    extraction_path = dataset_root / EXTRACTION_MANIFEST
    extraction_manifest = read_json(extraction_path)
    plan_root = Path(str(extraction_manifest.get("plan_root", ""))).expanduser().resolve()
    if not plan_root.is_dir() or plan_root == dataset_root:
        raise ValueError("FULL_EXTRACTION must bind a separate existing plan_root")
    plan_manifest, plan_rows = load_plan(plan_root)
    description = "FULL_EXTRACTION"
    if extraction_manifest.get("schema_version") != 1:
        raise ValueError(f"{description}: unsupported schema_version")
    if extraction_manifest.get("extraction_policy_version") != EXTRACTION_POLICY_VERSION:
        raise ValueError(f"{description}: extraction_policy_version mismatch")
    require_true(extraction_manifest, "complete", description)
    require_true(extraction_manifest, "all_plan_rows_materialized", description)
    require_true(extraction_manifest, "all_frame_counts_4n1", description)
    require_true(
        extraction_manifest, "all_frames_within_approved_ceiling", description
    )
    require_true(extraction_manifest, "all_exact_source_pts_match", description)
    require_true(
        extraction_manifest, "all_source_frames_strictly_increasing", description
    )
    require_true(extraction_manifest, "all_lossless_pixel_match", description)
    require_true(
        extraction_manifest, "all_exact_decoded_frame0_png_match", description
    )
    require_false(extraction_manifest, "temporal_padding", description)
    require_zero(extraction_manifest, "temporal_padding_frames", description)
    require_false(extraction_manifest, "training_authorized", description)
    if extraction_manifest.get("color_policy") != PINNED_COLOR_POLICY:
        raise ValueError(f"{description}: pinned color policy mismatch")

    plan_path = plan_root / PLAN_ROWS
    plan_manifest_path = plan_root / PLAN_MANIFEST
    extracted_path = dataset_root / EXTRACTED_ROWS
    profile_path = dataset_root / EXTRACTION_PROFILE
    run_path = dataset_root / EXTRACTION_RUN
    hashes = {
        "plan_manifest_sha256": sha256_file(plan_manifest_path),
        "plan_jsonl_sha256": sha256_file(plan_path),
        "extraction_profile_sha256": sha256_file(profile_path),
        "extraction_run_sha256": sha256_file(run_path),
        "full_extraction_sha256": sha256_file(extraction_path),
        "extracted_rows_jsonl_sha256": sha256_file(extracted_path),
        "source_media_sha256_jsonl_sha256": sha256_file(
            dataset_root / SOURCE_MEDIA_MANIFEST
        ),
    }
    for key in ("plan_manifest_sha256", "plan_jsonl_sha256"):
        if extraction_manifest.get(key) != hashes[key]:
            raise ValueError(f"{description}: {key} mismatch")
    if extraction_manifest.get("profile_sha256") != hashes[
        "extraction_profile_sha256"
    ]:
        raise ValueError(f"{description}: profile_sha256 mismatch")
    expected_materialization_fingerprint = sha256_text(
        canonical_json(
            {
                "profile_sha256": hashes["extraction_profile_sha256"],
                "plan_manifest_sha256": hashes["plan_manifest_sha256"],
                "plan_jsonl_sha256": hashes["plan_jsonl_sha256"],
            }
        )
    )
    if extraction_manifest.get("materialization_fingerprint") != (
        expected_materialization_fingerprint
    ):
        raise ValueError(f"{description}: materialization_fingerprint mismatch")
    if extraction_manifest.get("extracted_rows_jsonl_sha256") != hashes[
        "extracted_rows_jsonl_sha256"
    ]:
        raise ValueError(f"{description}: extracted_rows.jsonl hash mismatch")

    extracted_rows = read_jsonl(extracted_path)
    expected_clips = int(plan_manifest["stats"]["clips"])
    if extraction_manifest.get("clips") != expected_clips:
        raise ValueError(f"{description}: clip count does not match plan")
    if len(extracted_rows) != expected_clips:
        raise ValueError("extracted_rows.jsonl clip count does not match plan")
    if extraction_manifest.get("total_frames") != sum(
        int(row["num_frames"]) for row in extracted_rows
    ):
        raise ValueError(f"{description}: total_frames mismatch")
    ordered, resolution = compare_materialized_to_plan(
        dataset_root,
        plan_manifest,
        plan_rows,
        extraction_manifest,
        extracted_rows,
        rehash_media=rehash_media,
    )
    source_videos = validate_source_media_manifest(
        dataset_root, extraction_manifest, ordered
    )
    if extraction_manifest.get("source_videos") != source_videos:
        raise ValueError(f"{description}: source video count mismatch")
    profile = read_json(profile_path)
    run_manifest = read_json(run_path)
    if profile.get("schema_version") != 1:
        raise ValueError("EXTRACTION_PROFILE schema_version mismatch")
    if profile.get("extraction_policy_version") != EXTRACTION_POLICY_VERSION:
        raise ValueError("EXTRACTION_PROFILE extraction_policy_version mismatch")
    if profile.get("color_policy") != PINNED_COLOR_POLICY:
        raise ValueError("EXTRACTION_PROFILE pinned color policy mismatch")
    if profile.get("contract") != REQUIRED_PROFILE_CONTRACT:
        raise ValueError("EXTRACTION_PROFILE contract mismatch")
    profile_id = str(profile.get("profile_id", ""))
    if profile_id != dataset_root.name or extraction_manifest.get("profile_id") != profile_id:
        raise ValueError("Profile ID must match both dataset-root basename and FULL_EXTRACTION")
    expected_run = {
        "schema_version": 1,
        "extraction_policy_version": EXTRACTION_POLICY_VERSION,
        "profile_id": profile_id,
        "profile_sha256": hashes["extraction_profile_sha256"],
        "plan_root": str(plan_root),
        "plan_manifest_sha256": hashes["plan_manifest_sha256"],
        "plan_jsonl_sha256": hashes["plan_jsonl_sha256"],
        "training_authorized": False,
    }
    for key, value in expected_run.items():
        if run_manifest.get(key) != value:
            raise ValueError(f"EXTRACTION_RUN {key} mismatch")
    profile_toolchain = profile.get("toolchain", {})
    for key in ("ffmpeg_sha256", "ffprobe_sha256"):
        require_sha256(profile_toolchain.get(key), f"EXTRACTION_PROFILE {key}")
        if profile_toolchain.get(key) != run_manifest.get(key):
            raise ValueError(f"EXTRACTION_PROFILE toolchain {key} differs from run")
    for key in ("extractor_script", "extractor_script_sha256"):
        if extraction_manifest.get(key) != run_manifest.get(key):
            raise ValueError(f"FULL_EXTRACTION {key} differs from EXTRACTION_RUN")
    require_sha256(run_manifest.get("extractor_script_sha256"), "extractor script hash")
    profile_output = profile.get("output", {})
    expected_profile_output = {
        "root": str(dataset_root),
        "width": int(extraction_manifest["width"]),
        "height": int(extraction_manifest["height"]),
        "fps": int(extraction_manifest["fps"]),
        "frame_ceiling": int(extraction_manifest["frame_ceiling"]),
    }
    for key, value in expected_profile_output.items():
        actual = profile_output.get(key)
        if key == "root":
            actual = str(Path(str(actual)).expanduser().resolve())
        elif actual is not None:
            actual = int(actual)
        if actual != value:
            raise ValueError(f"EXTRACTION_PROFILE output.{key} mismatch")
    approval = profile.get("approval", {})
    if (
        approval.get("approved_for_full_extraction") is not True
        or approval.get("resolution_and_frame_ceiling_confirmed") is not True
        or approval.get("scope") != APPROVAL_SCOPE
    ):
        raise ValueError("EXTRACTION_PROFILE lacks explicit extraction approval")
    for field in ("approved_by", "approved_at_utc"):
        if not isinstance(approval.get(field), str) or not approval[field].strip():
            raise ValueError(f"EXTRACTION_PROFILE approval.{field} must be nonempty")
    plan_binding = profile.get("plan", {})
    expected_plan_binding = {
        "root": str(plan_root),
        "manifest_sha256": hashes["plan_manifest_sha256"],
        "plan_jsonl_sha256": hashes["plan_jsonl_sha256"],
        "policy_version": plan_manifest["policy_version"],
        "policy_fingerprint": plan_manifest["policy_fingerprint"],
    }
    for key, value in expected_plan_binding.items():
        actual = plan_binding.get(key)
        if key == "root":
            actual = str(Path(str(actual)).expanduser().resolve())
        if actual != value:
            raise ValueError(f"EXTRACTION_PROFILE plan.{key} mismatch")
    frame_policy = plan_manifest["frame_policy"]
    expected_frozen_profile = {
        "width": int(frame_policy["width"]),
        "height": int(frame_policy["height"]),
        "fps": int(frame_policy["fps"]),
        "frame_ceiling": int(frame_policy["max_frames"]),
    }
    actual_frozen_profile = {
        key: int(extraction_manifest[key]) for key in expected_frozen_profile
    }
    if actual_frozen_profile != expected_frozen_profile:
        raise ValueError(
            "FULL_EXTRACTION profile does not equal the frozen plan frame policy"
        )
    observed_max = max(int(row["num_frames"]) for row in ordered)
    if extraction_manifest.get("observed_max_frames") != observed_max:
        raise ValueError(f"{description}: observed_max_frames mismatch")
    if observed_max > int(extraction_manifest["frame_ceiling"]):
        raise ValueError(f"{description}: approved frame ceiling truncates a clip")
    return plan_manifest, extraction_manifest, ordered, resolution, hashes


def adapted_row(row: dict[str, Any]) -> dict[str, str]:
    prompt = str(row["caption"])
    actions = row.get("atomic_actions")
    if not isinstance(actions, list) or not actions:
        raise ValueError(f"{row['clip_id']}: atomic_actions must be a non-empty list")
    labels = [str(action["atomic_label"]) for action in actions]
    return {
        "video": Path(str(row["video"])).as_posix(),
        "prompt": prompt,
        "input_image": Path(str(row["input_image"])).as_posix(),
        "clip_id": str(row["clip_id"]),
        "split": str(row["split"]),
        "source_video_id": str(row["source_video_id"]),
        "source_protocol_id": str(row["source_protocol_id"]),
        "step_id": str(row["step_id"]),
        "step_order": str(int(row["step_order"])),
        "phase_index": str(int(row["phase_index"])),
        "phase_count": str(int(row["phase_count"])),
        "num_frames": str(int(row["num_frames"])),
        "processed_fps": str(int(row["processed_fps"])),
        "output_width": str(int(row["output_width"])),
        "output_height": str(int(row["output_height"])),
        "temporal_support_s": str(row["temporal_support_s"]),
        "num_atomic_actions": str(len(actions)),
        "atomic_labels_json": canonical_json(labels),
        "atomic_actions_json": canonical_json(actions),
        "prompt_sha256": sha256_text(prompt),
        "video_sha256": str(row["video_sha256"]),
        "input_image_sha256": str(row["input_image_sha256"]),
        "policy_version": str(row["policy_version"]),
        "policy_fingerprint": str(row["policy_fingerprint"]),
    }


def expected_metadata(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [adapted_row(row) for row in rows]


def metadata_paths(dataset_root: Path) -> dict[str, Path]:
    return {
        "all": dataset_root / "metadata.csv",
        "train": dataset_root / "metadata_train.csv",
        "test": dataset_root / "metadata_test.csv",
    }


def write_metadata(dataset_root: Path, rows: list[dict[str, str]]) -> None:
    paths = metadata_paths(dataset_root)
    write_csv_atomic(paths["all"], rows)
    for split in SPLITS:
        write_csv_atomic(
            paths[split],
            [row for row in rows if row["split"] == split],
        )


def verify_metadata(dataset_root: Path, rows: list[dict[str, str]]) -> None:
    paths = metadata_paths(dataset_root)
    for split, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8", newline="") as handle:
            actual = list(csv.DictReader(handle))
        wanted = rows if split == "all" else [
            row for row in rows if row["split"] == split
        ]
        if actual != wanted:
            raise ValueError(f"{path}: finalized metadata drift")


def build_handoff(
    dataset_root: Path,
    plan_manifest: dict[str, Any],
    extraction_manifest: dict[str, Any],
    source_rows: list[dict[str, Any]],
    metadata: list[dict[str, str]],
    resolution: dict[str, int],
    hashes: dict[str, str],
) -> dict[str, Any]:
    paths = metadata_paths(dataset_root)
    frame_counts = Counter(int(row["num_frames"]) for row in source_rows)
    split_counts = Counter(str(row["split"]) for row in source_rows)
    train_sources = {
        str(row["source_video_id"]) for row in source_rows if row["split"] == "train"
    }
    test_sources = {
        str(row["source_video_id"]) for row in source_rows if row["split"] == "test"
    }
    if train_sources & test_sources:
        raise ValueError("Source-video leakage between train and test metadata")
    prompt_digest = hashlib.sha256()
    for row in metadata:
        prompt_digest.update(row["clip_id"].encode("utf-8"))
        prompt_digest.update(b"\0")
        prompt_digest.update(row["prompt_sha256"].encode("ascii"))
        prompt_digest.update(b"\n")
    return {
        "schema_version": 1,
        "handoff": "FineBio Step-2 v5 exact-PTS extraction -> DiffSynth Wan2.2 I2V",
        "policy_version": POLICY_VERSION,
        "policy_fingerprint": plan_manifest["policy_fingerprint"],
        "training_handoff_ready": True,
        "training_authorized": False,
        "training_authorization_note": (
            "This is a technical integrity gate, not authorization to launch training."
        ),
        "source_extraction_complete": extraction_manifest["complete"],
        "all_exact_decoded_frame0_png_match": extraction_manifest[
            "all_exact_decoded_frame0_png_match"
        ],
        "temporal_padding_frames": 0,
        "clips": len(source_rows),
        "clips_by_split": dict(sorted(split_counts.items())),
        "source_videos_by_split": {
            "train": len(train_sources),
            "test": len(test_sources),
        },
        "fps": int(source_rows[0]["processed_fps"]),
        "resolution": [resolution["width"], resolution["height"]],
        "frame_buckets": {
            str(frames): count for frames, count in sorted(frame_counts.items())
        },
        "min_num_frames": min(frame_counts),
        "max_num_frames": max(frame_counts),
        "frame_ceiling": int(extraction_manifest["frame_ceiling"]),
        "prompt_set_sha256": prompt_digest.hexdigest(),
        "metadata_sha256": {
            key: sha256_file(path) for key, path in paths.items()
        },
        "finalizer_sha256": sha256_file(Path(__file__).resolve()),
        **hashes,
        "required_training_contract": {
            "batch_size": 1,
            "height_and_width_must_be_explicit": True,
            "resolution_must_equal_materialized_media": True,
            "num_frames_must_be_explicit": True,
            "num_frames_rule": "exact_approved_frame_ceiling_and_4n+1",
            "temporal_truncation_authorized": False,
            "legacy_16n1_adapter_authorized": False,
        },
    }


def verify_training_choice(
    handoff: dict[str, Any],
    *,
    width: int | None,
    height: int | None,
    num_frames: int | None,
    batch_size: int | None,
) -> None:
    values = (width, height, num_frames, batch_size)
    if all(value is None for value in values):
        return
    if any(value is None for value in values):
        raise ValueError(
            "Training choice validation requires width, height, num_frames, "
            "and batch_size together"
        )
    assert width is not None
    assert height is not None
    assert num_frames is not None
    assert batch_size is not None
    if [width, height] != handoff["resolution"]:
        raise ValueError(
            f"Training resolution {[width, height]} does not equal finalized "
            f"media resolution {handoff['resolution']}"
        )
    if width % 16 or height % 16:
        raise ValueError("Training width and height must be multiples of 16")
    if num_frames < 1 or (num_frames - 1) % 4:
        raise ValueError("Training NUM_FRAMES must satisfy 4n+1")
    if num_frames != int(handoff["frame_ceiling"]):
        raise ValueError(
            f"Training NUM_FRAMES={num_frames} does not equal the finalized "
            f"frame ceiling {handoff['frame_ceiling']}"
        )
    if batch_size != 1:
        raise ValueError(
            "Variable-length v5 media currently requires per-process BATCH_SIZE=1"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--action",
        choices=("finalize", "verify"),
        default="verify",
        help="Finalize metadata once, or verify the existing committed handoff.",
    )
    parser.add_argument(
        "--dataset-root",
        type=path_arg,
        required=True,
        help="Explicit root of a completed, versioned full extraction.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow finalize to replace an existing handoff after full revalidation.",
    )
    parser.add_argument(
        "--rehash-media",
        action="store_true",
        help=(
            "Recompute every materialized video and PNG hash. Finalize always "
            "does this; verify does it when requested."
        ),
    )
    parser.add_argument("--training-width", type=int)
    parser.add_argument("--training-height", type=int)
    parser.add_argument("--training-num-frames", type=int)
    parser.add_argument("--training-batch-size", type=int)
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    (
        plan_manifest,
        extraction_manifest,
        source_rows,
        resolution,
        hashes,
    ) = load_and_validate(
        dataset_root,
        rehash_media=(args.rehash_media or args.action == "finalize"),
    )
    metadata = expected_metadata(source_rows)
    handoff_path = dataset_root / HANDOFF_MANIFEST

    if args.action == "finalize":
        if handoff_path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Refusing existing {handoff_path}; use --action verify, or "
                "--overwrite after an intentional extraction change."
            )
        write_metadata(dataset_root, metadata)
        handoff = build_handoff(
            dataset_root,
            plan_manifest,
            extraction_manifest,
            source_rows,
            metadata,
            resolution,
            hashes,
        )
        write_json_atomic(handoff_path, handoff)

    verify_metadata(dataset_root, metadata)
    if not handoff_path.is_file():
        raise FileNotFoundError(
            f"Missing {handoff_path}; run --action finalize after full extraction."
        )
    actual_handoff = read_json(handoff_path)
    expected_handoff = build_handoff(
        dataset_root,
        plan_manifest,
        extraction_manifest,
        source_rows,
        metadata,
        resolution,
        hashes,
    )
    if actual_handoff != expected_handoff:
        raise ValueError(f"{handoff_path}: finalized handoff drift")
    require_true(actual_handoff, "training_handoff_ready", "TRAINING_HANDOFF")
    require_false(actual_handoff, "training_authorized", "TRAINING_HANDOFF")
    verify_training_choice(
        actual_handoff,
        width=args.training_width,
        height=args.training_height,
        num_frames=args.training_num_frames,
        batch_size=args.training_batch_size,
    )
    print(
        f"Verified v5 handoff: {actual_handoff['clips']} clips "
        f"({actual_handoff['clips_by_split']}), "
        f"{actual_handoff['resolution'][0]}x{actual_handoff['resolution'][1]} at "
        f"{actual_handoff['fps']} FPS, "
        f"{actual_handoff['min_num_frames']}..{actual_handoff['max_num_frames']} "
        "frames; temporal padding=0."
    )


if __name__ == "__main__":
    main()
