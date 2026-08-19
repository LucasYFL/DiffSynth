#!/usr/bin/env python3
"""Materialize a frozen FineBio Wan2.2 Step-2 plan with exact source PTS.

This is a dataset extractor and verifier only.  It never launches training and
never authorizes training.  Bulk work requires both ``--run`` and a separately
frozen extraction profile whose approval confirms the resolution and frame
ceiling already frozen in the selected plan.

The extractor is resumable through immutable per-clip receipts.  A final
``FULL_EXTRACTION.json`` is written only after every row in the frozen plan has
passed exact-PTS, no-padding, decoded-pixel, frame-zero PNG, media-hash, and
output-metadata verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable


MICROSECONDS = 1_000_000
PROFILE_SCHEMA_VERSION = 1
EXTRACTION_SCHEMA_VERSION = 1
EXTRACTION_POLICY_VERSION = "finebio-wan22-step2-exact-pts-full-v1"
STEP2_POLICY_VERSION = (
    "finebio-atomic-phase-wan4n1-nopad-target10-min81-sourcepts-v5"
)
APPROVAL_SCOPE = "full_exact_pts_materialization_only_no_training"
PROFILE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,127}$")
SAFE_DATA_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,191}$")
SHOWINFO_PTS = re.compile(r"\bn:\s*\d+\s+pts:\s*(-?\d+)\b")
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PLAN_ROOT = (
    REPO_ROOT / "data" / "finebio_atomic_phase_wan22_step2_nopad_16fps_512x384_v5"
)

# The color path is pinned here.  The required external profile records explicit
# approval of the resolution and frame ceiling already frozen in the plan.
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

REQUIRED_PLAN_CONTRACT = {
    "media_extracted": False,
    "training_run": False,
    "temporal_padding": False,
    "source_extraction_contract": "select_exact_planned_raw_pts",
    "generic_fps_filter_authorized": False,
    "physical_source_bounds_enforced": True,
    "physical_source_label_purity_enforced": True,
    "source_sample_selection": "first_source_pts_gte_nominal",
    "source_pts_model": "P_i=first_pts+i*frame_pts_step",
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


def path_arg(value: str) -> Path:
    return Path(value).expanduser().resolve()


def canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def pretty_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_executable(value: str) -> Path:
    resolved = shutil.which(value)
    if resolved is None:
        candidate = Path(value).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            resolved = str(candidate.resolve())
    if resolved is None:
        raise FileNotFoundError(f"Executable not found: {value}")
    return Path(resolved).resolve()


def command_stdout(command: list[str]) -> str:
    result = subprocess.run(
        command,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result.stdout


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(payload)
    return rows


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Refusing drift in immutable artifact: {path}")
        return
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def require_fields(payload: dict[str, Any], fields: Iterable[str], label: str) -> None:
    missing = sorted(field for field in fields if field not in payload)
    if missing:
        raise ValueError(f"{label} is missing required fields: {missing}")


def require_exact_contract(
    payload: dict[str, Any],
    expected: dict[str, Any],
    label: str,
) -> None:
    require_fields(payload, expected, label)
    for field, value in expected.items():
        if payload[field] != value:
            raise ValueError(
                f"{label}.{field}={payload[field]!r}; expected {value!r}"
            )


def ceil_div(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ValueError("ceil_div denominator must be positive")
    return -(-numerator // denominator)


def exact_microseconds(value: Any, field: str) -> int:
    scaled = Decimal(str(value)) * MICROSECONDS
    integral = scaled.to_integral_value()
    if scaled != integral:
        raise ValueError(f"{field} is not integral in microseconds: {value}")
    return int(integral)


def reconstruct_source_selection(
    row: dict[str, Any],
) -> tuple[list[int], list[int]]:
    """Rebuild and validate the planner's ceiling selection on raw source PTS."""

    clip_id = str(row["clip_id"])
    fps = int(row["processed_fps"])
    if fps <= 0 or MICROSECONDS % fps:
        raise ValueError(f"{clip_id}: FPS must divide one second exactly")
    sample_step_us = MICROSECONDS // fps
    clip_start_us = exact_microseconds(row["clip_start_s"], "clip_start_s")
    first_pts = int(row["source_first_frame_pts"])
    frame_pts_step = int(row["source_frame_pts_step"])
    time_base = Fraction(str(row["source_time_base"]))
    denominator = frame_pts_step * time_base.numerator * MICROSECONDS
    indices: list[int] = []
    for output_index in range(int(row["num_frames"])):
        nominal_us = clip_start_us + output_index * sample_step_us
        numerator = (
            nominal_us * time_base.denominator
            - first_pts * time_base.numerator * MICROSECONDS
        )
        indices.append(ceil_div(numerator, denominator))
    selected_pts = [first_pts + index * frame_pts_step for index in indices]
    last_frame_pts = int(row["source_last_frame_pts"])
    source_frame_count = (last_frame_pts - first_pts) // frame_pts_step + 1
    if not indices or indices[0] < 0 or indices[-1] >= source_frame_count:
        raise ValueError(f"{clip_id}: reconstructed source selection is out of bounds")
    if any(right <= left for left, right in zip(indices, indices[1:])):
        raise ValueError(f"{clip_id}: selected source frames are not increasing")
    index_hash = sha256_text(",".join(str(index) for index in indices))
    if index_hash != row["source_selected_frame_indices_sha256"]:
        raise ValueError(f"{clip_id}: selected-index hash mismatch")
    expected = {
        "source_first_selected_frame_index": indices[0],
        "source_last_selected_frame_index": indices[-1],
        "source_first_selected_pts": selected_pts[0],
        "source_last_selected_pts": selected_pts[-1],
    }
    for field, value in expected.items():
        if int(row[field]) != value:
            raise ValueError(f"{clip_id}: {field} mismatch")
    return indices, selected_pts


def select_filter(pts: Iterable[int]) -> str:
    expression = "+".join(f"eq(pts\\,{value})" for value in pts)
    if not expression:
        raise ValueError("Cannot construct an empty select expression")
    return f"select={expression}"


def spatial_filter(*, fps: int, width: int, height: int) -> str:
    policy = PINNED_COLOR_POLICY
    return ",".join(
        (
            f"setpts=N/({fps}*TB)",
            (
                f"scale={width}:{height}:force_original_aspect_ratio=decrease:"
                f"flags={policy['scale_flags']}:in_color_matrix=bt709:in_range=pc:"
                "out_color_matrix=bt709:out_range=tv"
            ),
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black",
            "setsar=1",
            "format=yuv420p",
            (
                "setparams=range=limited:color_primaries=bt709:"
                "color_trc=bt709:colorspace=bt709"
            ),
        )
    )


def seek_seconds(row: dict[str, Any]) -> str:
    first_time = Fraction(int(row["source_first_selected_pts"])) * Fraction(
        str(row["source_time_base"])
    )
    return f"{float(max(Fraction(0), first_time - 2)):.6f}"


def parse_framemd5(text: str) -> list[str]:
    hashes: list[str] = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 6:
            raise ValueError(f"Malformed framemd5 row: {line}")
        hashes.append(fields[-1])
    return hashes


def probe_video(ffprobe: Path, path: Path) -> dict[str, Any]:
    payload = json.loads(
        command_stdout(
            [
                str(ffprobe),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                (
                    "stream=codec_name,pix_fmt,width,height,r_frame_rate,"
                    "avg_frame_rate,nb_read_frames,color_range,color_space,"
                    "color_transfer,color_primaries,chroma_location"
                ),
                "-of",
                "json",
                str(path),
            ]
        )
    )
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected exactly one video stream: {path}")
    return streams[0]


def probe_source_color(ffprobe: Path, path: Path) -> dict[str, Any]:
    payload = json.loads(
        command_stdout(
            [
                str(ffprobe),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=pix_fmt,color_range,color_space,chroma_location",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected exactly one source video stream: {path}")
    probe = streams[0]
    expected = {
        "pix_fmt": PINNED_COLOR_POLICY["source_pixel_format"],
        "color_range": PINNED_COLOR_POLICY["source_color_range"],
        "chroma_location": PINNED_COLOR_POLICY["source_chroma_location"],
    }
    for field, value in expected.items():
        if probe.get(field) != value:
            raise ValueError(
                f"Source {path} {field}={probe.get(field)!r}; expected {value!r}"
            )
    declared_matrix = probe.get("color_space")
    if declared_matrix not in (None, "unknown", "unspecified", "bt709"):
        raise ValueError(
            f"Source {path} declares unsupported color_space={declared_matrix!r}"
        )
    return {
        **probe,
        "input_color_matrix_used": PINNED_COLOR_POLICY[
            "source_color_matrix_assumption"
        ],
    }


def validate_output_probe(
    *,
    row: dict[str, Any],
    probe: dict[str, Any],
    width: int,
    height: int,
    fps: int,
) -> None:
    clip_id = str(row["clip_id"])
    expected = {
        "codec_name": "h264",
        "pix_fmt": PINNED_COLOR_POLICY["pixel_format"],
        "width": width,
        "height": height,
        "nb_read_frames": str(row["num_frames"]),
        "color_range": PINNED_COLOR_POLICY["color_range"],
        "color_space": PINNED_COLOR_POLICY["color_space"],
        "color_transfer": PINNED_COLOR_POLICY["color_transfer"],
        "color_primaries": PINNED_COLOR_POLICY["color_primaries"],
        "chroma_location": PINNED_COLOR_POLICY["chroma_location"],
    }
    for field, value in expected.items():
        if probe.get(field) != value:
            raise ValueError(
                f"{clip_id}: output {field}={probe.get(field)!r}; expected {value!r}"
            )
    expected_fps = Fraction(fps, 1)
    for field in ("r_frame_rate", "avg_frame_rate"):
        if Fraction(str(probe[field])) != expected_fps:
            raise ValueError(f"{clip_id}: output {field} is not {expected_fps}")
    if (int(row["num_frames"]) - 1) % 4:
        raise ValueError(f"{clip_id}: output frame count is not 4n+1")


def validate_plan(
    plan_root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], Path, Path]:
    plan_path = plan_root / "PLAN.json"
    rows_path = plan_root / "plan.jsonl"
    timing_path = plan_root / "source_timing.jsonl"
    for path in (plan_path, rows_path, timing_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = load_json(plan_path)
    if manifest.get("schema_version") != 1:
        raise ValueError("Only Step-2 plan schema version 1 is supported")
    if manifest.get("policy_version") != STEP2_POLICY_VERSION:
        raise ValueError(
            f"Expected Step-2 v5 policy {STEP2_POLICY_VERSION!r}, "
            f"got {manifest.get('policy_version')!r}"
        )
    require_exact_contract(manifest, REQUIRED_PLAN_CONTRACT, "PLAN")
    if sha256_file(rows_path) != manifest["plan_jsonl_sha256"]:
        raise ValueError("Frozen plan.jsonl hash mismatch")
    if sha256_file(timing_path) != manifest["source_timing_jsonl_sha256"]:
        raise ValueError("Frozen source_timing.jsonl hash mismatch")
    rows = load_jsonl(rows_path)
    if not rows:
        raise ValueError("Frozen plan has no rows")
    if int(manifest["stats"]["clips"]) != len(rows):
        raise ValueError("PLAN clip count does not match plan.jsonl")
    seen: set[str] = set()
    for row in rows:
        clip_id = str(row["clip_id"])
        source_id = str(row["source_video_id"])
        if not SAFE_DATA_ID.fullmatch(clip_id):
            raise ValueError(f"Unsafe clip_id in plan: {clip_id!r}")
        if not SAFE_DATA_ID.fullmatch(source_id):
            raise ValueError(f"Unsafe source_video_id in plan: {source_id!r}")
        if clip_id in seen:
            raise ValueError(f"Duplicate clip_id in plan: {clip_id}")
        seen.add(clip_id)
        required_row = {
            "schema_version": 1,
            "policy_version": manifest["policy_version"],
            "policy_fingerprint": manifest["policy_fingerprint"],
            "temporal_padding": False,
            "temporal_padding_frames": 0,
            "source_sample_selection": "first_source_pts_gte_nominal",
            "source_extraction_requirement": (
                "select_exact_planned_raw_pts_not_fps_filter"
            ),
        }
        require_exact_contract(row, required_row, f"plan row {clip_id}")
        reconstruct_source_selection(row)
    return manifest, rows, plan_path, timing_path


def validate_profile(
    *,
    profile: dict[str, Any],
    profile_path: Path,
    plan_root: Path,
    plan_manifest: dict[str, Any],
    plan_path: Path,
    rows_path: Path,
    rows: list[dict[str, Any]],
    ffmpeg: Path,
    ffprobe: Path,
) -> dict[str, Any]:
    require_fields(
        profile,
        (
            "schema_version",
            "extraction_policy_version",
            "profile_id",
            "approval",
            "plan",
            "output",
            "color_policy",
            "toolchain",
            "contract",
        ),
        "profile",
    )
    if profile["schema_version"] != PROFILE_SCHEMA_VERSION:
        raise ValueError("Unsupported extraction profile schema")
    if profile["extraction_policy_version"] != EXTRACTION_POLICY_VERSION:
        raise ValueError("Unsupported extraction policy version")
    profile_id = str(profile["profile_id"])
    if not PROFILE_ID.fullmatch(profile_id):
        raise ValueError("profile_id must be a safe, explicit version identifier")

    approval = profile["approval"]
    require_exact_contract(
        approval,
        {
            "approved_for_full_extraction": True,
            "scope": APPROVAL_SCOPE,
            "resolution_and_frame_ceiling_confirmed": True,
        },
        "profile.approval",
    )
    for field in ("approved_by", "approved_at_utc"):
        if not isinstance(approval.get(field), str) or not approval[field].strip():
            raise ValueError(f"profile.approval.{field} must be nonempty")

    plan_binding = profile["plan"]
    expected_plan = {
        "root": str(plan_root),
        "manifest_sha256": sha256_file(plan_path),
        "plan_jsonl_sha256": sha256_file(rows_path),
        "policy_version": plan_manifest["policy_version"],
        "policy_fingerprint": plan_manifest["policy_fingerprint"],
    }
    require_exact_contract(plan_binding, expected_plan, "profile.plan")

    output = profile["output"]
    require_fields(
        output,
        ("root", "width", "height", "fps", "frame_ceiling"),
        "profile.output",
    )
    output_root = path_arg(str(output["root"]))
    if output_root.name != profile_id:
        raise ValueError(
            "Versioned output is required: output root basename must equal profile_id"
        )
    width = int(output["width"])
    height = int(output["height"])
    fps = int(output["fps"])
    frame_ceiling = int(output["frame_ceiling"])
    if width <= 0 or height <= 0 or width % 16 or height % 16:
        raise ValueError("Approved width and height must be positive multiples of 16")
    if frame_ceiling < 1 or (frame_ceiling - 1) % 4:
        raise ValueError("Approved frame_ceiling must be 4n+1")
    plan_frame_policy = plan_manifest["frame_policy"]
    expected_profile_values = {
        "width": int(plan_frame_policy["width"]),
        "height": int(plan_frame_policy["height"]),
        "fps": int(plan_frame_policy["fps"]),
        "frame_ceiling": int(plan_frame_policy["max_frames"]),
    }
    actual_profile_values = {
        "width": width,
        "height": height,
        "fps": fps,
        "frame_ceiling": frame_ceiling,
    }
    if actual_profile_values != expected_profile_values:
        raise ValueError(
            "Approved output profile must exactly match the frozen plan frame "
            f"policy; got {actual_profile_values}, expected {expected_profile_values}"
        )
    plan_fps = {int(row["processed_fps"]) for row in rows}
    if plan_fps != {fps}:
        raise ValueError(f"Profile FPS {fps} does not match plan FPS values {plan_fps}")
    observed_max = max(int(row["num_frames"]) for row in rows)
    if observed_max > frame_ceiling:
        raise ValueError(
            f"Plan contains {observed_max} frames but approved ceiling is "
            f"{frame_ceiling}; clips are never truncated. Build a compatible plan."
        )

    require_exact_contract(
        profile["color_policy"], PINNED_COLOR_POLICY, "profile.color_policy"
    )
    toolchain = profile["toolchain"]
    require_exact_contract(
        toolchain,
        {
            "ffmpeg_sha256": sha256_file(ffmpeg),
            "ffprobe_sha256": sha256_file(ffprobe),
        },
        "profile.toolchain",
    )
    require_exact_contract(
        profile["contract"], REQUIRED_PROFILE_CONTRACT, "profile.contract"
    )
    profile_sha256 = sha256_file(profile_path)
    return {
        "profile_id": profile_id,
        "profile_sha256": profile_sha256,
        "output_root": output_root,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_ceiling": frame_ceiling,
        "observed_max_frames": observed_max,
    }


def output_guard(
    *,
    output_root: Path,
    plan_root: Path,
    profile_id: str,
    profile_sha256: str,
) -> None:
    resolved = output_root.resolve()
    forbidden = {
        Path("/").resolve(),
        Path("/workspace/yifu").resolve(),
        REPO_ROOT.resolve(),
        plan_root.resolve(),
    }
    if resolved in forbidden:
        raise ValueError(f"Unsafe extraction output root: {resolved}")
    if resolved.name != profile_id:
        raise ValueError("Output root is not version-bound to profile_id")
    if not resolved.exists():
        return
    final_manifest = resolved / "FULL_EXTRACTION.json"
    run_manifest = resolved / "EXTRACTION_RUN.json"
    if final_manifest.exists():
        final = load_json(final_manifest)
        if (
            final.get("complete") is not True
            or final.get("profile_sha256") != profile_sha256
        ):
            raise ValueError(f"Unrecognized frozen extraction: {resolved}")
        return
    if not run_manifest.exists():
        try:
            next(resolved.iterdir())
        except StopIteration:
            return
        raise ValueError(f"Refusing nonempty unrecognized output root: {resolved}")
    run = load_json(run_manifest)
    if run.get("profile_sha256") != profile_sha256:
        raise ValueError("Existing extraction run uses a different profile")


def source_media_manifest(
    *,
    plan_root: Path,
    timing_path: Path,
    rows: list[dict[str, Any]],
    output_root: Path,
    ffprobe: Path,
) -> tuple[list[dict[str, Any]], str]:
    timing_rows = load_jsonl(timing_path)
    timing_by_id = {str(row["source_video_id"]): row for row in timing_rows}
    sources: dict[str, tuple[Path, str]] = {}
    for row in rows:
        source_id = str(row["source_video_id"])
        source_path = path_arg(str(row["source_video_path"]))
        pts_hash = str(row["source_full_pts_sha256"])
        previous = sources.get(source_id)
        if previous is not None and previous != (source_path, pts_hash):
            raise ValueError(f"Inconsistent source identity for {source_id}")
        sources[source_id] = (source_path, pts_hash)

    manifest_rows: list[dict[str, Any]] = []
    for source_id in sorted(sources):
        source_path, pts_hash = sources[source_id]
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        timing = timing_by_id.get(source_id)
        if timing is None:
            raise ValueError(f"Missing frozen timing row for {source_id}")
        stat = source_path.stat()
        color_probe = probe_source_color(ffprobe, source_path)
        expected_timing = {
            "source_video_path": str(source_path),
            "file_size_bytes": stat.st_size,
            "file_mtime_ns": stat.st_mtime_ns,
            "full_pts_sha256": pts_hash,
            "full_pts_affine_verified": True,
        }
        require_exact_contract(timing, expected_timing, f"source timing {source_id}")
        receipt_path = output_root / ".source_receipts" / f"{source_id}.json"
        if receipt_path.exists():
            receipt = load_json(receipt_path)
            require_exact_contract(
                receipt,
                {
                    "source_video_id": source_id,
                    "source_video_path": str(source_path),
                    "file_size_bytes": stat.st_size,
                    "file_mtime_ns": stat.st_mtime_ns,
                    "source_full_pts_sha256": pts_hash,
                    "source_color_probe": color_probe,
                },
                f"source receipt {source_id}",
            )
            if receipt.get("source_video_sha256") != sha256_file(source_path):
                raise ValueError(f"Source SHA-256 drift for {source_id}")
        else:
            receipt = {
                "source_video_id": source_id,
                "source_video_path": str(source_path),
                "file_size_bytes": stat.st_size,
                "file_mtime_ns": stat.st_mtime_ns,
                "source_full_pts_sha256": pts_hash,
                "source_color_probe": color_probe,
                "source_video_sha256": sha256_file(source_path),
            }
            write_text_atomic(receipt_path, pretty_json(receipt))
        manifest_rows.append(receipt)

    text = "".join(canonical_json(row) + "\n" for row in manifest_rows)
    write_text_atomic(output_root / "source_media_sha256.jsonl", text)
    return manifest_rows, sha256_text(text)


def common_source_input(row: dict[str, Any]) -> list[str]:
    return [
        "-ss",
        seek_seconds(row),
        "-copyts",
        "-i",
        str(path_arg(str(row["source_video_path"]))),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
    ]


def rgb24_frame0_framemd5(ffmpeg: Path, path: Path) -> str:
    return command_stdout(
        [
            str(ffmpeg),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            r"select=eq(n\,0),format=rgb24",
            "-frames:v",
            "1",
            "-fps_mode",
            "passthrough",
            "-f",
            "framemd5",
            "-",
        ]
    )


def materialized_paths(
    output_root: Path,
    row: dict[str, Any],
) -> dict[str, Path]:
    split = str(row["split"])
    if split not in {"train", "test"}:
        raise ValueError(f"Unsupported split: {split}")
    clip_id = str(row["clip_id"])
    return {
        "video": output_root / "videos" / split / f"{clip_id}.mp4",
        "image": output_root / "input_images" / split / f"{clip_id}.png",
        "source_md5": output_root / "framemd5" / split / f"{clip_id}.source.framemd5",
        "decoded_md5": (
            output_root / "framemd5" / split / f"{clip_id}.decoded.framemd5"
        ),
        "receipt": output_root / ".receipts" / split / f"{clip_id}.json",
    }


def verify_resume_receipt(
    *,
    receipt: dict[str, Any],
    row: dict[str, Any],
    paths: dict[str, Path],
    profile_sha256: str,
) -> dict[str, Any]:
    clip_id = str(row["clip_id"])
    require_exact_contract(
        receipt,
        {
            "clip_id": clip_id,
            "plan_row_sha256": sha256_text(canonical_json(row)),
            "profile_sha256": profile_sha256,
            "source_selection_exact_match": True,
            "source_selected_frames_strictly_increasing": True,
            "lossless_pixel_match": True,
            "exact_decoded_frame0_png_match": True,
            "temporal_padding": False,
            "temporal_padding_frames": 0,
        },
        f"clip receipt {clip_id}",
    )
    for path_name, hash_field in (
        ("video", "video_sha256"),
        ("image", "input_image_sha256"),
        ("source_md5", "source_framemd5_file_sha256"),
        ("decoded_md5", "decoded_framemd5_file_sha256"),
    ):
        path = paths[path_name]
        if not path.is_file() or sha256_file(path) != receipt[hash_field]:
            raise ValueError(f"{clip_id}: resumed {path_name} artifact drift")
    materialized = receipt.get("materialized_row")
    if not isinstance(materialized, dict):
        raise ValueError(f"{clip_id}: receipt lacks materialized_row")
    for field, planned_value in row.items():
        if field in {"video", "input_image"}:
            continue
        if materialized.get(field) != planned_value:
            raise ValueError(
                f"{clip_id}: resumed materialized {field} differs from plan"
            )
    expected_materialized = {
        "planned_video": row["video"],
        "planned_input_image": row["input_image"],
        "planned_output_width": row["output_width"],
        "planned_output_height": row["output_height"],
        "video": (Path("videos") / str(row["split"]) / f"{clip_id}.mp4").as_posix(),
        "input_image": (
            Path("input_images") / str(row["split"]) / f"{clip_id}.png"
        ).as_posix(),
        "materialization_profile_sha256": profile_sha256,
        "source_video_sha256_recorded": True,
        "source_selection_exact_match": True,
        "source_selected_frames_strictly_increasing": True,
        "lossless_pixel_match": True,
        "exact_decoded_frame0_png_match": True,
        "video_sha256": receipt["video_sha256"],
        "input_image_sha256": receipt["input_image_sha256"],
        "temporal_padding": False,
        "temporal_padding_frames": 0,
    }
    require_exact_contract(
        materialized,
        expected_materialized,
        f"resumed materialized row {clip_id}",
    )
    validate_output_probe(
        row=row,
        probe=materialized.get("output_probe", {}),
        width=int(row["output_width"]),
        height=int(row["output_height"]),
        fps=int(row["processed_fps"]),
    )
    return materialized


def extract_one(
    *,
    row: dict[str, Any],
    output_root: Path,
    profile_sha256: str,
    width: int,
    height: int,
    fps: int,
    ffmpeg: Path,
    ffprobe: Path,
) -> dict[str, Any]:
    clip_id = str(row["clip_id"])
    paths = materialized_paths(output_root, row)
    if paths["receipt"].exists():
        return verify_resume_receipt(
            receipt=load_json(paths["receipt"]),
            row=row,
            paths=paths,
            profile_sha256=profile_sha256,
        )
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    if any(paths[name].exists() for name in ("video", "image")):
        raise ValueError(
            f"{clip_id}: unreceipted final media exists; use a new versioned root "
            "or inspect and remove only that interrupted artifact"
        )

    indices, selected_pts = reconstruct_source_selection(row)
    selection = select_filter(selected_pts)
    spatial = spatial_filter(fps=fps, width=width, height=height)
    pid = os.getpid()
    temporary_video = paths["video"].with_name(f".{clip_id}.tmp-{pid}.mp4")
    temporary_image = paths["image"].with_name(f".{clip_id}.tmp-{pid}.png")
    source_framemd5 = ""
    decoded_framemd5 = ""
    observed_pts: list[int] = []
    try:
        encode = subprocess.run(
            [
                str(ffmpeg),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "info",
                "-y",
                *common_source_input(row),
                "-vf",
                f"{selection},showinfo,{spatial}",
                "-frames:v",
                str(row["num_frames"]),
                "-fps_mode",
                "cfr",
                "-r",
                str(fps),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-qp",
                "0",
                "-pix_fmt",
                "yuv420p",
                "-color_range",
                "tv",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-chroma_sample_location",
                "left",
                "-movflags",
                "+faststart",
                str(temporary_video),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        observed_pts = [int(match) for match in SHOWINFO_PTS.findall(encode.stderr)]
        if observed_pts != selected_pts:
            raise ValueError(f"{clip_id}: FFmpeg selected unexpected raw source PTS")

        source_framemd5 = command_stdout(
            [
                str(ffmpeg),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                *common_source_input(row),
                "-vf",
                f"{selection},{spatial}",
                "-frames:v",
                str(row["num_frames"]),
                "-fps_mode",
                "passthrough",
                "-f",
                "framemd5",
                "-",
            ]
        )
        decoded_framemd5 = command_stdout(
            [
                str(ffmpeg),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(temporary_video),
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-dn",
                "-f",
                "framemd5",
                "-",
            ]
        )
        source_hashes = parse_framemd5(source_framemd5)
        decoded_hashes = parse_framemd5(decoded_framemd5)
        if len(source_hashes) != int(row["num_frames"]):
            raise ValueError(f"{clip_id}: selected source frame count mismatch")
        if decoded_hashes != source_hashes:
            raise ValueError(f"{clip_id}: lossless decoded pixels differ from source")
        probe = probe_video(ffprobe, temporary_video)
        validate_output_probe(
            row=row,
            probe=probe,
            width=width,
            height=height,
            fps=fps,
        )

        subprocess.run(
            [
                str(ffmpeg),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(temporary_video),
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-dn",
                "-vf",
                r"select=eq(n\,0),format=rgb24",
                "-frames:v",
                "1",
                "-fps_mode",
                "passthrough",
                "-c:v",
                "png",
                "-pix_fmt",
                "rgb24",
                str(temporary_image),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        video_frame0_text = rgb24_frame0_framemd5(ffmpeg, temporary_video)
        png_frame0_text = rgb24_frame0_framemd5(ffmpeg, temporary_image)
        video_frame0_hashes = parse_framemd5(video_frame0_text)
        png_frame0_hashes = parse_framemd5(png_frame0_text)
        if (
            len(video_frame0_hashes) != 1
            or png_frame0_hashes != video_frame0_hashes
        ):
            raise ValueError(
                f"{clip_id}: decoded frame-zero pixels differ from conditioning PNG"
            )

        video_sha256 = sha256_file(temporary_video)
        image_sha256 = sha256_file(temporary_image)
        write_text_atomic(paths["source_md5"], source_framemd5)
        write_text_atomic(paths["decoded_md5"], decoded_framemd5)
        os.replace(temporary_video, paths["video"])
        os.replace(temporary_image, paths["image"])

        materialized = dict(row)
        materialized.update(
            {
                "planned_video": row["video"],
                "planned_input_image": row["input_image"],
                "planned_output_width": row["output_width"],
                "planned_output_height": row["output_height"],
                "video": paths["video"].relative_to(output_root).as_posix(),
                "input_image": paths["image"].relative_to(output_root).as_posix(),
                "output_width": width,
                "output_height": height,
                "processed_fps": fps,
                "materialization_profile_sha256": profile_sha256,
                "source_video_sha256_recorded": True,
                "source_selection_exact_match": True,
                "source_selected_frames_strictly_increasing": True,
                "selected_source_pts_sha256": sha256_text(
                    ",".join(str(value) for value in selected_pts)
                ),
                "ffmpeg_showinfo_selected_pts_sha256": sha256_text(
                    ",".join(str(value) for value in observed_pts)
                ),
                "lossless_pixel_match": True,
                "source_scaled_framemd5_sha256": sha256_text(
                    "\n".join(source_hashes)
                ),
                "decoded_output_framemd5_sha256": sha256_text(
                    "\n".join(decoded_hashes)
                ),
                "exact_decoded_frame0_png_match": True,
                "decoded_frame0_rgb24_framemd5": video_frame0_hashes[0],
                "input_image_rgb24_framemd5": png_frame0_hashes[0],
                "video_sha256": video_sha256,
                "input_image_sha256": image_sha256,
                "output_probe": probe,
                "temporal_padding": False,
                "temporal_padding_frames": 0,
            }
        )
        receipt = {
            "schema_version": EXTRACTION_SCHEMA_VERSION,
            "clip_id": clip_id,
            "plan_row_sha256": sha256_text(canonical_json(row)),
            "profile_sha256": profile_sha256,
            "source_selection_exact_match": True,
            "source_selected_frames_strictly_increasing": True,
            "lossless_pixel_match": True,
            "exact_decoded_frame0_png_match": True,
            "temporal_padding": False,
            "temporal_padding_frames": 0,
            "video_sha256": video_sha256,
            "input_image_sha256": image_sha256,
            "source_framemd5_file_sha256": sha256_file(paths["source_md5"]),
            "decoded_framemd5_file_sha256": sha256_file(paths["decoded_md5"]),
            "materialized_row": materialized,
        }
        write_text_atomic(paths["receipt"], pretty_json(receipt))
        return materialized
    finally:
        for temporary in (temporary_video, temporary_image):
            if temporary.exists():
                temporary.unlink()


def profile_template(
    *,
    plan_root: Path,
    ffmpeg: Path,
    ffprobe: Path,
) -> dict[str, Any]:
    manifest, _, plan_path, _ = validate_plan(plan_root)
    rows_path = plan_root / "plan.jsonl"
    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "extraction_policy_version": EXTRACTION_POLICY_VERSION,
        "profile_id": "REPLACE_WITH_VERSIONED_OUTPUT_BASENAME",
        "approval": {
            "approved_for_full_extraction": False,
            "approved_by": "",
            "approved_at_utc": "",
            "scope": APPROVAL_SCOPE,
            "resolution_and_frame_ceiling_confirmed": False,
        },
        "plan": {
            "root": str(plan_root),
            "manifest_sha256": sha256_file(plan_path),
            "plan_jsonl_sha256": sha256_file(rows_path),
            "policy_version": manifest["policy_version"],
            "policy_fingerprint": manifest["policy_fingerprint"],
        },
        "output": {
            "root": "REPLACE_WITH_ABSOLUTE_VERSIONED_OUTPUT_ROOT",
            "width": None,
            "height": None,
            "fps": manifest["frame_policy"]["fps"],
            "frame_ceiling": None,
        },
        "color_policy": PINNED_COLOR_POLICY,
        "toolchain": {
            "ffmpeg_sha256": sha256_file(ffmpeg),
            "ffprobe_sha256": sha256_file(ffprobe),
        },
        "contract": REQUIRED_PROFILE_CONTRACT,
    }


def validate_frozen_completion(
    *,
    output_root: Path,
    profile_sha256: str,
) -> bool:
    path = output_root / "FULL_EXTRACTION.json"
    if not path.exists():
        return False
    manifest = load_json(path)
    require_exact_contract(
        manifest,
        {
            "complete": True,
            "profile_sha256": profile_sha256,
            "all_plan_rows_materialized": True,
            "all_exact_source_pts_match": True,
            "all_source_frames_strictly_increasing": True,
            "all_lossless_pixel_match": True,
            "all_exact_decoded_frame0_png_match": True,
            "temporal_padding_frames": 0,
            "training_authorized": False,
        },
        "FULL_EXTRACTION",
    )
    for filename, field in (
        ("extracted_rows.jsonl", "extracted_rows_jsonl_sha256"),
        ("source_media_sha256.jsonl", "source_media_sha256_jsonl_sha256"),
    ):
        artifact = output_root / filename
        if not artifact.is_file() or sha256_file(artifact) != manifest[field]:
            raise ValueError(f"Frozen completion artifact drift: {artifact}")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=path_arg)
    parser.add_argument("--plan-root", type=path_arg, default=DEFAULT_PLAN_ROOT)
    parser.add_argument("--ffmpeg-bin", default="ffmpeg")
    parser.add_argument("--ffprobe-bin", default="ffprobe")
    parser.add_argument(
        "--print-profile-template",
        action="store_true",
        help="Print a fail-closed profile template; never extracts media.",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Perform the approved full extraction; absent means validation only.",
    )
    args = parser.parse_args(argv)

    plan_root = args.plan_root.resolve()
    ffmpeg = resolve_executable(args.ffmpeg_bin)
    ffprobe = resolve_executable(args.ffprobe_bin)
    if args.print_profile_template:
        if args.profile is not None or args.run:
            parser.error("--print-profile-template cannot be combined with --profile/--run")
        print(
            pretty_json(
                profile_template(
                    plan_root=plan_root,
                    ffmpeg=ffmpeg,
                    ffprobe=ffprobe,
                )
            ),
            end="",
        )
        return 0
    if args.profile is None:
        parser.error(
            "--profile is required. Resolution and frame ceiling remain undecided; "
            "use --print-profile-template after those choices are approved."
        )
    if not args.profile.is_file():
        raise FileNotFoundError(args.profile)

    plan_manifest, rows, plan_path, timing_path = validate_plan(plan_root)
    rows_path = plan_root / "plan.jsonl"
    profile = load_json(args.profile)
    resolved_profile = validate_profile(
        profile=profile,
        profile_path=args.profile,
        plan_root=plan_root,
        plan_manifest=plan_manifest,
        plan_path=plan_path,
        rows_path=rows_path,
        rows=rows,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
    )
    output_root: Path = resolved_profile["output_root"]
    output_guard(
        output_root=output_root,
        plan_root=plan_root,
        profile_id=resolved_profile["profile_id"],
        profile_sha256=resolved_profile["profile_sha256"],
    )
    if not args.run:
        print(
            "Profile is valid but no media was extracted. Re-run with --run only "
            "after confirming this approved profile."
        )
        return 0
    if validate_frozen_completion(
        output_root=output_root,
        profile_sha256=resolved_profile["profile_sha256"],
    ):
        print(f"Full extraction is already frozen and verified at {output_root}.")
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    write_text_atomic(
        output_root / "EXTRACTION_PROFILE.json",
        args.profile.read_text(encoding="utf-8"),
    )
    script_path = Path(__file__).resolve()
    run_manifest = {
        "schema_version": EXTRACTION_SCHEMA_VERSION,
        "extraction_policy_version": EXTRACTION_POLICY_VERSION,
        "profile_id": resolved_profile["profile_id"],
        "profile_sha256": resolved_profile["profile_sha256"],
        "plan_root": str(plan_root),
        "plan_manifest_sha256": sha256_file(plan_path),
        "plan_jsonl_sha256": sha256_file(rows_path),
        "extractor_script": str(script_path),
        "extractor_script_sha256": sha256_file(script_path),
        "ffmpeg_path": str(ffmpeg),
        "ffmpeg_sha256": sha256_file(ffmpeg),
        "ffmpeg_version": command_stdout([str(ffmpeg), "-version"]).splitlines()[0],
        "ffprobe_path": str(ffprobe),
        "ffprobe_sha256": sha256_file(ffprobe),
        "ffprobe_version": command_stdout([str(ffprobe), "-version"]).splitlines()[0],
        "training_authorized": False,
    }
    write_text_atomic(output_root / "EXTRACTION_RUN.json", pretty_json(run_manifest))

    source_rows, source_manifest_hash = source_media_manifest(
        plan_root=plan_root,
        timing_path=timing_path,
        rows=rows,
        output_root=output_root,
        ffprobe=ffprobe,
    )
    source_sha256_by_id = {
        str(row["source_video_id"]): str(row["source_video_sha256"])
        for row in source_rows
    }
    materialized_rows: list[dict[str, Any]] = []
    total = len(rows)
    for index, row in enumerate(rows, start=1):
        materialized = extract_one(
            row=row,
            output_root=output_root,
            profile_sha256=resolved_profile["profile_sha256"],
            width=resolved_profile["width"],
            height=resolved_profile["height"],
            fps=resolved_profile["fps"],
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
        )
        materialized["source_video_sha256"] = source_sha256_by_id[
            str(row["source_video_id"])
        ]
        materialized_rows.append(materialized)
        if index == 1 or index % 25 == 0 or index == total:
            print(f"Verified {index}/{total} clips", flush=True)

    # Catch any source mutation that occurred during the potentially long run.
    for source in source_rows:
        source_path = path_arg(str(source["source_video_path"]))
        if sha256_file(source_path) != source["source_video_sha256"]:
            raise ValueError(
                f"Source changed during extraction: {source['source_video_id']}"
            )

    extracted_text = "".join(
        canonical_json(row) + "\n" for row in materialized_rows
    )
    write_text_atomic(output_root / "extracted_rows.jsonl", extracted_text)
    extracted_path = output_root / "extracted_rows.jsonl"
    source_manifest_path = output_root / "source_media_sha256.jsonl"
    manifest = {
        "schema_version": EXTRACTION_SCHEMA_VERSION,
        "extraction_policy_version": EXTRACTION_POLICY_VERSION,
        "complete": True,
        "profile_id": resolved_profile["profile_id"],
        "profile_sha256": resolved_profile["profile_sha256"],
        "materialization_fingerprint": sha256_text(
            canonical_json(
                {
                    "profile_sha256": resolved_profile["profile_sha256"],
                    "plan_manifest_sha256": sha256_file(plan_path),
                    "plan_jsonl_sha256": sha256_file(rows_path),
                }
            )
        ),
        "step2_policy_version": plan_manifest["policy_version"],
        "step2_policy_fingerprint": plan_manifest["policy_fingerprint"],
        "plan_root": str(plan_root),
        "plan_manifest_sha256": sha256_file(plan_path),
        "plan_jsonl_sha256": sha256_file(rows_path),
        "clips": len(materialized_rows),
        "source_videos": len(source_rows),
        "total_frames": sum(int(row["num_frames"]) for row in materialized_rows),
        "fps": resolved_profile["fps"],
        "width": resolved_profile["width"],
        "height": resolved_profile["height"],
        "frame_ceiling": resolved_profile["frame_ceiling"],
        "observed_max_frames": resolved_profile["observed_max_frames"],
        "all_plan_rows_materialized": len(materialized_rows) == len(rows),
        "all_frame_counts_4n1": all(
            (int(row["num_frames"]) - 1) % 4 == 0 for row in materialized_rows
        ),
        "all_frames_within_approved_ceiling": all(
            int(row["num_frames"]) <= resolved_profile["frame_ceiling"]
            for row in materialized_rows
        ),
        "all_exact_source_pts_match": all(
            row["source_selection_exact_match"] for row in materialized_rows
        ),
        "all_source_frames_strictly_increasing": all(
            row["source_selected_frames_strictly_increasing"]
            for row in materialized_rows
        ),
        "all_lossless_pixel_match": all(
            row["lossless_pixel_match"] for row in materialized_rows
        ),
        "all_exact_decoded_frame0_png_match": all(
            row["exact_decoded_frame0_png_match"] for row in materialized_rows
        ),
        "temporal_padding": False,
        "temporal_padding_frames": 0,
        "color_policy": PINNED_COLOR_POLICY,
        "extracted_rows": "extracted_rows.jsonl",
        "extracted_rows_jsonl_sha256": sha256_file(extracted_path),
        "source_media_sha256_manifest": "source_media_sha256.jsonl",
        "source_media_sha256_jsonl_sha256": sha256_file(source_manifest_path),
        "source_media_manifest_canonical_sha256": source_manifest_hash,
        "extractor_script": str(script_path),
        "extractor_script_sha256": sha256_file(script_path),
        "training_authorized": False,
    }
    required_true = (
        "all_plan_rows_materialized",
        "all_frame_counts_4n1",
        "all_frames_within_approved_ceiling",
        "all_exact_source_pts_match",
        "all_source_frames_strictly_increasing",
        "all_lossless_pixel_match",
        "all_exact_decoded_frame0_png_match",
    )
    if not all(manifest[field] is True for field in required_true):
        raise ValueError("Refusing to finalize: one or more exhaustive gates failed")
    write_text_atomic(output_root / "FULL_EXTRACTION.json", pretty_json(manifest))
    print(
        f"Frozen and exhaustively verified {len(materialized_rows)} clips at "
        f"{output_root}; training remains unauthorized."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
