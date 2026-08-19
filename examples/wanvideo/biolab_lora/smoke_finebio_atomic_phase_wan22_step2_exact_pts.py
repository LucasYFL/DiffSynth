#!/usr/bin/env python3
"""Materialize and verify a small exact-source-PTS Step-2 extraction smoke.

This is deliberately a smoke runner, not a bulk dataset extractor. It selects
the minimum, target, maximum-observed, and every physical-EOF plan row; requires
the frozen no-padding/exact-PTS contract; encodes losslessly; and proves that
the decoded output pixels match the selected/scaled source pixels frame for
frame.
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
SMOKE_SCHEMA_VERSION = 1
SMOKE_POLICY_VERSION = "finebio-wan22-step2-exact-source-pts-smoke-v1"
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PLAN_ROOT = (
    REPO_ROOT / "data" / "finebio_atomic_phase_wan22_step2_nopad_16fps_512x384_v5"
)
DEFAULT_OUTPUT_ROOT = DEFAULT_PLAN_ROOT / "smoke_exact_pts_v1"
SHOWINFO_PTS = re.compile(r"\bn:\s*\d+\s+pts:\s*(-?\d+)\b")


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
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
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


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        if existing != content:
            raise ValueError(f"Refusing drift in existing smoke artifact: {path}")
        return
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def output_guard(plan_root: Path, output_root: Path) -> None:
    resolved = output_root.resolve()
    forbidden = {
        Path("/").resolve(),
        Path("/workspace/yifu").resolve(),
        REPO_ROOT.resolve(),
        plan_root.resolve(),
    }
    if resolved in forbidden:
        raise ValueError(f"Unsafe smoke output root: {resolved}")
    existing_manifest = resolved / "SMOKE.json"
    if resolved.exists() and not existing_manifest.exists():
        try:
            next(resolved.iterdir())
        except StopIteration:
            return
        raise ValueError(f"Refusing nonempty unrecognized smoke root: {resolved}")
    if existing_manifest.exists():
        raise ValueError(
            f"Smoke root is already frozen: {resolved}. Use a new versioned root."
        )


def select_smoke_rows(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    if not rows:
        raise ValueError("Plan has no rows")
    ordered = sorted(
        rows,
        key=lambda row: (
            str(row["split"]),
            str(row["source_video_id"]),
            float(row["clip_start_s"]),
            str(row["clip_id"]),
        ),
    )
    observed_max = max(int(row["num_frames"]) for row in ordered)
    target_frames = 161
    reasons: dict[str, list[str]] = {}
    selected: list[dict[str, Any]] = []

    def add(row: dict[str, Any], reason: str) -> None:
        clip_id = str(row["clip_id"])
        if clip_id not in reasons:
            reasons[clip_id] = []
            selected.append(row)
        reasons[clip_id].append(reason)

    for frame_count, reason in (
        (81, "minimum_81_frames"),
        (target_frames, "target_161_frames"),
        (observed_max, f"maximum_observed_{observed_max}_frames"),
    ):
        try:
            row = next(row for row in ordered if int(row["num_frames"]) == frame_count)
        except StopIteration as error:
            raise ValueError(
                f"Plan has no row for required smoke bucket {frame_count}"
            ) from error
        add(row, reason)
    eof_rows = sorted(
        (row for row in ordered if bool(row["source_read_reaches_media_end"])),
        key=lambda row: str(row["clip_id"]),
    )
    if not eof_rows:
        raise ValueError("Plan has no physical-EOF row")
    for row in eof_rows:
        add(row, "physical_eof")
    return selected, reasons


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
    fps = int(row["processed_fps"])
    if MICROSECONDS % fps:
        raise ValueError(f"{row['clip_id']}: FPS does not divide one second")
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
    pts = [first_pts + index * frame_pts_step for index in indices]
    last_frame_pts = int(row["source_last_frame_pts"])
    source_frame_count = (last_frame_pts - first_pts) // frame_pts_step + 1
    if indices[0] < 0 or indices[-1] >= source_frame_count:
        raise ValueError(f"{row['clip_id']}: reconstructed selection is out of bounds")
    if any(right <= left for left, right in zip(indices, indices[1:])):
        raise ValueError(
            f"{row['clip_id']}: reconstructed source frames are not increasing"
        )
    index_hash = sha256_text(",".join(str(index) for index in indices))
    if index_hash != row["source_selected_frame_indices_sha256"]:
        raise ValueError(f"{row['clip_id']}: selected-index hash mismatch")
    expected = {
        "source_first_selected_frame_index": indices[0],
        "source_last_selected_frame_index": indices[-1],
        "source_first_selected_pts": pts[0],
        "source_last_selected_pts": pts[-1],
    }
    for field, value in expected.items():
        if int(row[field]) != value:
            raise ValueError(f"{row['clip_id']}: {field} mismatch")
    return indices, pts


def select_filter(pts: Iterable[int]) -> str:
    expression = "+".join(f"eq(pts\\,{value})" for value in pts)
    if not expression:
        raise ValueError("Cannot construct an empty select expression")
    return f"select={expression}"


def spatial_filter(row: dict[str, Any]) -> str:
    fps = int(row["processed_fps"])
    width = int(row["output_width"])
    height = int(row["output_height"])
    return ",".join(
        (
            f"setpts=N/({fps}*TB)",
            (
                f"scale={width}:{height}:force_original_aspect_ratio=decrease:"
                "flags=lanczos"
            ),
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black",
            "setsar=1",
            "format=yuv420p",
        )
    )


def seek_seconds(row: dict[str, Any]) -> str:
    first_time = Fraction(int(row["source_first_selected_pts"])) * Fraction(
        str(row["source_time_base"])
    )
    seek = max(Fraction(0), first_time - 2)
    return f"{float(seek):.6f}"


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


def probe_output(ffprobe: Path, output_path: Path) -> dict[str, Any]:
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
                    "avg_frame_rate,nb_read_frames"
                ),
                "-of",
                "json",
                str(output_path),
            ]
        )
    )
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected one output video stream: {output_path}")
    return streams[0]


def validate_output_probe(
    row: dict[str, Any],
    output_probe: dict[str, Any],
) -> None:
    clip_id = str(row["clip_id"])
    expected = {
        "codec_name": "h264",
        "pix_fmt": "yuv420p",
        "width": int(row["output_width"]),
        "height": int(row["output_height"]),
        "nb_read_frames": str(row["num_frames"]),
    }
    for field, value in expected.items():
        if output_probe.get(field) != value:
            raise ValueError(
                f"{clip_id}: output {field}={output_probe.get(field)!r}, "
                f"expected {value!r}"
            )
    fps = Fraction(int(row["processed_fps"]), 1)
    for field in ("r_frame_rate", "avg_frame_rate"):
        if Fraction(str(output_probe[field])) != fps:
            raise ValueError(f"{clip_id}: output {field} is not {fps}")
    frames = int(row["num_frames"])
    if (frames - 1) % 4:
        raise ValueError(f"{clip_id}: output frame count is not 4n+1")


def extract_one(
    *,
    row: dict[str, Any],
    reasons: list[str],
    output_root: Path,
    ffmpeg: Path,
    ffprobe: Path,
) -> dict[str, Any]:
    clip_id = str(row["clip_id"])
    source_path = Path(str(row["source_video_path"]))
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    indices, selected_pts = reconstruct_source_selection(row)
    selected_pts_hash = sha256_text(",".join(str(value) for value in selected_pts))
    selection = select_filter(selected_pts)
    spatial = spatial_filter(row)
    output_path = output_root / "videos" / f"{clip_id}.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise ValueError(f"Refusing existing smoke video: {output_path}")
    temporary = output_path.with_name(f".{output_path.stem}.tmp-{os.getpid()}.mp4")
    common_input = [
        "-ss",
        seek_seconds(row),
        "-copyts",
        "-i",
        str(source_path),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
    ]
    encode_command = [
        str(ffmpeg),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "info",
        "-y",
        *common_input,
        "-vf",
        f"{selection},showinfo,{spatial}",
        "-frames:v",
        str(row["num_frames"]),
        "-fps_mode",
        "cfr",
        "-r",
        str(row["processed_fps"]),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-qp",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    try:
        encoded = subprocess.run(
            encode_command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        observed_pts = [int(match) for match in SHOWINFO_PTS.findall(encoded.stderr)]
        if observed_pts != selected_pts:
            raise ValueError(f"{clip_id}: FFmpeg selected unexpected source PTS")
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()

    source_framemd5 = command_stdout(
        [
            str(ffmpeg),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            *common_input,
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
            str(output_path),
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
    expected_frames = int(row["num_frames"])
    if len(source_hashes) != expected_frames:
        raise ValueError(f"{clip_id}: source framemd5 count mismatch")
    if decoded_hashes != source_hashes:
        raise ValueError(f"{clip_id}: lossless decoded pixels differ from source")
    output_probe = probe_output(ffprobe, output_path)
    validate_output_probe(row, output_probe)

    source_md5_path = output_root / "framemd5" / f"{clip_id}.source.framemd5"
    decoded_md5_path = output_root / "framemd5" / f"{clip_id}.decoded.framemd5"
    write_text_atomic(source_md5_path, source_framemd5)
    write_text_atomic(decoded_md5_path, decoded_framemd5)
    return {
        "clip_id": clip_id,
        "selection_reasons": reasons,
        "split": row["split"],
        "source_video_id": row["source_video_id"],
        "source_video_path": str(source_path),
        "source_full_pts_sha256": row["source_full_pts_sha256"],
        "source_read_reaches_media_end": row["source_read_reaches_media_end"],
        "num_frames": expected_frames,
        "processed_fps": row["processed_fps"],
        "output_width": row["output_width"],
        "output_height": row["output_height"],
        "temporal_padding": False,
        "temporal_padding_frames": 0,
        "source_first_selected_frame_index": indices[0],
        "source_last_selected_frame_index": indices[-1],
        "source_first_selected_pts": selected_pts[0],
        "source_last_selected_pts": selected_pts[-1],
        "selected_source_pts_sha256": selected_pts_hash,
        "ffmpeg_showinfo_selected_pts_sha256": sha256_text(
            ",".join(str(value) for value in observed_pts)
        ),
        "source_selection_exact_match": True,
        "source_selected_frames_strictly_increasing": True,
        "source_tail_selected_pts": selected_pts[-5:],
        "source_scaled_framemd5_sha256": sha256_text("\n".join(source_hashes)),
        "decoded_output_framemd5_sha256": sha256_text("\n".join(decoded_hashes)),
        "lossless_pixel_match": True,
        "source_tail_framemd5": source_hashes[-5:],
        "decoded_tail_framemd5": decoded_hashes[-5:],
        "output_probe": output_probe,
        "output_path": str(output_path.relative_to(output_root)),
        "output_sha256": sha256_file(output_path),
        "source_framemd5_path": str(source_md5_path.relative_to(output_root)),
        "decoded_framemd5_path": str(decoded_md5_path.relative_to(output_root)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-root", type=path_arg, default=DEFAULT_PLAN_ROOT)
    parser.add_argument("--output-root", type=path_arg, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--ffmpeg-bin", default="ffmpeg")
    parser.add_argument("--ffprobe-bin", default="ffprobe")
    args = parser.parse_args(argv)

    plan_root = args.plan_root.resolve()
    output_root = args.output_root.resolve()
    output_guard(plan_root, output_root)
    plan_path = plan_root / "PLAN.json"
    rows_path = plan_root / "plan.jsonl"
    plan_manifest = json.loads(plan_path.read_text(encoding="utf-8"))
    required_contract = {
        "media_extracted": False,
        "training_run": False,
        "temporal_padding": False,
        "source_extraction_contract": "select_exact_planned_raw_pts",
        "generic_fps_filter_authorized": False,
        "physical_source_bounds_enforced": True,
        "physical_source_label_purity_enforced": True,
    }
    for field, value in required_contract.items():
        if plan_manifest.get(field) != value:
            raise ValueError(
                f"Plan contract {field}={plan_manifest.get(field)!r}, "
                f"expected {value!r}"
            )
    if sha256_file(rows_path) != plan_manifest["plan_jsonl_sha256"]:
        raise ValueError("Frozen plan.jsonl hash mismatch")
    rows = load_jsonl(rows_path)
    selected_rows, reasons = select_smoke_rows(rows)
    ffmpeg = resolve_executable(args.ffmpeg_bin)
    ffprobe = resolve_executable(args.ffprobe_bin)
    output_root.mkdir(parents=True, exist_ok=True)
    smoke_rows = [
        extract_one(
            row=row,
            reasons=reasons[str(row["clip_id"])],
            output_root=output_root,
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
        )
        for row in selected_rows
    ]
    rows_text = "".join(canonical_json(row) + "\n" for row in smoke_rows)
    write_text_atomic(output_root / "smoke_rows.jsonl", rows_text)
    eof_rows = sum(bool(row["source_read_reaches_media_end"]) for row in smoke_rows)
    summary = {
        "schema_version": SMOKE_SCHEMA_VERSION,
        "smoke_policy_version": SMOKE_POLICY_VERSION,
        "step2_policy_version": plan_manifest["policy_version"],
        "step2_policy_fingerprint": plan_manifest["policy_fingerprint"],
        "plan_root": str(plan_root),
        "plan_manifest_sha256": sha256_file(plan_path),
        "plan_jsonl_sha256": sha256_file(rows_path),
        "smoke_script": str(Path(__file__).resolve()),
        "smoke_script_sha256": sha256_file(Path(__file__).resolve()),
        "ffmpeg_path": str(ffmpeg),
        "ffmpeg_sha256": sha256_file(ffmpeg),
        "ffmpeg_version": command_stdout([str(ffmpeg), "-version"]).splitlines()[0],
        "ffprobe_path": str(ffprobe),
        "ffprobe_sha256": sha256_file(ffprobe),
        "ffprobe_version": command_stdout([str(ffprobe), "-version"]).splitlines()[0],
        "clips": len(smoke_rows),
        "physical_eof_clips": eof_rows,
        "frame_counts": [row["num_frames"] for row in smoke_rows],
        "total_frames": sum(int(row["num_frames"]) for row in smoke_rows),
        "all_frame_counts_4n1": all(
            (int(row["num_frames"]) - 1) % 4 == 0 for row in smoke_rows
        ),
        "all_exact_source_pts_match": all(
            row["source_selection_exact_match"] for row in smoke_rows
        ),
        "all_source_frames_strictly_increasing": all(
            row["source_selected_frames_strictly_increasing"] for row in smoke_rows
        ),
        "all_lossless_pixel_match": all(
            row["lossless_pixel_match"] for row in smoke_rows
        ),
        "temporal_padding_frames": 0,
        "smoke_rows_jsonl_sha256": sha256_text(rows_text),
        "bulk_media_extraction_authorized": False,
        "training_authorized": False,
    }
    write_text_atomic(output_root / "SMOKE.json", pretty_json(summary))
    print(
        f"Verified {len(smoke_rows)} exact-PTS smoke clips "
        f"({summary['total_frames']} frames, {eof_rows} physical EOF); "
        f"artifacts frozen at {output_root}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
