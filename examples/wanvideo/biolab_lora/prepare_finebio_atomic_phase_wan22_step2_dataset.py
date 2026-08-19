#!/usr/bin/env python3
"""Plan the no-padding FineBio atomic-phase dataset for Wan2.2 Step 2.

This planner deliberately does not extract media or launch training. It rebuilds
action groups from the original FineBio annotations, chooses real-frame 4n+1
windows, and writes an auditable manifest. The legacy clone-padded adapter stays
untouched so completed experiments remain reproducible.
"""

from __future__ import annotations

import argparse
import bisect
import functools
import collections
import dataclasses
import fractions
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE_PLANNER = Path(
    "/workspace/yifu/code/LTX-2/scripts/finebio_atomic_phase_data_prep.py"
)
DEFAULT_FINEBIO_ROOT = Path("/workspace/shilong/data/finebio")
DEFAULT_ANNOTATION_JSON = Path(
    "/workspace/yifu/code/FineBio/"
    "atomic_operation_detection/actionformer2/data/annotations/annotation_all.json"
)
DEFAULT_SPLIT_ROOT = Path(
    "/workspace/yifu/code/LTX-2/projects/"
    "i2v-finebio-atomic-phase-16fps-ltx23-20260723/recovery_split"
)
DEFAULT_OUTPUT_ROOT = (
    REPO_ROOT / "data/finebio_atomic_phase_wan22_step2_nopad_16fps_512x384_v5"
)
LEGACY_OUTPUT_ROOT = REPO_ROOT / "data/finebio_atomic_phase_wan22_16fps_512x384"

POLICY_VERSION = "finebio-atomic-phase-wan4n1-nopad-target10-min81-sourcepts-v5"
SCHEMA_VERSION = 1
MICROSECONDS = 1_000_000
SPLITS = ("train", "test")


def ceil_div(numerator: int, denominator: int) -> int:
    return -((-numerator) // denominator)


@dataclass(frozen=True)
class FramePolicy:
    fps: int = 16
    divisor: int = 4
    remainder: int = 1
    min_frames: int = 81
    target_frames: int = 161
    max_frames: int = 337
    nearby_gap_us: int = MICROSECONDS
    max_merge_gap_us: int = 3 * MICROSECONDS
    width: int = 512
    height: int = 384
    source_sample_selection: str = "first_source_pts_gte_nominal"

    def validate(self) -> None:
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if self.divisor <= 0 or self.remainder != 1:
            raise ValueError("Step 2 currently requires frame counts of 4n+1")
        for name, value in (
            ("min_frames", self.min_frames),
            ("target_frames", self.target_frames),
            ("max_frames", self.max_frames),
        ):
            if value < 1 or (value - self.remainder) % self.divisor:
                raise ValueError(f"{name} must be {self.divisor}n+1, got {value}")
        if not self.min_frames <= self.target_frames <= self.max_frames:
            raise ValueError("Expected min_frames <= target_frames <= max_frames")
        if self.nearby_gap_us < 0 or self.max_merge_gap_us < 0:
            raise ValueError("merge-gap thresholds must be nonnegative")
        if self.max_merge_gap_us < self.nearby_gap_us:
            raise ValueError("max_merge_gap_us must be >= nearby_gap_us")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")
        if self.source_sample_selection != "first_source_pts_gte_nominal":
            raise ValueError(
                "Step 2 v5 requires ceiling selection on the physical source PTS grid"
            )

    @property
    def frame_interval_us(self) -> int:
        if MICROSECONDS % self.fps:
            raise ValueError(
                "fps must divide one million for integer timestamp planning"
            )
        return MICROSECONDS // self.fps


@dataclass(frozen=True)
class Candidate:
    start_index: int
    end_index: int
    start_us: int
    last_frame_us: int
    num_frames: int
    long_gap_count: int
    max_internal_gap_us: int
    action_start_us: int
    action_end_us: int
    available_start_us: int
    available_end_us: int

    @property
    def support_us(self) -> int:
        return self.last_frame_us - self.start_us

    @property
    def action_span_us(self) -> int:
        return self.action_end_us - self.action_start_us


@dataclass(frozen=True)
class ActionInterval:
    annotation_id: str
    start_us: int
    end_us: int


@dataclass(frozen=True)
class ActionObstacleIndex:
    starts: tuple[int, ...]
    prefix_max_ends: tuple[int, ...]
    ends: tuple[int, ...]

    @classmethod
    def from_intervals(
        cls,
        intervals: tuple[ActionInterval, ...],
    ) -> "ActionObstacleIndex":
        ordered = sorted(
            intervals,
            key=lambda interval: (
                interval.start_us,
                interval.end_us,
                interval.annotation_id,
            ),
        )
        invalid = next(
            (interval for interval in ordered if interval.end_us <= interval.start_us),
            None,
        )
        if invalid is not None:
            raise ValueError(f"Invalid half-open action interval: {invalid}")
        starts = tuple(interval.start_us for interval in ordered)
        prefix_max_ends: list[int] = []
        running_max_end: int | None = None
        for interval in ordered:
            running_max_end = (
                interval.end_us
                if running_max_end is None
                else max(running_max_end, interval.end_us)
            )
            prefix_max_ends.append(running_max_end)
        return cls(
            starts=starts,
            prefix_max_ends=tuple(prefix_max_ends),
            ends=tuple(sorted(interval.end_us for interval in intervals)),
        )

    def overlaps(self, start_us: int, end_us: int) -> bool:
        stop = bisect.bisect_left(self.starts, end_us)
        return stop > 0 and self.prefix_max_ends[stop - 1] > start_us

    def latest_end_at_or_before(self, time_us: int) -> int | None:
        position = bisect.bisect_right(self.ends, time_us)
        return self.ends[position - 1] if position else None

    def earliest_start_at_or_after(self, time_us: int) -> int | None:
        position = bisect.bisect_left(self.starts, time_us)
        return self.starts[position] if position < len(self.starts) else None


@dataclass(frozen=True)
class StepInput:
    source_spec: Any
    components: tuple[Any, ...]
    range_start_us: int
    range_end_us: int
    split: str
    total_steps: int
    source_timing: "SourceTiming"
    source_components_rejected: bool
    source_actions: tuple[Any, ...]
    excluded_action_intervals: tuple[ActionInterval, ...]


@dataclass(frozen=True)
class SourceTiming:
    source_video_id: str
    source_video_path: Path
    first_frame_pts: int
    last_frame_pts: int
    last_frame_duration_pts: int
    first_frame_time_us: int
    last_frame_time_us: int
    last_frame_duration_us: int
    stream_duration_us: int
    format_duration_us: int
    num_frames: int
    r_frame_rate: str
    avg_frame_rate: str
    codec_name: str
    width: int
    height: int
    time_base: str
    nominal_last_frame_time_us: int
    full_packet_count: int
    full_pts_sha256: str
    tail_probe_start_us: int
    tail_packet_count: int
    file_size_bytes: int
    file_mtime_ns: int

    @functools.cached_property
    def source_rate(self) -> fractions.Fraction:
        return fractions.Fraction(self.r_frame_rate)

    @property
    def time_base_fraction(self) -> fractions.Fraction:
        return fractions.Fraction(self.time_base)

    @property
    def frame_pts_step(self) -> int:
        step = fractions.Fraction(1, 1) / self.source_rate / self.time_base_fraction
        if step.denominator != 1:
            raise ValueError(f"Non-integral source PTS step for {self.source_video_id}")
        return int(step)

    def source_frame_pts(self, index: int) -> int:
        if not 0 <= index < self.num_frames:
            raise ValueError(f"Source frame index out of range: {index}")
        return self.first_frame_pts + index * self.frame_pts_step

    def source_frame_time_floor_us(self, index: int) -> int:
        pts = self.source_frame_pts(index)
        time_base = self.time_base_fraction
        return pts * time_base.numerator * MICROSECONDS // time_base.denominator

    def source_frame_time_ceil_us(self, index: int) -> int:
        pts = self.source_frame_pts(index)
        time_base = self.time_base_fraction
        return ceil_div(
            pts * time_base.numerator * MICROSECONDS,
            time_base.denominator,
        )

    def first_source_frame_index_at_or_after_us(self, time_us: int) -> int:
        time_base = self.time_base_fraction
        numerator = (
            time_us * time_base.denominator
            - self.first_frame_pts * time_base.numerator * MICROSECONDS
        )
        denominator = self.frame_pts_step * time_base.numerator * MICROSECONDS
        return ceil_div(numerator, denominator)

    def last_source_frame_index_at_or_before_us(self, time_us: int) -> int:
        time_base = self.time_base_fraction
        numerator = (
            time_us * time_base.denominator
            - self.first_frame_pts * time_base.numerator * MICROSECONDS
        )
        denominator = self.frame_pts_step * time_base.numerator * MICROSECONDS
        return numerator // denominator

    def selected_source_frame_index(self, nominal_time_us: int) -> int:
        return self.first_source_frame_index_at_or_after_us(nominal_time_us)

    def latest_ceiling_sample_before_us(self, boundary_us: int) -> int:
        safe_index = min(
            self.first_source_frame_index_at_or_after_us(boundary_us) - 1,
            self.num_frames - 1,
        )
        if safe_index < 0:
            return self.source_frame_time_floor_us(0) - 1
        return self.source_frame_time_floor_us(safe_index)

    def latest_ceiling_sample_at_or_before_us(self, boundary_us: int) -> int:
        safe_index = min(
            self.last_source_frame_index_at_or_before_us(boundary_us),
            self.num_frames - 1,
        )
        if safe_index < 0:
            return self.source_frame_time_floor_us(0) - 1
        return self.source_frame_time_floor_us(safe_index)

    def source_frame_end_ceil_us(self, index: int) -> int:
        pts = self.source_frame_pts(index)
        duration_pts = (
            self.last_frame_duration_pts
            if index == self.num_frames - 1
            else self.frame_pts_step
        )
        time_base = self.time_base_fraction
        return ceil_div(
            (pts + duration_pts) * time_base.numerator * MICROSECONDS,
            time_base.denominator,
        )

    @property
    def last_frame_sample_bound_us(self) -> int:
        return self.source_frame_time_floor_us(self.num_frames - 1)

    @property
    def media_end_exclusive_us(self) -> int:
        return self.source_frame_end_ceil_us(self.num_frames - 1)

    def payload(self) -> dict[str, Any]:
        return {
            "source_video_id": self.source_video_id,
            "source_video_path": str(self.source_video_path),
            "first_frame_pts": self.first_frame_pts,
            "last_frame_pts": self.last_frame_pts,
            "last_frame_duration_pts": self.last_frame_duration_pts,
            "frame_pts_step": self.frame_pts_step,
            "first_frame_time_s": us_to_seconds(self.first_frame_time_us),
            "last_frame_time_s": us_to_seconds(self.last_frame_time_us),
            "last_frame_duration_s": us_to_seconds(self.last_frame_duration_us),
            "last_frame_sample_bound_s": us_to_seconds(self.last_frame_sample_bound_us),
            "media_end_exclusive_s": us_to_seconds(self.media_end_exclusive_us),
            "stream_duration_s": us_to_seconds(self.stream_duration_us),
            "format_duration_s": us_to_seconds(self.format_duration_us),
            "num_frames": self.num_frames,
            "r_frame_rate": self.r_frame_rate,
            "avg_frame_rate": self.avg_frame_rate,
            "codec_name": self.codec_name,
            "width": self.width,
            "height": self.height,
            "time_base": self.time_base,
            "nominal_last_frame_time_s": us_to_seconds(self.nominal_last_frame_time_us),
            "tail_probe_start_s": us_to_seconds(self.tail_probe_start_us),
            "tail_packet_count": self.tail_packet_count,
            "full_packet_count": self.full_packet_count,
            "full_pts_sha256": self.full_pts_sha256,
            "full_pts_affine_verified": True,
            "first_time_authority": "stream_start_pts_verified_by_first_packet",
            "last_time_authority": "bounded_tail_raw_integer_packet_pts",
            "file_size_bytes": self.file_size_bytes,
            "file_mtime_ns": self.file_mtime_ns,
            "timing_authority": "full_packet_raw_integer_pts_affine_verified",
        }


def path_arg(value: str) -> Path:
    return Path(value).expanduser().resolve()


def seconds_to_us(value: float | str) -> int:
    return int(round(float(value) * MICROSECONDS))


def us_to_seconds(value: int) -> float:
    return value / MICROSECONDS


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def jsonl_text(rows: Iterable[dict[str, Any]]) -> str:
    return "".join(canonical_json(row) + "\n" for row in rows)


def pretty_json(payload: Any) -> str:
    return (
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n"
    )


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        if existing != content:
            raise ValueError(
                f"Refusing provenance drift in existing plan artifact: {path}. "
                "Use a new output root."
            )
        return
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def resolve_executable(value: str) -> Path:
    resolved = shutil.which(value)
    if resolved is None:
        candidate = Path(value).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            resolved = str(candidate.resolve())
    if resolved is None:
        raise FileNotFoundError(f"Executable not found: {value}")
    return Path(resolved).resolve()


def run_ffprobe_json(
    ffprobe_bin: Path,
    arguments: list[str],
    source_path: Path,
) -> dict[str, Any]:
    completed = subprocess.run(
        [str(ffprobe_bin), "-v", "error", *arguments, str(source_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        raise RuntimeError(
            f"ffprobe failed for {source_path}: {completed.stderr.strip()}"
        )
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid ffprobe JSON for {source_path}") from exc


def _fraction_frame_duration_us(rate_text: str) -> int:
    rate = fractions.Fraction(rate_text)
    if rate <= 0:
        raise ValueError(f"Invalid source frame rate: {rate_text}")
    return int(round(MICROSECONDS / float(rate)))


def probe_source_timing(
    source_video_id: str,
    source_path: Path,
    *,
    ffprobe_bin: Path,
    tail_probe_window_us: int,
) -> SourceTiming:
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    metadata = run_ffprobe_json(
        ffprobe_bin,
        [
            "-select_streams",
            "v:0",
            "-show_entries",
            (
                "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,"
                "time_base,nb_frames,start_pts,start_time,duration:format=duration"
            ),
            "-of",
            "json",
        ],
        source_path,
    )
    streams = metadata.get("streams") or []
    if len(streams) != 1:
        raise ValueError(
            f"Expected one selected video stream for {source_path}, got {len(streams)}"
        )
    stream = streams[0]
    format_payload = metadata.get("format") or {}
    required = (
        "codec_name",
        "width",
        "height",
        "r_frame_rate",
        "avg_frame_rate",
        "time_base",
        "nb_frames",
        "start_pts",
        "start_time",
        "duration",
    )
    missing = [field for field in required if field not in stream]
    if missing or "duration" not in format_payload:
        raise ValueError(
            f"Incomplete ffprobe stream metadata for {source_path}: {missing}"
        )

    reported_first_frame_time_us = seconds_to_us(stream["start_time"])
    first_frame_pts = int(stream["start_pts"])
    stream_duration_us = seconds_to_us(stream["duration"])
    format_duration_us = seconds_to_us(format_payload["duration"])
    num_frames = int(stream["nb_frames"])
    if num_frames < 1:
        raise ValueError(f"Source has no indexed video frames: {source_path}")
    r_frame_rate = str(stream["r_frame_rate"])
    nominal_frame_duration_us = _fraction_frame_duration_us(r_frame_rate)
    source_rate = fractions.Fraction(r_frame_rate)
    time_base = fractions.Fraction(str(stream["time_base"]))
    frame_pts_step_fraction = fractions.Fraction(1, 1) / source_rate / time_base
    if frame_pts_step_fraction.denominator != 1:
        raise ValueError(f"Non-integral source PTS step for {source_path}")
    frame_pts_step = int(frame_pts_step_fraction)
    first_frame_time_numerator = first_frame_pts * time_base.numerator * MICROSECONDS
    first_frame_time_us = first_frame_time_numerator // time_base.denominator
    if abs(reported_first_frame_time_us - first_frame_time_us) > 1:
        raise ValueError(
            f"Stream start_time disagrees with raw start_pts for {source_path}"
        )
    nominal_last_frame_time_us = first_frame_time_us + round(
        (num_frames - 1) * MICROSECONDS / source_rate
    )
    reported_end_us = max(
        first_frame_time_us + stream_duration_us,
        first_frame_time_us + format_duration_us,
        nominal_last_frame_time_us + nominal_frame_duration_us,
    )
    tail_probe_start_us = max(
        first_frame_time_us,
        reported_end_us - tail_probe_window_us,
    )
    tail = run_ffprobe_json(
        ffprobe_bin,
        [
            "-read_intervals",
            f"{us_to_seconds(tail_probe_start_us):.6f}%",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts,duration,pts_time,duration_time",
            "-of",
            "json",
        ],
        source_path,
    )
    packets = [
        packet
        for packet in (tail.get("packets") or [])
        if (
            packet.get("pts") not in (None, "N/A")
            and packet.get("pts_time") not in (None, "N/A")
        )
    ]
    if not packets:
        raise ValueError(f"Tail packet probe returned no timestamps: {source_path}")
    full_probe = run_ffprobe_json(
        ffprobe_bin,
        [
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts",
            "-of",
            "json",
        ],
        source_path,
    )
    full_pts = sorted(
        int(packet["pts"])
        for packet in (full_probe.get("packets") or [])
        if packet.get("pts") not in (None, "N/A")
    )
    if len(full_pts) != num_frames:
        raise ValueError(
            f"Full packet PTS count mismatch for {source_path}: "
            f"expected {num_frames}, got {len(full_pts)}"
        )
    for index, actual_pts in enumerate(full_pts):
        expected_pts = first_frame_pts + index * frame_pts_step
        if actual_pts != expected_pts:
            raise ValueError(
                f"Non-affine interior source PTS for {source_path} at frame {index}: "
                f"expected {expected_pts}, got {actual_pts}"
            )
    full_pts_sha256 = sha256_text(",".join(str(pts) for pts in full_pts))
    last_packet = max(
        packets,
        key=lambda packet: int(packet["pts"]),
    )
    last_frame_pts = int(last_packet["pts"])
    expected_last_frame_pts = first_frame_pts + (num_frames - 1) * frame_pts_step
    if last_frame_pts != expected_last_frame_pts:
        raise ValueError(
            f"Non-affine source PTS endpoint for {source_path}: "
            f"expected {expected_last_frame_pts}, got {last_frame_pts}"
        )
    duration_value = last_packet.get("duration")
    last_frame_duration_pts = (
        int(duration_value) if duration_value not in (None, "N/A") else frame_pts_step
    )
    if last_frame_duration_pts <= 0:
        raise ValueError(f"Invalid final packet duration for {source_path}")
    last_frame_time_numerator = last_frame_pts * time_base.numerator * MICROSECONDS
    last_frame_time_us = last_frame_time_numerator // time_base.denominator
    reported_last_frame_time_us = seconds_to_us(last_packet["pts_time"])
    if abs(reported_last_frame_time_us - last_frame_time_us) > 1:
        raise ValueError(f"Packet pts_time disagrees with raw pts for {source_path}")
    last_frame_duration_us = ceil_div(
        last_frame_duration_pts * time_base.numerator * MICROSECONDS,
        time_base.denominator,
    )
    if last_frame_time_us < first_frame_time_us:
        raise ValueError(f"Invalid source timestamp range: {source_path}")
    stat = source_path.stat()
    return SourceTiming(
        source_video_id=source_video_id,
        source_video_path=source_path,
        first_frame_pts=first_frame_pts,
        last_frame_pts=last_frame_pts,
        last_frame_duration_pts=last_frame_duration_pts,
        first_frame_time_us=first_frame_time_us,
        last_frame_time_us=last_frame_time_us,
        last_frame_duration_us=last_frame_duration_us,
        stream_duration_us=stream_duration_us,
        format_duration_us=format_duration_us,
        num_frames=num_frames,
        r_frame_rate=r_frame_rate,
        avg_frame_rate=str(stream["avg_frame_rate"]),
        codec_name=str(stream["codec_name"]),
        width=int(stream["width"]),
        height=int(stream["height"]),
        time_base=str(stream["time_base"]),
        nominal_last_frame_time_us=nominal_last_frame_time_us,
        tail_probe_start_us=tail_probe_start_us,
        tail_packet_count=len(packets),
        file_size_bytes=stat.st_size,
        file_mtime_ns=stat.st_mtime_ns,
        full_packet_count=len(full_pts),
        full_pts_sha256=full_pts_sha256,
    )


def probe_source_timings(
    source_specs: Iterable[Any],
    *,
    ffprobe_bin_value: str,
    tail_probe_window_s: float,
) -> tuple[dict[str, SourceTiming], list[dict[str, Any]], dict[str, Any]]:
    ffprobe_bin = resolve_executable(ffprobe_bin_value)
    sources: dict[str, Path] = {}
    for source_spec in source_specs:
        source_id = str(source_spec.source_video_id)
        source_path = Path(source_spec.source_video_path).resolve()
        previous = sources.setdefault(source_id, source_path)
        if previous != source_path:
            raise ValueError(f"Conflicting paths for source video {source_id}")
    timings = {
        source_id: probe_source_timing(
            source_id,
            source_path,
            ffprobe_bin=ffprobe_bin,
            tail_probe_window_us=seconds_to_us(tail_probe_window_s),
        )
        for source_id, source_path in sorted(sources.items())
    }
    rows = [timing.payload() for timing in timings.values()]
    version = subprocess.run(
        [str(ffprobe_bin), "-version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()[0]
    return (
        timings,
        rows,
        {
            "ffprobe_path": str(ffprobe_bin),
            "ffprobe_sha256": sha256_file(ffprobe_bin),
            "ffprobe_version": version,
            "tail_probe_window_s": tail_probe_window_s,
            "source_videos_probed": len(timings),
            "full_packet_pts_verified": sum(
                timing.full_packet_count for timing in timings.values()
            ),
            "full_pts_affine_verified": True,
        },
    )


def source_dependency_manifest(
    source_planner: ModuleType,
    finebio_root: Path,
) -> list[dict[str, Any]]:
    shared_preparer = Path(source_planner.SHARED_PREPARER).resolve()
    if not shared_preparer.is_file():
        raise FileNotFoundError(shared_preparer)
    protocol_root = finebio_root / "standardized" / "protocols_rich"
    protocol_paths = sorted(protocol_root.glob("*.json"))
    if not protocol_paths:
        raise FileNotFoundError(f"No protocol inputs under {protocol_root}")
    rows = [
        {
            "kind": "shared_source_preparer",
            "path": str(shared_preparer),
            "sha256": sha256_file(shared_preparer),
            "size_bytes": shared_preparer.stat().st_size,
        }
    ]
    rows.extend(
        {
            "kind": "finebio_protocol_rich_json",
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for path in protocol_paths
    )
    return rows


def round_down_frame_count(
    available_frames: int,
    divisor: int = 4,
    remainder: int = 1,
) -> int:
    if available_frames < remainder:
        return 0
    return available_frames - ((available_frames - remainder) % divisor)


def floor_valid_frames_for_support(
    support_us: int,
    policy: FramePolicy,
) -> int:
    """Largest valid frame count whose last sample fits inside support_us."""
    if support_us < 0:
        return 0
    denominator = MICROSECONDS * policy.divisor
    groups = (support_us * policy.fps) // denominator
    return policy.remainder + policy.divisor * groups


def ceil_valid_frames_for_support(
    support_us: int,
    policy: FramePolicy,
) -> int:
    """Smallest valid frame count whose last sample reaches support_us."""
    if support_us <= 0:
        return policy.remainder
    denominator = MICROSECONDS * policy.divisor
    numerator = support_us * policy.fps
    groups = (numerator + denominator - 1) // denominator
    return policy.remainder + policy.divisor * groups


def frame_support_us(num_frames: int, policy: FramePolicy) -> int:
    if num_frames < 1 or (num_frames - policy.remainder) % policy.divisor:
        raise ValueError(f"Invalid frame count: {num_frames}")
    return (num_frames - 1) * policy.frame_interval_us


def _component_start_us(component: Any) -> int:
    return seconds_to_us(component.start_s)


def _component_end_us(component: Any) -> int:
    return seconds_to_us(component.end_s)


def candidate_for(
    components: tuple[Any, ...] | list[Any],
    start_index: int,
    end_index: int,
    range_start_us: int,
    range_end_us: int,
    policy: FramePolicy,
    excluded_action_intervals: tuple[ActionInterval, ...] = (),
    *,
    obstacle_index: ActionObstacleIndex | None = None,
    source_timing: SourceTiming,
) -> Candidate | None:
    """Fit one contiguous component group into a real 4n+1 source window."""
    action_start_us = _component_start_us(components[start_index])
    action_end_us = _component_end_us(components[end_index])
    action_span_us = action_end_us - action_start_us
    if action_span_us <= 0:
        raise ValueError("Candidate action span must be positive")
    gaps_us = [
        _component_start_us(components[index + 1])
        - _component_end_us(components[index])
        for index in range(start_index, end_index)
    ]
    if any(gap > policy.max_merge_gap_us for gap in gaps_us):
        return None
    available_start_us = (
        range_start_us
        if start_index == 0
        else _component_end_us(components[start_index - 1])
    )
    available_end_us = (
        range_end_us
        if end_index == len(components) - 1
        else source_timing.latest_ceiling_sample_before_us(
            _component_start_us(components[end_index + 1])
        )
    )
    if obstacle_index is None:
        obstacle_index = ActionObstacleIndex.from_intervals(excluded_action_intervals)
    if obstacle_index.overlaps(action_start_us, action_end_us):
        return None
    previous_end_us = obstacle_index.latest_end_at_or_before(action_start_us)
    if previous_end_us is not None:
        available_start_us = max(available_start_us, previous_end_us)
    next_start_us = obstacle_index.earliest_start_at_or_after(action_end_us)
    if next_start_us is not None:
        available_end_us = min(
            available_end_us,
            source_timing.latest_ceiling_sample_before_us(next_start_us),
        )
    if available_start_us > action_start_us or available_end_us < action_end_us:
        return None
    available_support_us = available_end_us - available_start_us
    min_needed = max(
        policy.min_frames,
        ceil_valid_frames_for_support(action_span_us, policy),
    )
    max_available = min(
        policy.max_frames,
        floor_valid_frames_for_support(available_support_us, policy),
    )
    if min_needed > max_available:
        return None

    num_frames = min(max(policy.target_frames, min_needed), max_available)
    support_us = frame_support_us(num_frames, policy)
    desired_start_us = action_start_us - (support_us - action_span_us) // 2
    latest_start_us = available_end_us - support_us
    start_us = min(
        max(desired_start_us, available_start_us),
        latest_start_us,
    )
    last_frame_us = start_us + support_us
    if start_us > action_start_us or last_frame_us < action_end_us:
        raise AssertionError("Candidate placement cuts an atomic action")
    if start_us < available_start_us or last_frame_us > available_end_us:
        raise AssertionError("Candidate placement exceeds its real-source bounds")

    return Candidate(
        start_index=start_index,
        end_index=end_index,
        start_us=start_us,
        last_frame_us=last_frame_us,
        num_frames=num_frames,
        long_gap_count=sum(gap > policy.nearby_gap_us for gap in gaps_us),
        max_internal_gap_us=max(gaps_us, default=0),
        action_start_us=action_start_us,
        action_end_us=action_end_us,
        available_start_us=available_start_us,
        available_end_us=available_end_us,
    )


def enumerate_candidates(
    components: tuple[Any, ...] | list[Any],
    range_start_us: int,
    range_end_us: int,
    policy: FramePolicy,
    excluded_action_intervals: tuple[ActionInterval, ...] = (),
    *,
    source_timing: SourceTiming,
) -> dict[tuple[int, int], Candidate]:
    candidates: dict[tuple[int, int], Candidate] = {}
    obstacle_index = ActionObstacleIndex.from_intervals(excluded_action_intervals)
    for start_index in range(len(components)):
        for end_index in range(start_index, len(components)):
            candidate = candidate_for(
                components,
                start_index,
                end_index,
                range_start_us,
                range_end_us,
                policy,
                excluded_action_intervals,
                source_timing=source_timing,
                obstacle_index=obstacle_index,
            )
            if candidate is not None:
                candidates[(start_index, end_index)] = candidate
            if _component_end_us(components[end_index]) - _component_start_us(
                components[start_index]
            ) > frame_support_us(policy.max_frames, policy):
                break
    return candidates


def partition_with_rejection(
    components: tuple[Any, ...] | list[Any],
    range_start_us: int,
    range_end_us: int,
    policy: FramePolicy,
    excluded_action_intervals: tuple[ActionInterval, ...] = (),
    *,
    source_timing: SourceTiming,
) -> tuple[list[Candidate], list[int], dict[tuple[int, int], Candidate]]:
    """Maximize retained actions, then prefer nearby approximately-10s groups."""
    candidates = enumerate_candidates(
        components,
        range_start_us,
        range_end_us,
        policy,
        excluded_action_intervals,
        source_timing=source_timing,
    )
    count = len(components)
    # score = rejected actions, rejected components, groups crossing long gaps,
    # long gaps crossed, target-frame error, clip count, deterministic trace.
    initial_score = (0, 0, 0, 0, 0, 0, ())
    dp: list[tuple[tuple[Any, ...], tuple[Candidate, ...], tuple[int, ...]] | None] = [
        None
    ] * (count + 1)
    dp[0] = (initial_score, (), ())
    for start_index in range(count):
        current = dp[start_index]
        if current is None:
            continue
        score, groups, rejected = current

        rejected_actions = len(components[start_index].actions)
        rejection_score = (
            score[0] + rejected_actions,
            score[1] + 1,
            score[2],
            score[3],
            score[4],
            score[5],
            score[6] + (("r", start_index),),
        )
        rejected_item = (
            rejection_score,
            groups,
            rejected + (start_index,),
        )
        existing = dp[start_index + 1]
        if existing is None or rejection_score < existing[0]:
            dp[start_index + 1] = rejected_item

        for end_index in range(start_index, count):
            candidate = candidates.get((start_index, end_index))
            if candidate is None:
                continue
            group_score = (
                score[0],
                score[1],
                score[2] + int(candidate.long_gap_count > 0),
                score[3] + candidate.long_gap_count,
                score[4] + (candidate.num_frames - policy.target_frames) ** 2,
                score[5] + 1,
                score[6] + (("g", end_index + 1),),
            )
            item = (
                group_score,
                groups + (candidate,),
                rejected,
            )
            existing = dp[end_index + 1]
            if existing is None or group_score < existing[0]:
                dp[end_index + 1] = item
    if dp[count] is None:
        raise AssertionError("Dynamic program did not reach the final component")
    _, groups, rejected = dp[count]
    return list(groups), list(rejected), candidates


def load_source_planner(path: Path) -> ModuleType:
    if not path.is_file():
        raise FileNotFoundError(path)
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(
        "_finebio_step2_source_planner",
        path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import source planner: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    required = (
        "SHARED_PREPARER",
        "load_shared_preparer",
        "load_atomic_database",
        "frozen_groups",
        "actions_intersecting",
        "build_overlap_components",
        "split_for_video",
        "atomic_timeline_text",
        "compact_atomic_timeline_text",
        "reconcile_step_goal",
        "hierarchical_prompt",
    )
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise AttributeError(f"Source planner is missing helpers: {missing}")
    return module


def action_payload(action: Any, clip_start_us: int) -> dict[str, Any]:
    payload = dataclasses.asdict(action)
    action_start_us = seconds_to_us(action.start_s)
    action_end_us = seconds_to_us(action.end_s)
    payload["relative_start_s"] = us_to_seconds(action_start_us - clip_start_us)
    payload["relative_end_s"] = us_to_seconds(action_end_us - clip_start_us)
    return payload


def component_payload(component: Any) -> dict[str, Any]:
    return {
        "component_id": str(component.component_id),
        "start_s": us_to_seconds(_component_start_us(component)),
        "end_s": us_to_seconds(_component_end_us(component)),
        "atomic_annotation_ids": [
            str(action.annotation_id) for action in component.actions
        ],
    }


def frame_policy_fingerprint(policy: FramePolicy) -> str:
    return sha256_text(canonical_json(dataclasses.asdict(policy)))


def stable_clip_id(
    source_video_id: str,
    step_id: str,
    phase_index: int,
    candidate: Candidate,
    action_ids: list[str],
    policy_fingerprint: str,
) -> str:
    identity = "|".join(
        (
            POLICY_VERSION,
            policy_fingerprint,
            source_video_id,
            step_id,
            str(phase_index),
            str(candidate.start_us),
            str(candidate.last_frame_us),
            str(candidate.num_frames),
            *action_ids,
        )
    )
    digest = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:12]
    safe_step = re.sub(r"[^A-Za-z0-9]+", "-", step_id).strip("-") or "step"
    return f"finebio_{source_video_id}_{safe_step}_{phase_index:03d}_wanstep2_{digest}"


def collect_step_inputs(
    source_planner: ModuleType,
    *,
    finebio_root: Path,
    annotation_json: Path,
    split_root: Path,
    ffprobe_bin: str,
    tail_probe_window_s: float,
) -> tuple[
    list[StepInput],
    list[dict[str, Any]],
    dict[str, Any],
    list[dict[str, Any]],
    set[str],
]:
    for path in (
        finebio_root,
        annotation_json,
        split_root / "train.jsonl",
        split_root / "test.jsonl",
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    source_specs = source_planner.load_shared_preparer().finebio_specs(finebio_root)
    source_timings, timing_rows, timing_probe = probe_source_timings(
        source_specs,
        ffprobe_bin_value=ffprobe_bin,
        tail_probe_window_s=tail_probe_window_s,
    )
    database = source_planner.load_atomic_database(annotation_json)
    split_groups = source_planner.frozen_groups(split_root)
    all_source_action_ids = {
        str(action.annotation_id)
        for video_actions in database.values()
        for action in video_actions
    }
    totals_by_protocol = collections.Counter(
        spec.source_protocol_id for spec in source_specs
    )

    steps: list[StepInput] = []
    rejected: list[dict[str, Any]] = []
    source_counts: collections.Counter[str] = collections.Counter()
    scheduled_action_ids: set[str] = set()
    source_video_splits: dict[str, str] = {}
    for source_spec in source_specs:
        source_video_id = str(source_spec.source_video_id)
        split = source_planner.split_for_video(source_video_id, split_groups)
        source_video_splits[source_video_id] = split
        source_timing = source_timings[source_video_id]
        video_actions = database.get(source_spec.source_video_id)
        if video_actions is None:
            source_counts["missing_atomic_video_specs"] += 1
            rejected.append(
                {
                    "kind": "missing_atomic_video",
                    "source_video_id": source_spec.source_video_id,
                    "step_id": source_spec.step_id,
                    "split": split,
                }
            )
            continue
        intersecting = source_planner.actions_intersecting(
            video_actions,
            source_spec.start_s,
            source_spec.end_s,
        )
        scheduled_action_ids.update(
            str(action.annotation_id) for action in intersecting
        )
        if (
            source_spec.duration_s
            < source_planner.MIN_STEP_DURATION_S - source_planner.EPSILON
        ):
            source_counts["step_shorter_than_5s_steps"] += 1
            rejected.append(
                {
                    "kind": "step_shorter_than_5s",
                    "source_video_id": source_spec.source_video_id,
                    "source_protocol_id": source_spec.source_protocol_id,
                    "step_id": source_spec.step_id,
                    "step_order": source_spec.step_order,
                    "step_start_s": source_spec.start_s,
                    "step_end_s": source_spec.end_s,
                    "split": split,
                    "atomic_annotation_ids": [
                        action.annotation_id for action in intersecting
                    ],
                }
            )
            continue
        components = source_planner.build_overlap_components(
            intersecting,
            video_id=source_spec.source_video_id,
            step_id=source_spec.step_id,
        )
        cross_components = [
            component
            for component in components
            if (
                component.start_s < source_spec.start_s - source_planner.EPSILON
                or component.end_s > source_spec.end_s + source_planner.EPSILON
            )
        ]
        outside_media_components = [
            component
            for component in components
            if (
                _component_start_us(component) < source_timing.first_frame_time_us
                or _component_end_us(component)
                > source_timing.last_frame_sample_bound_us
            )
        ]
        range_start_us = max(
            seconds_to_us(source_spec.start_s),
            source_timing.first_frame_time_us,
        )
        range_end_us = min(
            seconds_to_us(source_spec.end_s),
            source_timing.last_frame_sample_bound_us,
        )
        usable_sample_bound_components = [
            component
            for component in components
            if (
                component not in cross_components
                and component not in outside_media_components
                and (
                    _component_start_us(component) < range_start_us
                    or _component_end_us(component) > range_end_us
                )
            )
        ]
        for component in cross_components:
            source_counts["cross_step_components"] += 1
            rejected.append(
                {
                    "kind": "cross_step_component",
                    "source_video_id": source_spec.source_video_id,
                    "source_protocol_id": source_spec.source_protocol_id,
                    "step_id": source_spec.step_id,
                    "split": split,
                    "component": component_payload(component),
                }
            )
        for component in outside_media_components:
            source_counts["components_outside_source_media"] += 1
            rejected.append(
                {
                    "kind": "component_outside_source_media",
                    "source_video_id": source_spec.source_video_id,
                    "source_protocol_id": source_spec.source_protocol_id,
                    "step_id": source_spec.step_id,
                    "split": split,
                    "source_first_frame_time_s": us_to_seconds(
                        source_timing.first_frame_time_us
                    ),
                    "source_last_frame_time_s": us_to_seconds(
                        source_timing.last_frame_sample_bound_us
                    ),
                    "component": component_payload(component),
                }
            )
        for component in usable_sample_bound_components:
            source_counts["components_outside_usable_step_sample_bound"] += 1
            rejected.append(
                {
                    "kind": "component_outside_usable_step_sample_bound",
                    "source_video_id": source_spec.source_video_id,
                    "source_protocol_id": source_spec.source_protocol_id,
                    "step_id": source_spec.step_id,
                    "split": split,
                    "usable_start_s": us_to_seconds(range_start_us),
                    "usable_end_s": us_to_seconds(range_end_us),
                    "component": component_payload(component),
                }
            )
        usable_components = tuple(
            component
            for component in components
            if (
                component not in cross_components
                and component not in outside_media_components
                and _component_start_us(component) >= range_start_us
                and _component_end_us(component) <= range_end_us
                and component not in usable_sample_bound_components
            )
        )
        if not usable_components or range_end_us <= range_start_us:
            source_counts["no_usable_component_steps"] += 1
            rejected.append(
                {
                    "kind": "no_usable_components",
                    "source_video_id": source_spec.source_video_id,
                    "source_protocol_id": source_spec.source_protocol_id,
                    "step_id": source_spec.step_id,
                    "split": split,
                    "atomic_annotation_ids": [
                        action.annotation_id for action in intersecting
                    ],
                }
            )
            continue
        usable_action_ids = {
            str(action.annotation_id)
            for component in usable_components
            for action in component.actions
        }
        excluded_action_intervals = tuple(
            sorted(
                (
                    ActionInterval(
                        annotation_id=str(action.annotation_id),
                        start_us=seconds_to_us(action.start_s),
                        end_us=seconds_to_us(action.end_s),
                    )
                    for action in video_actions
                    if str(action.annotation_id) not in usable_action_ids
                ),
                key=lambda interval: (
                    interval.start_us,
                    interval.end_us,
                    interval.annotation_id,
                ),
            )
        )
        steps.append(
            StepInput(
                source_spec=source_spec,
                components=usable_components,
                range_start_us=range_start_us,
                range_end_us=range_end_us,
                split=split,
                total_steps=totals_by_protocol[source_spec.source_protocol_id],
                source_timing=source_timing,
                source_components_rejected=bool(
                    cross_components
                    or outside_media_components
                    or usable_sample_bound_components
                ),
                source_actions=tuple(video_actions),
                excluded_action_intervals=excluded_action_intervals,
            )
        )
    for video_id, video_actions in sorted(database.items()):
        outside_actions = [
            action
            for action in video_actions
            if str(action.annotation_id) not in scheduled_action_ids
        ]
        if not outside_actions:
            continue
        source_counts["outside_protocol_step_actions"] += len(outside_actions)
        rejected.append(
            {
                "kind": "outside_protocol_steps",
                "source_video_id": video_id,
                "split": source_video_splits.get(video_id, "unassigned"),
                "atomic_annotation_ids": [
                    str(action.annotation_id) for action in outside_actions
                ],
            }
        )
    return (
        steps,
        rejected,
        {
            "source_specs": len(source_specs),
            "database_atomic_actions": len(all_source_action_ids),
            "source_filter_counts": dict(sorted(source_counts.items())),
            "source_timing_probe": timing_probe,
        },
        timing_rows,
        all_source_action_ids,
    )


def rejection_action_ids(row: dict[str, Any]) -> set[str]:
    action_ids = {
        str(annotation_id) for annotation_id in row.get("atomic_annotation_ids", [])
    }
    component = row.get("component") or {}
    action_ids.update(
        str(annotation_id)
        for annotation_id in component.get("atomic_annotation_ids", [])
    )
    return action_ids


def action_database_signature(
    actions: Iterable[Any],
) -> tuple[tuple[str, int, int], ...]:
    return tuple(
        sorted(
            (
                str(action.annotation_id),
                seconds_to_us(action.start_s),
                seconds_to_us(action.end_s),
            )
            for action in actions
        )
    )


def build_plan(
    source_planner: ModuleType,
    steps: list[StepInput],
    source_rejected: list[dict[str, Any]],
    policy: FramePolicy,
    all_source_action_ids: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rejected = list(source_rejected)
    retained_action_ids: set[str] = set()
    rejected_eligible_action_ids: set[str] = set()
    steps_with_rejection = 0
    fully_rejected_steps = 0
    policy_fingerprint = frame_policy_fingerprint(policy)
    source_actions_by_video: dict[str, tuple[Any, ...]] = {}
    source_timings_by_video: dict[str, SourceTiming] = {}
    source_action_signatures: dict[str, tuple[tuple[str, int, int], ...]] = {}
    for step in steps:
        source_video_id = str(step.source_spec.source_video_id)
        signature = action_database_signature(step.source_actions)
        prior_signature = source_action_signatures.get(source_video_id)
        if prior_signature is not None and prior_signature != signature:
            raise ValueError(
                f"Inconsistent action database for source {source_video_id}"
            )
        source_action_signatures[source_video_id] = signature
        source_actions_by_video[source_video_id] = step.source_actions
        prior_source_timing = source_timings_by_video.get(source_video_id)
        if (
            prior_source_timing is not None
            and prior_source_timing != step.source_timing
        ):
            raise ValueError(f"Inconsistent source timing for source {source_video_id}")
        source_timings_by_video[source_video_id] = step.source_timing

    for step in steps:
        groups, rejected_indices, candidates = partition_with_rejection(
            step.components,
            step.range_start_us,
            step.range_end_us,
            policy,
            step.excluded_action_intervals,
            source_timing=step.source_timing,
        )
        if rejected_indices:
            steps_with_rejection += 1
        if len(rejected_indices) == len(step.components):
            fully_rejected_steps += 1
        rejected_index_set = set(rejected_indices)
        retained_step_actions = [
            action
            for index, component in enumerate(step.components)
            if index not in rejected_index_set
            for action in component.actions
        ]
        reconciled_goal, conflict_flags = source_planner.reconcile_step_goal(
            step.source_spec.step_text,
            retained_step_actions,
        )

        candidate_coverage = {
            index: any(
                candidate.start_index <= index <= candidate.end_index
                for candidate in candidates.values()
            )
            for index in range(len(step.components))
        }
        for index in rejected_indices:
            component = step.components[index]
            action_ids = [str(action.annotation_id) for action in component.actions]
            rejected_eligible_action_ids.update(action_ids)
            rejected.append(
                {
                    "kind": (
                        "disjoint_partition_conflict"
                        if candidate_coverage[index]
                        else "no_action_safe_4n1_window"
                    ),
                    "source_video_id": step.source_spec.source_video_id,
                    "source_protocol_id": step.source_spec.source_protocol_id,
                    "step_id": step.source_spec.step_id,
                    "step_order": step.source_spec.step_order,
                    "split": step.split,
                    "usable_start_s": us_to_seconds(step.range_start_us),
                    "usable_end_s": us_to_seconds(step.range_end_us),
                    "component": component_payload(component),
                }
            )

        phase_count = len(groups)
        all_usable_retained = not rejected_indices
        for phase_index, candidate in enumerate(groups, start=1):
            members = step.components[candidate.start_index : candidate.end_index + 1]
            actions = sorted(
                (action for component in members for action in component.actions),
                key=lambda action: (
                    action.start_s,
                    action.end_s,
                    action.hand,
                    action.annotation_id,
                ),
            )
            action_ids = [str(action.annotation_id) for action in actions]
            if retained_action_ids.intersection(action_ids):
                raise ValueError("An atomic action would appear in multiple clips")
            retained_action_ids.update(action_ids)
            atomic_text = source_planner.atomic_timeline_text(members)
            if len(atomic_text.split()) > 90:
                atomic_text = source_planner.compact_atomic_timeline_text(members)
            completes_step = (
                not step.source_components_rejected
                and all_usable_retained
                and candidate.end_index == len(step.components) - 1
            )
            prompt = source_planner.hierarchical_prompt(
                atomic_text=atomic_text,
                step_goal=reconciled_goal,
                step_order=int(
                    step.source_spec.step_order or int(step.source_spec.step_id)
                ),
                total_steps=step.total_steps,
                phase_index=phase_index,
                phase_count=phase_count,
                protocol_title=step.source_spec.protocol_title,
                protocol_summary=step.source_spec.protocol_summary,
                completes_step=completes_step,
            )
            clip_id = stable_clip_id(
                step.source_spec.source_video_id,
                str(step.source_spec.step_id),
                phase_index,
                candidate,
                action_ids,
                policy_fingerprint,
            )
            relative_video = Path("videos/finebio") / f"{clip_id}.mp4"
            relative_image = Path("input_images/finebio") / f"{clip_id}.jpg"
            support_us = candidate.support_us
            container_duration_s = candidate.num_frames / policy.fps
            selected_source_indices = [
                step.source_timing.selected_source_frame_index(
                    candidate.start_us + output_index * policy.frame_interval_us
                )
                for output_index in range(candidate.num_frames)
            ]
            if (
                selected_source_indices[0] < 0
                or selected_source_indices[-1] >= step.source_timing.num_frames
            ):
                raise ValueError(f"{clip_id}: selected source frame is out of bounds")
            if any(
                right <= left
                for left, right in zip(
                    selected_source_indices,
                    selected_source_indices[1:],
                )
            ):
                raise ValueError(
                    f"{clip_id}: source frame selection would clone frames"
                )
            selected_first_index = selected_source_indices[0]
            selected_first_pts = step.source_timing.source_frame_pts(
                selected_first_index
            )
            selected_last_index = selected_source_indices[-1]
            selected_last_pts = step.source_timing.source_frame_pts(selected_last_index)
            selected_index_text = ",".join(
                str(index) for index in selected_source_indices
            )
            selected_indices_sha256 = sha256_text(selected_index_text)
            source_time_base = step.source_timing.time_base_fraction
            max_selection_drift_us = max(
                fractions.Fraction(
                    step.source_timing.source_frame_pts(source_index)
                    * source_time_base.numerator
                    * MICROSECONDS,
                    source_time_base.denominator,
                )
                - (candidate.start_us + output_index * policy.frame_interval_us)
                for output_index, source_index in enumerate(selected_source_indices)
            )
            source_read_end_us = step.source_timing.source_frame_end_ceil_us(
                selected_last_index
            )
            rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "policy_version": POLICY_VERSION,
                    "policy_fingerprint": policy_fingerprint,
                    "clip_id": clip_id,
                    "split": step.split,
                    "video": relative_video.as_posix(),
                    "input_image": relative_image.as_posix(),
                    "source_video_id": step.source_spec.source_video_id,
                    "source_video_path": str(
                        Path(step.source_spec.source_video_path).resolve()
                    ),
                    "source_protocol_id": step.source_spec.source_protocol_id,
                    "protocol_title": step.source_spec.protocol_title,
                    "protocol_summary": step.source_spec.protocol_summary,
                    "step_id": str(step.source_spec.step_id),
                    "step_order": int(step.source_spec.step_order),
                    "total_steps": int(step.total_steps),
                    "phase_index": phase_index,
                    "phase_count": phase_count,
                    "usable_start_s": us_to_seconds(step.range_start_us),
                    "usable_end_s": us_to_seconds(step.range_end_us),
                    "clip_start_s": us_to_seconds(candidate.start_us),
                    "last_frame_time_s": us_to_seconds(candidate.last_frame_us),
                    "source_read_end_s": us_to_seconds(source_read_end_us),
                    "source_read_reaches_media_end": selected_last_index
                    == step.source_timing.num_frames - 1,
                    "source_read_end_authority": "selected_raw_pts_plus_packet_duration",
                    "source_sample_selection": policy.source_sample_selection,
                    "source_time_base": step.source_timing.time_base,
                    "source_first_frame_pts": step.source_timing.first_frame_pts,
                    "source_last_frame_pts": step.source_timing.last_frame_pts,
                    "source_last_frame_duration_pts": step.source_timing.last_frame_duration_pts,
                    "source_frame_pts_step": step.source_timing.frame_pts_step,
                    "source_full_pts_sha256": step.source_timing.full_pts_sha256,
                    "source_first_selected_frame_index": selected_first_index,
                    "source_last_selected_frame_index": selected_last_index,
                    "source_first_selected_pts": selected_first_pts,
                    "source_last_selected_pts": selected_last_pts,
                    "source_first_selected_time_s": float(
                        fractions.Fraction(selected_first_pts) * source_time_base
                    ),
                    "source_last_selected_time_s": float(
                        fractions.Fraction(selected_last_pts) * source_time_base
                    ),
                    "source_selected_frame_indices_sha256": selected_indices_sha256,
                    "source_selection_max_drift_s": float(
                        max_selection_drift_us / MICROSECONDS
                    ),
                    "source_first_frame_time_s": us_to_seconds(
                        step.source_timing.first_frame_time_us
                    ),
                    "source_last_real_frame_time_s": us_to_seconds(
                        step.source_timing.last_frame_sample_bound_us
                    ),
                    "source_media_end_exclusive_s": us_to_seconds(
                        step.source_timing.media_end_exclusive_us
                    ),
                    "source_pts_model": "affine_cfr_raw_integer_pts",
                    "source_extraction_requirement": "select_exact_planned_raw_pts_not_fps_filter",
                    "semantic_sample_interval": "closed",
                    "atomic_annotation_interval": "half_open_[start,end)",
                    "excluded_next_action_boundary": "exclusive",
                    "temporal_support_s": us_to_seconds(support_us),
                    "container_duration_s": container_duration_s,
                    "action_start_s": us_to_seconds(candidate.action_start_us),
                    "action_end_s": us_to_seconds(candidate.action_end_us),
                    "left_context_s": us_to_seconds(
                        candidate.action_start_us - candidate.start_us
                    ),
                    "right_context_s": us_to_seconds(
                        candidate.last_frame_us - candidate.action_end_us
                    ),
                    "available_start_s": us_to_seconds(candidate.available_start_us),
                    "available_end_s": us_to_seconds(candidate.available_end_us),
                    "num_frames": candidate.num_frames,
                    "processed_fps": policy.fps,
                    "output_width": policy.width,
                    "output_height": policy.height,
                    "frame_divisor": policy.divisor,
                    "frame_remainder": policy.remainder,
                    "frame_bucket_action": "real_source_action_safe",
                    "temporal_padding": False,
                    "temporal_padding_frames": 0,
                    "crossed_gap_count_above_1s": candidate.long_gap_count,
                    "max_internal_gap_s": us_to_seconds(candidate.max_internal_gap_us),
                    "step_goal_original": step.source_spec.step_text,
                    "step_goal_reconciled": reconciled_goal,
                    "conflict_flags": conflict_flags,
                    "atomic_text": atomic_text,
                    "caption": prompt,
                    "caption_sha256": sha256_text(prompt),
                    "overlap_components": [
                        component_payload(component) for component in members
                    ],
                    "atomic_actions": [
                        action_payload(action, candidate.start_us) for action in actions
                    ],
                }
            )

    all_rejected_action_ids = set().union(
        *(rejection_action_ids(row) for row in rejected)
    )
    retained_rejected_overlap = retained_action_ids & all_rejected_action_ids
    if retained_rejected_overlap:
        raise ValueError(
            "Retained and rejected source actions overlap: "
            f"{sorted(retained_rejected_overlap)[:5]}"
        )
    accounted_action_ids = retained_action_ids | all_rejected_action_ids
    if accounted_action_ids != all_source_action_ids:
        missing = sorted(all_source_action_ids - accounted_action_ids)
        extra = sorted(accounted_action_ids - all_source_action_ids)
        raise ValueError(
            "Incomplete source action accounting; "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )
    rows.sort(
        key=lambda row: (
            row["split"],
            row["source_video_id"],
            row["step_order"],
            row["clip_start_s"],
            row["clip_id"],
        )
    )
    rejected.sort(
        key=lambda row: (
            str(row.get("kind", "")),
            str(row.get("source_video_id", "")),
            str(row.get("step_id", "")),
            canonical_json(row),
        )
    )
    validate_plan_rows(rows, policy, source_actions_by_video, source_timings_by_video)
    stats = plan_stats(
        rows,
        rejected,
        retained_action_ids=retained_action_ids,
        rejected_eligible_action_ids=rejected_eligible_action_ids,
        all_rejected_action_ids=all_rejected_action_ids,
        all_source_action_ids=all_source_action_ids,
        policy_fingerprint=policy_fingerprint,
        steps=len(steps),
        steps_with_rejection=steps_with_rejection,
        fully_rejected_steps=fully_rejected_steps,
    )
    return rows, rejected, stats


def sample_grid_intersects_half_open_interval(
    start_us: int,
    num_frames: int,
    frame_interval_us: int,
    interval_start_us: int,
    interval_end_us: int,
) -> bool:
    """Whether a fixed-rate sample grid hits [interval_start, interval_end)."""
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if frame_interval_us <= 0:
        raise ValueError("frame_interval_us must be positive")
    if interval_end_us <= interval_start_us:
        return False
    delta_us = interval_start_us - start_us
    first_index = max(
        0,
        -((-delta_us) // frame_interval_us),
    )
    if first_index >= num_frames:
        return False
    sample_time_us = start_us + first_index * frame_interval_us
    return sample_time_us < interval_end_us


def validate_plan_rows(
    rows: list[dict[str, Any]],
    policy: FramePolicy,
    source_actions_by_video: dict[str, tuple[Any, ...]],
    source_timings_by_video: dict[str, SourceTiming],
) -> None:
    clip_ids: set[str] = set()
    action_ids: set[str] = set()
    for row in rows:
        clip_id = str(row["clip_id"])
        if clip_id in clip_ids:
            raise ValueError(f"Duplicate clip ID: {clip_id}")
        clip_ids.add(clip_id)
        if int(row.get("schema_version", -1)) != SCHEMA_VERSION:
            raise ValueError(f"{clip_id}: schema version mismatch")
        if row.get("policy_version") != POLICY_VERSION:
            raise ValueError(f"{clip_id}: policy version mismatch")
        frames = int(row["num_frames"])
        if not policy.min_frames <= frames <= policy.max_frames:
            raise ValueError(f"{clip_id}: frame count outside policy")
        if (frames - policy.remainder) % policy.divisor:
            raise ValueError(f"{clip_id}: frame count is not 4n+1")
        support_s = (frames - 1) / policy.fps
        if abs(float(row["temporal_support_s"]) - support_s) > 1e-9:
            raise ValueError(f"{clip_id}: temporal support mismatch")
        clip_start_us = seconds_to_us(row["clip_start_s"])
        last_frame_us = seconds_to_us(row["last_frame_time_s"])
        expected_last_frame_us = clip_start_us + frame_support_us(
            frames,
            policy,
        )
        if last_frame_us != expected_last_frame_us:
            raise ValueError(f"{clip_id}: sample-grid endpoint mismatch")
        if row["policy_fingerprint"] != frame_policy_fingerprint(policy):
            raise ValueError(f"{clip_id}: policy fingerprint mismatch")
        if (
            float(row["last_frame_time_s"])
            > float(row["source_last_real_frame_time_s"]) + 1e-9
        ):
            raise ValueError(f"{clip_id}: final sample exceeds physical source")
        if (
            float(row["source_read_end_s"])
            > float(row["source_media_end_exclusive_s"]) + 1e-9
        ):
            raise ValueError(f"{clip_id}: source read exceeds physical media")
        if (
            float(row["max_internal_gap_s"])
            > us_to_seconds(policy.max_merge_gap_us) + 1e-9
        ):
            raise ValueError(f"{clip_id}: group exceeds hard merge-gap cap")
        listed_action_ids: set[str] = set()
        for action in row["atomic_actions"]:
            annotation_id = str(action["annotation_id"])
            if annotation_id in action_ids:
                raise ValueError(f"Duplicate retained action: {annotation_id}")
            action_ids.add(annotation_id)
            listed_action_ids.add(annotation_id)
            relative_start = float(action["relative_start_s"])
            relative_end = float(action["relative_end_s"])
            if (
                relative_start < -1e-9
                or relative_end < relative_start
                or relative_end > support_s + 1e-9
            ):
                raise ValueError(
                    f"{clip_id}: action {annotation_id} lies outside retained samples"
                )
        source_video_id = str(row["source_video_id"])
        if source_video_id not in source_actions_by_video:
            raise ValueError(
                f"{clip_id}: missing source action database for {source_video_id}"
            )
        if source_video_id not in source_timings_by_video:
            raise ValueError(f"{clip_id}: missing source timing for {source_video_id}")
        source_timing = source_timings_by_video[source_video_id]
        selected_source_indices = [
            source_timing.selected_source_frame_index(
                clip_start_us + output_index * policy.frame_interval_us
            )
            for output_index in range(frames)
        ]
        if (
            selected_source_indices[0] < 0
            or selected_source_indices[-1] >= source_timing.num_frames
        ):
            raise ValueError(f"{clip_id}: physical source selection is out of bounds")
        if any(
            right <= left
            for left, right in zip(
                selected_source_indices,
                selected_source_indices[1:],
            )
        ):
            raise ValueError(f"{clip_id}: physical source selection repeats frames")
        expected_provenance = {
            "source_video_path": str(source_timing.source_video_path.resolve()),
            "source_pts_model": "affine_cfr_raw_integer_pts",
            "source_extraction_requirement": "select_exact_planned_raw_pts_not_fps_filter",
            "source_read_end_authority": "selected_raw_pts_plus_packet_duration",
            "source_sample_selection": policy.source_sample_selection,
            "source_time_base": source_timing.time_base,
            "source_first_frame_pts": source_timing.first_frame_pts,
            "source_last_frame_pts": source_timing.last_frame_pts,
            "source_last_frame_duration_pts": source_timing.last_frame_duration_pts,
            "source_frame_pts_step": source_timing.frame_pts_step,
            "source_full_pts_sha256": source_timing.full_pts_sha256,
            "source_first_selected_frame_index": selected_source_indices[0],
            "source_last_selected_frame_index": selected_source_indices[-1],
            "source_first_selected_pts": source_timing.source_frame_pts(
                selected_source_indices[0]
            ),
            "source_last_selected_pts": source_timing.source_frame_pts(
                selected_source_indices[-1]
            ),
            "source_selected_frame_indices_sha256": sha256_text(
                ",".join(str(index) for index in selected_source_indices)
            ),
        }
        for field, expected in expected_provenance.items():
            if row.get(field) != expected:
                raise ValueError(f"{clip_id}: {field} provenance mismatch")
        source_time_base = source_timing.time_base_fraction
        expected_first_selected_time_s = float(
            fractions.Fraction(
                source_timing.source_frame_pts(selected_source_indices[0])
            )
            * source_time_base
        )
        expected_last_selected_time_s = float(
            fractions.Fraction(
                source_timing.source_frame_pts(selected_source_indices[-1])
            )
            * source_time_base
        )
        for field, expected in (
            ("source_first_selected_time_s", expected_first_selected_time_s),
            ("source_last_selected_time_s", expected_last_selected_time_s),
        ):
            if abs(float(row[field]) - expected) > 1e-12:
                raise ValueError(f"{clip_id}: {field} provenance mismatch")
        expected_max_drift_us = max(
            fractions.Fraction(
                source_timing.source_frame_pts(source_index)
                * source_time_base.numerator
                * MICROSECONDS,
                source_time_base.denominator,
            )
            - (clip_start_us + output_index * policy.frame_interval_us)
            for output_index, source_index in enumerate(selected_source_indices)
        )
        if (
            abs(
                float(row["source_selection_max_drift_s"])
                - float(expected_max_drift_us / MICROSECONDS)
            )
            > 1e-12
        ):
            raise ValueError(f"{clip_id}: source selection drift provenance mismatch")
        expected_source_read_end_us = source_timing.source_frame_end_ceil_us(
            selected_source_indices[-1]
        )
        if seconds_to_us(row["source_read_end_s"]) != expected_source_read_end_us:
            raise ValueError(f"{clip_id}: physical source read endpoint mismatch")
        expected_reaches_end = (
            selected_source_indices[-1] == source_timing.num_frames - 1
        )
        if bool(row["source_read_reaches_media_end"]) != expected_reaches_end:
            raise ValueError(f"{clip_id}: source read media-end provenance mismatch")
        source_actions = source_actions_by_video[source_video_id]
        database_action_ids = {str(action.annotation_id) for action in source_actions}
        unknown_action_ids = listed_action_ids - database_action_ids
        if unknown_action_ids:
            raise ValueError(
                f"{clip_id}: retained actions absent from source database: "
                f"{sorted(unknown_action_ids)}"
            )
        for source_action in source_actions:
            source_annotation_id = str(source_action.annotation_id)
            if source_annotation_id in listed_action_ids:
                continue
            source_action_start_us = seconds_to_us(source_action.start_s)
            source_action_end_us = seconds_to_us(source_action.end_s)
            if sample_grid_intersects_half_open_interval(
                clip_start_us,
                frames,
                policy.frame_interval_us,
                source_action_start_us,
                source_action_end_us,
            ):
                raise ValueError(
                    f"{clip_id}: sample grid hits unlisted source action "
                    f"{source_annotation_id}"
                )
            first_physical_index = (
                source_timing.first_source_frame_index_at_or_after_us(
                    source_action_start_us
                )
            )
            past_last_physical_index = (
                source_timing.first_source_frame_index_at_or_after_us(
                    source_action_end_us
                )
            )
            selected_position = bisect.bisect_left(
                selected_source_indices,
                first_physical_index,
            )
            if (
                selected_position < len(selected_source_indices)
                and selected_source_indices[selected_position]
                < past_last_physical_index
            ):
                raise ValueError(
                    f"{clip_id}: physical source PTS grid hits unlisted action "
                    f"{source_annotation_id}"
                )
        if row["temporal_padding"] or row["temporal_padding_frames"] != 0:
            raise ValueError(f"{clip_id}: temporal padding is forbidden")


def percentile(values: list[float | int], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def distribution(values: Iterable[float | int]) -> dict[str, float]:
    materialized = list(values)
    if not materialized:
        return {}
    return {
        "count": float(len(materialized)),
        "min": float(min(materialized)),
        "p10": percentile(materialized, 0.10),
        "p25": percentile(materialized, 0.25),
        "p50": percentile(materialized, 0.50),
        "mean": sum(float(value) for value in materialized) / len(materialized),
        "p75": percentile(materialized, 0.75),
        "p90": percentile(materialized, 0.90),
        "p95": percentile(materialized, 0.95),
        "p99": percentile(materialized, 0.99),
        "max": float(max(materialized)),
    }


def plan_stats(
    rows: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    *,
    retained_action_ids: set[str],
    rejected_eligible_action_ids: set[str],
    all_rejected_action_ids: set[str],
    all_source_action_ids: set[str],
    policy_fingerprint: str,
    steps: int,
    steps_with_rejection: int,
    fully_rejected_steps: int,
) -> dict[str, Any]:
    frame_counts = collections.Counter(int(row["num_frames"]) for row in rows)
    split_counts = collections.Counter(str(row["split"]) for row in rows)
    rejection_counts = collections.Counter(
        str(row.get("kind", "unknown")) for row in rejected
    )
    by_split: dict[str, Any] = {}
    split_names = sorted(
        {str(row["split"]) for row in rows}
        | {str(row.get("split", "unassigned")) for row in rejected}
    )
    for split in split_names:
        split_rows = [row for row in rows if str(row["split"]) == split]
        split_rejected = [
            row for row in rejected if str(row.get("split", "unassigned")) == split
        ]
        split_frames = collections.Counter(int(row["num_frames"]) for row in split_rows)
        split_retained_ids = {
            str(action["annotation_id"])
            for row in split_rows
            for action in row["atomic_actions"]
        }
        split_rejected_ids = set().union(
            *(rejection_action_ids(row) for row in split_rejected)
        )
        split_rejection_counts = collections.Counter(
            str(row.get("kind", "unknown")) for row in split_rejected
        )
        by_split[split] = {
            "clips": len(split_rows),
            "retained_atomic_actions": len(split_retained_ids),
            "rejected_atomic_actions": len(split_rejected_ids),
            "frame_buckets": {
                str(frames): count for frames, count in sorted(split_frames.items())
            },
            "num_frames": distribution(int(row["num_frames"]) for row in split_rows),
            "temporal_support_s": distribution(
                float(row["temporal_support_s"]) for row in split_rows
            ),
            "actions_per_clip": distribution(
                len(row["atomic_actions"]) for row in split_rows
            ),
            "multi_component_clips": sum(
                len(row["overlap_components"]) > 1 for row in split_rows
            ),
            "long_gap_clips": sum(
                int(row["crossed_gap_count_above_1s"]) > 0 for row in split_rows
            ),
            "rejection_records_by_kind": dict(sorted(split_rejection_counts.items())),
        }
    return {
        "policy_version": POLICY_VERSION,
        "policy_fingerprint": policy_fingerprint,
        "source_sample_selection": "first_source_pts_gte_nominal",
        "physical_source_samples": sum(int(row["num_frames"]) for row in rows),
        "physical_source_oob_samples": 0,
        "physical_source_duplicate_samples": 0,
        "physical_unlisted_action_hit_samples": 0,
        "temporal_clone_padding_frames": 0,
        "source_selection_max_drift_s": distribution(
            float(row["source_selection_max_drift_s"]) for row in rows
        ),
        "source_atomic_actions": len(all_source_action_ids),
        "retained_source_atomic_actions": len(retained_action_ids),
        "rejected_source_atomic_actions": len(all_rejected_action_ids),
        "source_action_retention_fraction": (
            len(retained_action_ids) / len(all_source_action_ids)
            if all_source_action_ids
            else 0.0
        ),
        "by_split": by_split,
        "clips": len(rows),
        "clips_by_split": dict(sorted(split_counts.items())),
        "steps_considered": steps,
        "steps_with_eligible_component_rejection": steps_with_rejection,
        "fully_rejected_eligible_steps": fully_rejected_steps,
        "retained_eligible_atomic_actions": len(retained_action_ids),
        "rejected_eligible_atomic_actions": len(rejected_eligible_action_ids),
        "frame_buckets": {
            str(frames): count for frames, count in sorted(frame_counts.items())
        },
        "num_frames": distribution(int(row["num_frames"]) for row in rows),
        "temporal_support_s": distribution(
            float(row["temporal_support_s"]) for row in rows
        ),
        "actions_per_clip": distribution(len(row["atomic_actions"]) for row in rows),
        "multi_component_clips": sum(
            len(row["overlap_components"]) > 1 for row in rows
        ),
        "long_gap_clips": sum(
            int(row["crossed_gap_count_above_1s"]) > 0 for row in rows
        ),
        "crossed_gaps_above_1s": sum(
            int(row["crossed_gap_count_above_1s"]) for row in rows
        ),
        "maximum_crossed_gap_s": max(
            (float(row["max_internal_gap_s"]) for row in rows),
            default=0.0,
        ),
        "rejection_records": len(rejected),
        "rejection_records_by_kind": dict(sorted(rejection_counts.items())),
    }


def output_guard(output_root: Path, source_paths: Iterable[Path]) -> None:
    resolved = output_root.resolve()
    forbidden = {
        Path("/").resolve(),
        Path("/workspace/yifu").resolve(),
        REPO_ROOT.resolve(),
        LEGACY_OUTPUT_ROOT.resolve(),
    }
    resolved_sources = {path.resolve() for path in source_paths}
    forbidden.update(resolved_sources)
    if resolved in forbidden:
        raise ValueError(f"Unsafe or immutable output root: {resolved}")
    for source in resolved_sources:
        if resolved.is_relative_to(source) or source.is_relative_to(resolved):
            raise ValueError(
                "Output root may not contain or be contained by a source path: "
                f"{resolved}, {source}"
            )
    if resolved.is_file():
        raise ValueError(f"Output root is a file: {resolved}")
    existing_plan = resolved / "PLAN.json"
    if resolved.exists() and not existing_plan.exists():
        try:
            next(resolved.iterdir())
        except StopIteration:
            pass
        else:
            raise ValueError(f"Refusing nonempty unrecognized output root: {resolved}")
    if existing_plan.exists():
        recorded = json.loads(existing_plan.read_text(encoding="utf-8"))
        if recorded.get("policy_version") != POLICY_VERSION:
            raise ValueError(
                f"Existing output policy differs at {resolved}; use a new root"
            )


def provenance_payload(
    *,
    args: argparse.Namespace,
    policy: FramePolicy,
    stats: dict[str, Any],
    plan_text: str,
    rejected_text: str,
    stats_text: str,
    timing_text: str,
    dependency_text: str,
) -> dict[str, Any]:
    split_hashes = {
        split: sha256_file(args.split_root / f"{split}.jsonl") for split in SPLITS
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "policy_version": POLICY_VERSION,
        "policy_fingerprint": frame_policy_fingerprint(policy),
        "planner": "FineBio complete atomic actions -> Wan2.2 no-padding",
        "media_extracted": False,
        "training_run": False,
        "source_planner": str(args.source_planner),
        "source_planner_sha256": sha256_file(args.source_planner),
        "finebio_root": str(args.finebio_root),
        "annotation_json": str(args.annotation_json),
        "annotation_json_sha256": sha256_file(args.annotation_json),
        "split_root": str(args.split_root),
        "split_manifest_sha256": split_hashes,
        "preparation_script_sha256": sha256_file(Path(__file__).resolve()),
        "frame_policy": dataclasses.asdict(policy),
        "temporal_support_definition": "(num_frames - 1) / fps",
        "semantic_sample_interval": "closed",
        "atomic_annotation_interval": "half_open_[start,end)",
        "excluded_next_action_boundary": "exclusive",
        "source_timing_authority": "full_packet_raw_integer_pts_affine_verified",
        "source_pts_model": "P_i=first_pts+i*frame_pts_step",
        "source_sample_selection": policy.source_sample_selection,
        "physical_source_bounds_enforced": True,
        "protocol_step_boundary_authority": "nominal_annotation_time",
        "physical_frame_after_nominal_step_end_allowed": True,
        "physical_step_end_overrun_limit": "less_than_one_source_frame_interval",
        "physical_step_end_overrun_requires_unlisted_action_purity": True,
        "physical_source_label_purity_enforced": True,
        "source_extraction_contract": "select_exact_planned_raw_pts",
        "generic_fps_filter_authorized": False,
        "bulk_media_extraction_authorized": False,
        "extraction_smoke_required": True,
        "temporal_padding": False,
        "partition_objective": [
            "minimize_rejected_atomic_actions",
            "minimize_rejected_components",
            "minimize_groups_crossing_gaps_above_1s",
            "minimize_total_gaps_above_1s",
            "minimize_squared_distance_from_target_frames",
            "minimize_clip_count",
            "deterministic_boundary_trace",
        ],
        "plan_jsonl_sha256": sha256_text(plan_text),
        "rejected_jsonl_sha256": sha256_text(rejected_text),
        "plan_stats_sha256": sha256_text(stats_text),
        "source_timing_jsonl_sha256": sha256_text(timing_text),
        "source_dependency_jsonl_sha256": sha256_text(dependency_text),
        "source_timing_manifest": "source_timing.jsonl",
        "source_dependency_manifest": "source_dependencies.jsonl",
        "stats": stats,
    }


def run_planner(
    args: argparse.Namespace,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    FramePolicy,
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    policy = FramePolicy(
        fps=args.fps,
        divisor=4,
        remainder=1,
        min_frames=args.min_frames,
        target_frames=args.target_frames,
        max_frames=args.max_frames,
        nearby_gap_us=seconds_to_us(args.nearby_gap_s),
        max_merge_gap_us=seconds_to_us(args.max_merge_gap_s),
        width=args.width,
        height=args.height,
    )
    policy.validate()
    source_planner = load_source_planner(args.source_planner)
    dependency_rows = source_dependency_manifest(
        source_planner,
        args.finebio_root,
    )
    (
        steps,
        source_rejected,
        source_stats,
        timing_rows,
        all_source_action_ids,
    ) = collect_step_inputs(
        source_planner,
        finebio_root=args.finebio_root,
        annotation_json=args.annotation_json,
        split_root=args.split_root,
        ffprobe_bin=args.ffprobe_bin,
        tail_probe_window_s=args.tail_probe_window_s,
    )
    rows, rejected, stats = build_plan(
        source_planner,
        steps,
        source_rejected,
        policy,
        all_source_action_ids,
    )
    stats["source"] = source_stats
    stats["source"]["dependency_manifest_rows"] = len(dependency_rows)
    return rows, rejected, stats, policy, timing_rows, dependency_rows


def action_audit(args: argparse.Namespace) -> None:
    rows, rejected, stats, _, _, _ = run_planner(args)
    print(pretty_json(stats), end="")
    print(
        f"Audit only: {len(rows):,} planned clips and "
        f"{len(rejected):,} rejection records; no files written.",
        file=sys.stderr,
    )


def action_plan(args: argparse.Namespace) -> None:
    output_guard(
        args.output_root,
        (
            args.source_planner,
            args.finebio_root,
            args.annotation_json,
            args.split_root,
        ),
    )
    rows, rejected, stats, policy, timing_rows, dependency_rows = run_planner(args)
    plan_content = jsonl_text(rows)
    rejected_content = jsonl_text(rejected)
    stats_content = pretty_json(stats)
    timing_content = jsonl_text(timing_rows)
    dependency_content = jsonl_text(dependency_rows)
    provenance = provenance_payload(
        args=args,
        policy=policy,
        stats=stats,
        plan_text=plan_content,
        rejected_text=rejected_content,
        stats_text=stats_content,
        timing_text=timing_content,
        dependency_text=dependency_content,
    )
    existing_plan = args.output_root / "PLAN.json"
    if existing_plan.exists():
        existing = json.loads(existing_plan.read_text(encoding="utf-8"))
        if existing.get("policy_fingerprint") != frame_policy_fingerprint(policy):
            raise ValueError(
                "Existing output uses a different frame policy; use a new root"
            )
    write_text_atomic(args.output_root / "plan.jsonl", plan_content)
    write_text_atomic(
        args.output_root / "rejected.jsonl",
        rejected_content,
    )
    write_text_atomic(args.output_root / "plan_stats.json", stats_content)
    write_text_atomic(
        args.output_root / "source_timing.jsonl",
        timing_content,
    )
    write_text_atomic(
        args.output_root / "source_dependencies.jsonl",
        dependency_content,
    )
    write_text_atomic(
        args.output_root / "PLAN.json",
        pretty_json(provenance),
    )
    print(
        f"Planned {len(rows):,} no-padding clips at {args.output_root}; "
        f"{stats['retained_source_atomic_actions']:,} source actions retained, "
        f"{stats['rejected_source_atomic_actions']:,} rejected or out of scope."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--action",
        choices=("audit", "plan"),
        default="audit",
    )
    parser.add_argument(
        "--source-planner",
        type=path_arg,
        default=DEFAULT_SOURCE_PLANNER,
    )
    parser.add_argument(
        "--finebio-root",
        type=path_arg,
        default=DEFAULT_FINEBIO_ROOT,
    )
    parser.add_argument(
        "--annotation-json",
        type=path_arg,
        default=DEFAULT_ANNOTATION_JSON,
    )
    parser.add_argument(
        "--split-root",
        type=path_arg,
        default=DEFAULT_SPLIT_ROOT,
    )
    parser.add_argument(
        "--output-root",
        type=path_arg,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--min-frames", type=int, default=81)
    parser.add_argument("--target-frames", type=int, default=161)
    parser.add_argument("--max-frames", type=int, default=337)
    parser.add_argument("--nearby-gap-s", type=float, default=1.0)
    parser.add_argument("--max-merge-gap-s", type=float, default=3.0)
    parser.add_argument("--ffprobe-bin", default="ffprobe")
    parser.add_argument("--tail-probe-window-s", type=float, default=20.0)
    args = parser.parse_args(argv)
    if args.nearby_gap_s < 0:
        parser.error("--nearby-gap-s must be nonnegative")
    if args.max_merge_gap_s < args.nearby_gap_s:
        parser.error(
            "--max-merge-gap-s must be greater than or equal to --nearby-gap-s"
        )
    if args.tail_probe_window_s <= 0:
        parser.error("--tail-probe-window-s must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    actions = {
        "audit": action_audit,
        "plan": action_plan,
    }
    actions[args.action](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
