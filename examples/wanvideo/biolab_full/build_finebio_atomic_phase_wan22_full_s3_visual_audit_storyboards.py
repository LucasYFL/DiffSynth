#!/usr/bin/env python3
"""Build native-pixel storyboards for the verified full-vs-LoRA comparison.

The input is the completed comparison's ``review_manifest.json``.  This tool
refuses to write unless the sibling ``report_verification.json`` certifies the
full six-arm report.  It makes one PNG for every condition/seed pair: six
model rows by five exact, uniformly spaced source-frame indices.

No source frame is resized.  A 512x384 frame is centered in an 832x480 black
cell, while the Step-2 832x480 frame passes through the pad operation unchanged.
Row and frame-index labels occupy separate pixels outside those cells.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import quote


REPO = Path(__file__).resolve().parents[3]
DEFAULT_EXPERIMENT_ROOT = (
    REPO / "outputs/finebio_atomic_phase_wan22_full_s3_vs_lora_curriculum_s3_"
    "native_eval_20260807"
)
DEFAULT_REVIEW_MANIFEST = DEFAULT_EXPERIMENT_ROOT / "review_manifest.json"
REPORT_NAME = "report_verification.json"
OUTPUT_DIRECTORY_NAME = "visual_audit_storyboards"
OUTPUT_MANIFEST_NAME = "storyboard_manifest.json"
OUTPUT_INDEX_NAME = "index.html"

TOOL_NAME = "finebio_full_s3_visual_audit_storyboards"
SCHEMA_VERSION = 1
TOOL_VERSION = 1
FPS = 16.0
EXPECTED_SAMPLES = 20
EXPECTED_SPLITS = {"train": 10, "test": 10}
SEED_OFFSETS = (0, 1, 2)
VARIANT_ORDER = (
    "r128_epoch1",
    "curriculum_s3_512",
    "full_s3_512",
    "step2_832",
    "r128_epoch2",
    "r256_latest",
)
VARIANT_PRESENTATION = {
    "r128_epoch1": {
        "label": "Legacy r128 e1",
        "detail": "512x384",
        "width": 512,
        "height": 384,
        "origin_key": "historical",
        "color": "0x315c40",
    },
    "curriculum_s3_512": {
        "label": "LoRA curriculum S3",
        "detail": "512x384",
        "width": 512,
        "height": 384,
        "origin_key": "curriculum_s3_512",
        "color": "0x235c71",
    },
    "full_s3_512": {
        "label": "Full-weight S3",
        "detail": "512x384",
        "width": 512,
        "height": 384,
        "origin_key": "full_s3_512",
        "color": "0x344d8f",
    },
    "step2_832": {
        "label": "Step-2 832",
        "detail": "832x480",
        "width": 832,
        "height": 480,
        "origin_key": "step2_832",
        "color": "0x7a3945",
    },
    "r128_epoch2": {
        "label": "Legacy r128 e2",
        "detail": "512x384",
        "width": 512,
        "height": 384,
        "origin_key": "historical",
        "color": "0x614378",
    },
    "r256_latest": {
        "label": "Legacy r256",
        "detail": "512x384",
        "width": 512,
        "height": 384,
        "origin_key": "historical",
        "color": "0x765425",
    },
}

FRAME_COLUMNS = 5
CELL_WIDTH = 832
CELL_HEIGHT = 480
LABEL_WIDTH = 256
HEADER_HEIGHT = 64
SHEET_WIDTH = LABEL_WIDTH + FRAME_COLUMNS * CELL_WIDTH
SHEET_HEIGHT = HEADER_HEIGHT + len(VARIANT_ORDER) * CELL_HEIGHT
EXPECTED_STORYBOARDS = EXPECTED_SAMPLES * len(SEED_OFFSETS)

COMPOSITION = {
    "variant_order": list(VARIANT_ORDER),
    "frame_columns": FRAME_COLUMNS,
    "cell": {"width": CELL_WIDTH, "height": CELL_HEIGHT},
    "row_label_width": LABEL_WIDTH,
    "frame_header_height": HEADER_HEIGHT,
    "sheet": {"width": SHEET_WIDTH, "height": SHEET_HEIGHT},
    "source_spatial_transform": "pad-only; never scale or crop",
    "legacy_padding": {"left": 160, "right": 160, "top": 48, "bottom": 48},
    "step2_832_padding": {"left": 0, "right": 0, "top": 0, "bottom": 0},
    "step2_intrinsic_black_pillars": "preserved inside the unchanged 832x480 frame",
    "frame_index_rule": "[0, q, 2q, 3q, 4q], where q=(num_frames-1)/4",
    "output": "lossless RGB24 PNG",
}


class ContractError(ValueError):
    """The comparison or an existing audit artifact violates the contract."""


def read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError as error:
        raise ContractError(f"Malformed JSON: {path}: {error}") from error


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_output_manifest(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(
        path,
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
    )


def exact_int(value: Any, description: str) -> int:
    if isinstance(value, bool):
        raise ContractError(f"{description} must be an integer, got bool")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ContractError(f"{description} must be an integer: {value!r}") from error
    if parsed != value:
        raise ContractError(f"{description} must be an exact integer: {value!r}")
    return parsed


def require_mapping(value: Any, description: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractError(f"{description} must be an object")
    return value


def require_sequence(value: Any, description: str) -> list[Any]:
    if not isinstance(value, list):
        raise ContractError(f"{description} must be an array")
    return value


def resolved_existing_file(value: Any, description: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{description} must be a non-empty path string")
    try:
        path = Path(value).expanduser().resolve(strict=True)
    except FileNotFoundError as error:
        raise ContractError(f"Missing {description}: {value}") from error
    if not path.is_file():
        raise ContractError(f"{description} is not a regular file: {path}")
    return path


def uniform_indices(frame_count: int) -> list[int]:
    if frame_count < FRAME_COLUMNS or (frame_count - 1) % (FRAME_COLUMNS - 1):
        raise ContractError(
            f"Frame count {frame_count} cannot provide five exactly uniform indices "
            "including first/last; expected 4n+1"
        )
    quarter = (frame_count - 1) // (FRAME_COLUMNS - 1)
    result = [column * quarter for column in range(FRAME_COLUMNS)]
    if result[0] != 0 or result[-1] != frame_count - 1 or len(set(result)) != 5:
        raise AssertionError(result)
    return result


def validate_report(report: dict[str, Any]) -> None:
    if report.get("complete") is not True or report.get("errors") != []:
        raise ContractError("report_verification.json does not certify completion")
    if exact_int(report.get("generated_mp4s_total"), "generated_mp4s_total") != 360:
        raise ContractError("Verified report must contain exactly 360 generated MP4s")
    if exact_int(report.get("ground_truth_mp4s"), "ground_truth_mp4s") != 20:
        raise ContractError("Verified report must contain exactly 20 ground-truth MP4s")
    if exact_int(report.get("conditioning_images"), "conditioning_images") != 20:
        raise ContractError(
            "Verified report must contain exactly 20 conditioning images"
        )

    counts = require_mapping(report.get("generated_videos"), "generated_videos")
    if set(counts) != set(VARIANT_ORDER):
        raise ContractError(
            "Verified generated-video arm set is not the frozen six-arm set"
        )
    for variant in VARIANT_ORDER:
        offsets = require_mapping(counts[variant], f"generated_videos.{variant}")
        if set(offsets) != {str(offset) for offset in SEED_OFFSETS}:
            raise ContractError(f"{variant}: verified seed-offset set is not 0,1,2")
        for offset in SEED_OFFSETS:
            if (
                exact_int(offsets[str(offset)], f"generated_videos.{variant}.{offset}")
                != EXPECTED_SAMPLES
            ):
                raise ContractError(f"{variant}/{offset}: verified count is not 20")

    samples = require_mapping(report.get("samples"), "report samples")
    if samples != EXPECTED_SPLITS:
        raise ContractError(f"Verified split counts drifted: {samples}")
    expected = require_mapping(
        report.get("expected_media_counts"), "expected_media_counts"
    )
    required_counts = {
        "generated_mp4s": 360,
        "ground_truth_mp4s": 20,
        "displayed_mp4s_total": 380,
    }
    for key, value in required_counts.items():
        if exact_int(expected.get(key), f"expected_media_counts.{key}") != value:
            raise ContractError(f"Expected media count drift in {key}")
    display = require_mapping(report.get("display"), "display verification")
    if (
        display.get("default") != "native_1_to_1"
        or display.get("media_copied_or_transcoded") is not False
        or display.get("direct_original_links") is not True
    ):
        raise ContractError("Verified report does not retain the native-media policy")


def validate_review_and_make_jobs(
    manifest_path: Path,
) -> tuple[Path, dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    manifest_path = manifest_path.expanduser().resolve(strict=True)
    if manifest_path.name != "review_manifest.json" or not manifest_path.is_file():
        raise ContractError("Input must be an existing review_manifest.json")
    experiment_root = manifest_path.parent.resolve()
    report_path = experiment_root / REPORT_NAME
    if not report_path.is_file():
        raise ContractError(f"Missing sibling verification report: {report_path}")
    review = require_mapping(read_json(manifest_path), "review manifest")
    report = require_mapping(read_json(report_path), "verification report")
    validate_report(report)

    declared_root = Path(str(review.get("experiment_root", ""))).expanduser().resolve()
    if declared_root != experiment_root:
        raise ContractError(
            f"Review experiment_root {declared_root} != manifest parent {experiment_root}"
        )
    if tuple(review.get("display_order", ())) != VARIANT_ORDER:
        raise ContractError("Review display_order is not the required six-row order")
    if tuple(review.get("seed_offsets", ())) != SEED_OFFSETS:
        raise ContractError("Review seed offsets are not exactly [0, 1, 2]")

    models = require_mapping(review.get("models"), "review models")
    if set(models) != set(VARIANT_ORDER):
        raise ContractError("Review model keys are not the required six-arm set")
    origins = require_mapping(review.get("artifact_origins"), "artifact_origins")
    expected_origin_keys = {
        spec["origin_key"] for spec in VARIANT_PRESENTATION.values()
    }
    if set(origins) != expected_origin_keys:
        raise ContractError(f"Artifact-origin keys drifted: {sorted(origins)}")
    origin_roots: dict[str, Path] = {}
    for key in expected_origin_keys:
        try:
            origin_roots[key] = (
                Path(str(origins[key])).expanduser().resolve(strict=True)
            )
        except FileNotFoundError as error:
            raise ContractError(
                f"Missing artifact origin {key}: {origins[key]}"
            ) from error
        if not origin_roots[key].is_dir():
            raise ContractError(
                f"Artifact origin is not a directory: {origin_roots[key]}"
            )
    if origin_roots["full_s3_512"] != experiment_root:
        raise ContractError("Full-weight artifact origin must be this experiment root")

    expected_model_origins = {
        "r128_epoch1": "historical",
        "curriculum_s3_512": "prior",
        "full_s3_512": "current",
        "step2_832": "step2",
        "r128_epoch2": "historical",
        "r256_latest": "historical",
    }
    for variant in VARIANT_ORDER:
        model = require_mapping(models[variant], f"models.{variant}")
        spec = VARIANT_PRESENTATION[variant]
        if (
            exact_int(model.get("width"), f"models.{variant}.width") != spec["width"]
            or exact_int(model.get("height"), f"models.{variant}.height")
            != spec["height"]
            or model.get("origin") != expected_model_origins[variant]
        ):
            raise ContractError(f"{variant}: model dimensions or origin drifted")

    generation = require_mapping(review.get("generation"), "review generation")
    sampler_contract = {
        "num_inference_steps": 40,
        "cfg_scale": 3.5,
        "switch_dit_boundary": 0.9,
        "sigma_shift": 5.0,
        "quality": 9,
        "save_fps": FPS,
    }
    for key, expected_value in sampler_contract.items():
        if generation.get(key) != expected_value:
            raise ContractError(f"Generation contract drift in {key}")
    review_counts = require_mapping(review.get("media_counts"), "review media_counts")
    for key, expected_value in {
        "generated_mp4s": 360,
        "ground_truth_mp4s": 20,
        "displayed_mp4s_total": 380,
    }.items():
        if (
            exact_int(review_counts.get(key), f"review media_counts.{key}")
            != expected_value
        ):
            raise ContractError(f"Review media count drift in {key}")

    rows = require_sequence(review.get("samples"), "review samples")
    if len(rows) != EXPECTED_SAMPLES:
        raise ContractError(f"Review must contain 20 samples, got {len(rows)}")
    clip_ids: set[str] = set()
    split_counts = {"train": 0, "test": 0}
    media_paths: set[Path] = set()
    jobs: list[dict[str, Any]] = []
    for sample_index, raw_row in enumerate(rows):
        row = require_mapping(raw_row, f"samples[{sample_index}]")
        clip_id = row.get("clip_id")
        if not isinstance(clip_id, str) or not clip_id or clip_id in clip_ids:
            raise ContractError(
                f"Invalid or duplicate clip_id at samples[{sample_index}]"
            )
        clip_ids.add(clip_id)
        split = row.get("split")
        if split not in split_counts:
            raise ContractError(f"{clip_id}: split must be train or test")
        split_counts[split] += 1
        frame_count = exact_int(row.get("num_frames"), f"{clip_id}.num_frames")
        frame_indices = uniform_indices(frame_count)
        videos = require_mapping(row.get("videos"), f"{clip_id}.videos")
        effective_seeds = require_mapping(
            row.get("effective_seeds"), f"{clip_id}.effective_seeds"
        )
        if set(videos) != {str(offset) for offset in SEED_OFFSETS}:
            raise ContractError(f"{clip_id}: video seed-offset keys drifted")
        if set(effective_seeds) != {str(offset) for offset in SEED_OFFSETS}:
            raise ContractError(f"{clip_id}: effective-seed keys drifted")
        for offset in SEED_OFFSETS:
            arm_paths = require_mapping(
                videos[str(offset)], f"{clip_id}.videos.{offset}"
            )
            if set(arm_paths) != set(VARIANT_ORDER):
                raise ContractError(
                    f"{clip_id}/{offset}: video arms are not the required six-arm set"
                )
            sources: list[dict[str, Any]] = []
            for variant in VARIANT_ORDER:
                video = resolved_existing_file(
                    arm_paths[variant], f"{clip_id}/{offset}/{variant} video"
                )
                spec = VARIANT_PRESENTATION[variant]
                expected_parent = (
                    origin_roots[str(spec["origin_key"])]
                    / variant
                    / f"seed_offset_{offset:02d}"
                ).resolve()
                if not video.is_relative_to(expected_parent):
                    raise ContractError(
                        f"{clip_id}/{offset}/{variant}: source origin drift: {video}"
                    )
                if video in media_paths:
                    raise ContractError(f"Generated video reused twice: {video}")
                media_paths.add(video)
                sources.append(
                    {
                        "variant": variant,
                        "path": str(video),
                        "expected": {
                            "codec": "h264",
                            "tag": "avc1",
                            "pix_fmt": "yuv420p",
                            "width": spec["width"],
                            "height": spec["height"],
                            "frames": frame_count,
                            "fps": FPS,
                        },
                    }
                )
            slug = re.sub(r"[^A-Za-z0-9._-]+", "-", clip_id).strip("-.")
            if not slug:
                slug = f"sample-{sample_index:02d}"
            jobs.append(
                {
                    "key": f"{sample_index:02d}:{clip_id}:seed_offset_{offset:02d}",
                    "sample_index": sample_index,
                    "split": split,
                    "clip_id": clip_id,
                    "seed_offset": offset,
                    "effective_seed": exact_int(
                        effective_seeds[str(offset)],
                        f"{clip_id}.effective_seeds.{offset}",
                    ),
                    "num_frames": frame_count,
                    "frame_indices": frame_indices,
                    "output_relative": (
                        f"{sample_index:02d}_{slug}__seed_offset_{offset:02d}.png"
                    ),
                    "sources": sources,
                }
            )
    if split_counts != EXPECTED_SPLITS:
        raise ContractError(f"Review split counts drifted: {split_counts}")
    if len(jobs) != EXPECTED_STORYBOARDS or len(media_paths) != 360:
        raise ContractError("Review did not resolve to 60 sheets and 360 unique videos")
    return experiment_root, review, report, jobs


def run_json_command(command: list[str], description: str) -> dict[str, Any]:
    result = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode:
        detail = result.stderr.strip()[-4000:]
        raise ContractError(f"{description} failed ({result.returncode}): {detail}")
    try:
        value = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ContractError(f"{description} returned malformed JSON") from error
    return require_mapping(value, description)


def probe_video(path: Path) -> dict[str, Any]:
    payload = run_json_command(
        [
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
        ],
        f"ffprobe {path}",
    )
    streams = payload.get("streams")
    if not isinstance(streams, list) or len(streams) != 1:
        raise ContractError(f"Expected exactly one video stream: {path}")
    stream = require_mapping(streams[0], f"stream in {path}")
    frame_value = stream.get("nb_read_frames") or stream.get("nb_frames")
    try:
        frame_count = int(frame_value)
        fps = float(Fraction(str(stream["r_frame_rate"])))
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ContractError(f"Incomplete video probe: {path}: {stream}") from error
    return {
        "codec": stream.get("codec_name"),
        "tag": stream.get("codec_tag_string"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "frames": frame_count,
        "fps": fps,
    }


def probe_png(path: Path) -> dict[str, Any]:
    payload = run_json_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        f"ffprobe PNG {path}",
    )
    streams = payload.get("streams")
    if not isinstance(streams, list) or len(streams) != 1:
        raise ContractError(f"Expected one PNG stream: {path}")
    stream = require_mapping(streams[0], f"PNG stream in {path}")
    return {
        "codec": stream.get("codec_name"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "frames": int(stream.get("nb_frames", 1)),
    }


def expected_png_probe() -> dict[str, Any]:
    return {
        "codec": "png",
        "pix_fmt": "rgb24",
        "width": SHEET_WIDTH,
        "height": SHEET_HEIGHT,
        "frames": 1,
    }


def audit_source(source: dict[str, Any]) -> dict[str, Any]:
    path = Path(source["path"])
    before = path.stat()
    probe = probe_video(path)
    digest = sha256_file(path)
    after = path.stat()
    before_identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    after_identity = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if before_identity != after_identity:
        raise ContractError(f"Source changed while it was being audited: {path}")
    expected = source["expected"]
    mismatches = {
        key: (probe.get(key), value)
        for key, value in expected.items()
        if (
            abs(float(probe.get(key, 0)) - float(value)) > 0.01
            if key == "fps"
            else probe.get(key) != value
        )
    }
    if mismatches:
        raise ContractError(f"Source probe mismatch {path}: {mismatches}")
    width = int(probe["width"])
    height = int(probe["height"])
    if width > CELL_WIDTH or height > CELL_HEIGHT:
        raise ContractError(f"Source is larger than the no-scale cell: {path}")
    horizontal = CELL_WIDTH - width
    vertical = CELL_HEIGHT - height
    if horizontal % 2 or vertical % 2:
        raise ContractError(f"Source cannot be centered with integral padding: {path}")
    return {
        "path": str(path),
        "sha256": digest,
        "device": after.st_dev,
        "inode": after.st_ino,
        "bytes": after.st_size,
        "mtime_ns": after.st_mtime_ns,
        "probe": probe,
        "pad": {
            "left": horizontal // 2,
            "right": horizontal // 2,
            "top": vertical // 2,
            "bottom": vertical // 2,
        },
    }


def audit_all_sources(jobs: list[dict[str, Any]], workers: int) -> None:
    sources = [source for job in jobs for source in job["sources"]]
    by_path = {source["path"]: source for source in sources}
    if len(by_path) != len(sources):
        raise ContractError("Source paths ceased to be unique before probing")
    audited: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(audit_source, source): path
            for path, source in by_path.items()
        }
        for future in concurrent.futures.as_completed(futures):
            path = futures[future]
            try:
                audited[path] = future.result()
            except Exception:
                for pending in futures:
                    pending.cancel()
                raise
    for job in jobs:
        job["sources"] = [
            {"variant": source["variant"], **audited[source["path"]]}
            for source in job["sources"]
        ]


def runtime_contract() -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        raise ContractError("Both ffmpeg and ffprobe must be available on PATH")
    version = subprocess.run(
        [ffmpeg, "-version"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if version.returncode or not version.stdout:
        raise ContractError("Unable to identify ffmpeg")
    filters = subprocess.run(
        [ffmpeg, "-hide_banner", "-filters"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if filters.returncode:
        raise ContractError("Unable to inspect ffmpeg filters")
    for required in ("drawtext", "hstack", "pad", "select", "tile", "vstack"):
        if re.search(rf"\b{required}\b", filters.stdout) is None:
            raise ContractError(f"ffmpeg lacks required filter: {required}")
    font_candidates = (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"),
    )
    font = next((path.resolve() for path in font_candidates if path.is_file()), None)
    if font is None:
        raise ContractError("No deterministic TrueType label font was found")
    return {
        "ffmpeg": str(Path(ffmpeg).resolve()),
        "ffprobe": str(Path(ffprobe).resolve()),
        "ffmpeg_version": version.stdout.splitlines()[0],
        "font": str(font),
        "font_sha256": sha256_file(font),
        "filter_complex_threads": 1,
        "encoder_threads": 1,
    }


def ff_filter_escape(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace(":", "\\:")
        .replace("%", "\\%")
        .replace(",", "\\,")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def label_filter(
    output_label: str,
    width: int,
    height: int,
    color: str,
    primary: str,
    secondary: str,
    font: Path,
) -> str:
    escaped_font = ff_filter_escape(str(font))
    escaped_primary = ff_filter_escape(primary)
    escaped_secondary = ff_filter_escape(secondary)
    return (
        f"color=c={color}:s={width}x{height}:r=1:d=1,format=pix_fmts=rgb24,"
        f"drawtext=fontfile='{escaped_font}':text='{escaped_primary}':"
        "fontcolor=white:fontsize=24:x=(w-text_w)/2:y=h/2-25,"
        f"drawtext=fontfile='{escaped_font}':text='{escaped_secondary}':"
        f"fontcolor=white@0.78:fontsize=16:x=(w-text_w)/2:y=h/2+8[{output_label}]"
    )


def make_filter_graph(job: dict[str, Any], font: Path) -> str:
    filters: list[str] = []
    selection = "+".join(
        f"eq(n\\,{frame_index})" for frame_index in job["frame_indices"]
    )
    row_labels: list[str] = []
    for input_index, variant in enumerate(VARIANT_ORDER):
        strip = f"strip{input_index}"
        filters.append(
            f"[{input_index}:v]select='{selection}',"
            f"pad=width={CELL_WIDTH}:height={CELL_HEIGHT}:"
            "x=(ow-iw)/2:y=(oh-ih)/2:color=black,"
            "format=pix_fmts=rgb24,"
            f"tile=layout={FRAME_COLUMNS}x1:nb_frames={FRAME_COLUMNS}:"
            f"margin=0:padding=0:color=black[{strip}]"
        )
        spec = VARIANT_PRESENTATION[variant]
        label = f"label{input_index}"
        filters.append(
            label_filter(
                label,
                LABEL_WIDTH,
                CELL_HEIGHT,
                str(spec["color"]),
                str(spec["label"]),
                str(spec["detail"]),
                font,
            )
        )
        row = f"row{input_index}"
        filters.append(f"[{label}][{strip}]hstack=inputs=2[{row}]")
        row_labels.append(f"[{row}]")

    header_labels: list[str] = []
    filters.append(
        label_filter(
            "headercorner",
            LABEL_WIDTH,
            HEADER_HEIGHT,
            "0x202623",
            "Frame index",
            "exact decoded n",
            font,
        )
    )
    header_labels.append("[headercorner]")
    for column, frame_index in enumerate(job["frame_indices"]):
        label = f"header{column}"
        filters.append(
            label_filter(
                label,
                CELL_WIDTH,
                HEADER_HEIGHT,
                "0x303835",
                f"n = {frame_index}",
                f"{frame_index / FPS:.3f} s",
                font,
            )
        )
        header_labels.append(f"[{label}]")
    filters.append("".join(header_labels) + "hstack=inputs=6[header]")
    filters.append("".join(row_labels) + f"vstack=inputs={len(VARIANT_ORDER)}[body]")
    filters.append("[header][body]vstack=inputs=2,format=pix_fmts=rgb24[sheet]")
    return ";".join(filters)


def render_storyboard(
    job: dict[str, Any], output_directory: Path, runtime: dict[str, Any]
) -> dict[str, Any]:
    destination = output_directory / job["output_relative"]
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.tmp.", suffix=".png", dir=output_directory
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    verify_source_snapshots(job)
    command = [
        runtime["ffmpeg"],
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-filter_complex_threads",
        "1",
    ]
    for source in job["sources"]:
        command.extend(["-i", source["path"]])
    command.extend(
        [
            "-filter_complex",
            make_filter_graph(job, Path(runtime["font"])),
            "-map",
            "[sheet]",
            "-frames:v",
            "1",
            "-an",
            "-c:v",
            "png",
            "-compression_level",
            "9",
            "-pred",
            "mixed",
            "-pix_fmt",
            "rgb24",
            "-threads",
            "1",
            "-f",
            "image2",
            str(temporary),
        ]
    )
    try:
        result = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(
                f"ffmpeg failed for {job['key']} ({result.returncode}): "
                f"{result.stderr.strip()[-4000:]}"
            )
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg produced no PNG for {job['key']}")
        verify_source_snapshots(job)
        probe = probe_png(temporary)
        if probe != expected_png_probe():
            raise RuntimeError(f"Unexpected PNG probe for {job['key']}: {probe}")
        digest = sha256_file(temporary)
        size = temporary.stat().st_size
        os.replace(temporary, destination)
        return {
            "path": str(destination.resolve()),
            "relative_path": job["output_relative"],
            "sha256": digest,
            "bytes": size,
            "probe": probe,
        }
    finally:
        temporary.unlink(missing_ok=True)


def verify_source_snapshots(job: dict[str, Any]) -> None:
    for source in job["sources"]:
        path = Path(source["path"])
        stat = path.stat()
        observed = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        expected = (
            source["device"],
            source["inode"],
            source["bytes"],
            source["mtime_ns"],
        )
        if observed != expected:
            raise ContractError(f"Source changed after preflight: {path}")


def job_fingerprint(job: dict[str, Any], run_fingerprint: str) -> str:
    return canonical_sha256(
        {
            "run_fingerprint": run_fingerprint,
            "key": job["key"],
            "sample_index": job["sample_index"],
            "split": job["split"],
            "clip_id": job["clip_id"],
            "seed_offset": job["seed_offset"],
            "effective_seed": job["effective_seed"],
            "num_frames": job["num_frames"],
            "frame_indices": job["frame_indices"],
            "output_relative": job["output_relative"],
            "sources": job["sources"],
        }
    )


def planned_entry(job: dict[str, Any], fingerprint: str) -> dict[str, Any]:
    return {
        "key": job["key"],
        "status": "pending",
        "job_fingerprint": fingerprint,
        "sample_index": job["sample_index"],
        "split": job["split"],
        "clip_id": job["clip_id"],
        "seed_offset": job["seed_offset"],
        "effective_seed": job["effective_seed"],
        "num_frames": job["num_frames"],
        "frame_indices": job["frame_indices"],
        "output_relative": job["output_relative"],
        "output": None,
        "sources": job["sources"],
    }


def validate_reusable_entry(
    entry: dict[str, Any], planned: dict[str, Any], output_directory: Path
) -> bool:
    if (
        entry.get("status") != "complete"
        or entry.get("job_fingerprint") != planned["job_fingerprint"]
        or entry.get("key") != planned["key"]
    ):
        return False
    output = entry.get("output")
    if not isinstance(output, dict):
        return False
    relative = output.get("relative_path")
    if (
        not isinstance(relative, str)
        or relative != planned["output_relative"]
        or Path(relative).name != relative
    ):
        return False
    destination = (output_directory / relative).resolve()
    if destination.parent != output_directory.resolve() or not destination.is_file():
        return False
    if output.get("path") != str(destination):
        return False
    if output.get("probe") != expected_png_probe():
        return False
    if probe_png(destination) != expected_png_probe():
        return False
    return sha256_file(destination) == output.get("sha256")


def make_output_manifest(
    manifest_path: Path,
    report_path: Path,
    experiment_root: Path,
    output_directory: Path,
    runtime: dict[str, Any],
    jobs: list[dict[str, Any]],
    existing: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], int]:
    input_contract = {
        "review_manifest": str(manifest_path),
        "review_manifest_sha256": sha256_file(manifest_path),
        "report_verification": str(report_path),
        "report_verification_sha256": sha256_file(report_path),
        "experiment_root": str(experiment_root),
    }
    script = Path(__file__).resolve()
    execution_contract = {
        "tool_version": TOOL_VERSION,
        "script": str(script),
        "script_sha256": sha256_file(script),
        "composition": COMPOSITION,
        "runtime": runtime,
    }
    run_fingerprint = canonical_sha256(
        {"input": input_contract, "execution": execution_contract}
    )
    if existing is not None:
        if (
            existing.get("schema_version") != SCHEMA_VERSION
            or existing.get("tool") != TOOL_NAME
            or existing.get("run_fingerprint") != run_fingerprint
        ):
            raise ContractError(
                "Existing storyboard directory belongs to a different input or "
                "execution contract; choose a fresh --output"
            )
        old_entries = require_sequence(existing.get("entries"), "existing entries")
        old_by_key = {
            str(require_mapping(entry, "existing entry").get("key")): entry
            for entry in old_entries
        }
        if len(old_by_key) != len(old_entries):
            raise ContractError("Existing storyboard manifest has duplicate keys")
    else:
        old_by_key = {}

    entries: list[dict[str, Any]] = []
    jobs_by_key: dict[str, dict[str, Any]] = {}
    reusable = 0
    for job in jobs:
        fingerprint = job_fingerprint(job, run_fingerprint)
        planned = planned_entry(job, fingerprint)
        old = old_by_key.get(job["key"])
        if old is not None and validate_reusable_entry(old, planned, output_directory):
            planned = old
            reusable += 1
        entries.append(planned)
        jobs_by_key[job["key"]] = job
    if set(old_by_key) - set(jobs_by_key):
        raise ContractError("Existing storyboard manifest has unexpected extra jobs")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "run_fingerprint": run_fingerprint,
        "status": "complete" if reusable == EXPECTED_STORYBOARDS else "in_progress",
        "input": input_contract,
        "execution": execution_contract,
        "expected_storyboards": EXPECTED_STORYBOARDS,
        "completed_storyboards": reusable,
        "index": existing.get("index") if existing else None,
        "entries": entries,
    }
    return payload, jobs_by_key, reusable


def relative_href(page: Path, target: Path) -> str:
    relative = os.path.relpath(target, page.parent).replace(os.sep, "/")
    return html.escape(quote(relative, safe="/:._-"), quote=True)


def write_index(
    output_directory: Path,
    payload: dict[str, Any],
    jobs_by_key: dict[str, dict[str, Any]],
) -> Path:
    page = output_directory / OUTPUT_INDEX_NAME
    entries = payload["entries"]
    if len(entries) != EXPECTED_STORYBOARDS or any(
        entry.get("status") != "complete" for entry in entries
    ):
        raise ContractError("Refusing to write an index for incomplete storyboards")
    sections: list[str] = []
    for split in ("train", "test"):
        cards: list[str] = []
        for entry in (item for item in entries if item["split"] == split):
            job = jobs_by_key[entry["key"]]
            output = Path(entry["output"]["path"])
            source_links = "".join(
                f"<li><strong>{html.escape(str(source['variant']))}</strong> "
                f'<a href="{relative_href(page, Path(source["path"]))}">open MP4</a> '
                f"<code>{html.escape(str(source['sha256'])[:12])}</code></li>"
                for source in job["sources"]
            )
            cards.append(
                f"<article><header><div><span>{html.escape(split)}</span>"
                f"<h3>{html.escape(str(entry['clip_id']))}</h3></div>"
                f"<dl><dt>seed offset</dt><dd>{entry['seed_offset']}</dd>"
                f"<dt>effective seed</dt><dd>{entry['effective_seed']}</dd>"
                f"<dt>frames</dt><dd>{entry['num_frames']}</dd>"
                f"<dt>indices</dt><dd>{html.escape(str(entry['frame_indices']))}</dd></dl>"
                f'</header><div class="scroll"><a href="{relative_href(page, output)}">'
                f'<img loading="lazy" src="{relative_href(page, output)}" '
                f'width="{SHEET_WIDTH}" height="{SHEET_HEIGHT}" '
                f'alt="Six-arm native-pixel storyboard"></a></div>'
                f"<details><summary>Source MP4s and hashes</summary><ul>{source_links}</ul>"
                f"</details></article>"
            )
        sections.append(
            f'<section id="{split}"><h2>{split.title()} · {len(cards)} sheets</h2>'
            + "".join(cards)
            + "</section>"
        )
    document = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FineBio full-weight versus LoRA curriculum visual audit storyboards</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#eef2ef;color:#18211c;font-family:Inter,system-ui,sans-serif}}
main{{margin:18px 14px 60px}}.notice{{background:#fff;border:1px solid #ccd7cf;border-radius:10px;line-height:1.5;max-width:1200px;padding:12px 14px}}
nav{{background:#eef2efee;padding:10px 0;position:sticky;top:0;z-index:2}}nav a{{margin-right:12px}}
article{{background:#fff;border:1px solid #ccd7cf;border-radius:12px;margin:16px 0;padding:12px}}
header{{align-items:start;display:flex;gap:20px;justify-content:space-between;max-width:1200px}}h3{{margin:4px 0}}
header span{{font-size:11px;font-weight:800;text-transform:uppercase}}dl{{display:grid;grid-template-columns:auto auto;gap:3px 10px;font-size:12px;margin:0}}dt{{color:#657068}}dd{{font-weight:700;margin:0}}
.scroll{{overflow:auto;margin-top:10px}}img{{display:block;height:{SHEET_HEIGHT}px;max-width:none;width:{SHEET_WIDTH}px}}
details{{font-size:12px;margin-top:10px}}code{{color:#657068}}
</style></head><body><main><h1>FineBio full-weight versus LoRA curriculum visual audit</h1>
<p class="notice"><strong>Native pixels are never rescaled or cropped.</strong> Each decoded frame is centered in an 832x480 cell. Every 512x384 arm receives 160px horizontal and 48px vertical black padding; Step-2 832x480 receives no added padding, preserving its intrinsic black pillars. Labels and exact frame indices occupy separate pixels. Every sheet is a lossless {SHEET_WIDTH}x{SHEET_HEIGHT} RGB PNG.</p>
<nav><a href="#train">Train · 30</a><a href="#test">Held-out test · 30</a><a href="{OUTPUT_MANIFEST_NAME}">JSON manifest</a></nav>
{"".join(sections)}</main></body></html>"""
    atomic_write_text(page, document)
    return page


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "manifest",
        nargs="?",
        type=lambda value: Path(value).expanduser(),
        default=DEFAULT_REVIEW_MANIFEST,
        help="Completed six-arm review_manifest.json (default: %(default)s)",
    )
    result.add_argument(
        "--output",
        type=lambda value: Path(value).expanduser(),
        help="Output directory (default: MANIFEST_PARENT/visual_audit_storyboards)",
    )
    result.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Parallel ffprobe/hash/render workers, 1-4 (default: 2)",
    )
    result.add_argument(
        "--dry-run",
        action="store_true",
        help="Fully verify and hash all inputs, but create or modify nothing",
    )
    return result


def main() -> None:
    args = parser().parse_args()
    if not 1 <= args.workers <= 4:
        raise SystemExit("--workers must be between 1 and 4")
    manifest_path = args.manifest.expanduser().resolve()
    experiment_root, _review, _report, jobs = validate_review_and_make_jobs(
        manifest_path
    )
    report_path = experiment_root / REPORT_NAME
    output_directory = (
        args.output.expanduser().resolve()
        if args.output is not None
        else experiment_root / OUTPUT_DIRECTORY_NAME
    )
    if output_directory == experiment_root or not output_directory.is_relative_to(
        experiment_root
    ):
        raise ContractError(
            "--output must be a dedicated subdirectory of experiment_root"
        )
    runtime = runtime_contract()
    audit_all_sources(jobs, args.workers)

    existing_path = output_directory / OUTPUT_MANIFEST_NAME
    if output_directory.exists() and not output_directory.is_dir():
        raise ContractError(f"Output path is not a directory: {output_directory}")
    existing: dict[str, Any] | None = None
    if existing_path.is_file():
        existing = require_mapping(read_json(existing_path), "existing output manifest")
    elif output_directory.is_dir() and any(output_directory.iterdir()):
        raise ContractError(
            "Non-empty output directory lacks the ownership manifest; choose a fresh output"
        )

    payload, jobs_by_key, reusable = make_output_manifest(
        manifest_path,
        report_path,
        experiment_root,
        output_directory,
        runtime,
        jobs,
        existing,
    )
    total_source_bytes = sum(
        source["bytes"] for job in jobs for source in job["sources"]
    )
    summary = {
        "verified_report": str(report_path),
        "verified_source_videos": 360,
        "verified_source_bytes": total_source_bytes,
        "storyboards": EXPECTED_STORYBOARDS,
        "reusable_storyboards": reusable,
        "pending_storyboards": EXPECTED_STORYBOARDS - reusable,
        "output": str(output_directory),
        "sheet_shape": [SHEET_WIDTH, SHEET_HEIGHT],
        "dry_run": args.dry_run,
    }
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return

    output_directory.mkdir(parents=False, exist_ok=True)
    output_manifest_path = output_directory / OUTPUT_MANIFEST_NAME
    write_output_manifest(output_manifest_path, payload)
    entry_by_key = {entry["key"]: entry for entry in payload["entries"]}
    pending = [job for job in jobs if entry_by_key[job["key"]]["status"] != "complete"]
    if pending:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.workers
        ) as executor:
            futures = {
                executor.submit(render_storyboard, job, output_directory, runtime): job
                for job in pending
            }
            for future in concurrent.futures.as_completed(futures):
                job = futures[future]
                try:
                    output = future.result()
                except Exception:
                    for remaining in futures:
                        remaining.cancel()
                    raise
                entry = entry_by_key[job["key"]]
                entry["status"] = "complete"
                entry["output"] = output
                payload["completed_storyboards"] = sum(
                    candidate["status"] == "complete"
                    for candidate in payload["entries"]
                )
                write_output_manifest(output_manifest_path, payload)

    if payload["completed_storyboards"] != EXPECTED_STORYBOARDS:
        raise ContractError("Rendering ended without all 60 verified storyboards")
    payload["status"] = "storyboards_complete"
    write_output_manifest(output_manifest_path, payload)
    page = write_index(output_directory, payload, jobs_by_key)
    payload["index"] = {
        "path": str(page.resolve()),
        "sha256": sha256_file(page),
    }
    payload["status"] = "complete"
    write_output_manifest(output_manifest_path, payload)
    summary["index"] = str(page)
    summary["manifest"] = str(output_manifest_path)
    summary["complete"] = True
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
