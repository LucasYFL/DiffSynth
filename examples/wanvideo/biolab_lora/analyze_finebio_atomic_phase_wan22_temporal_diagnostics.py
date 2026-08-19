#!/usr/bin/env python3
"""Compute non-semantic temporal triage diagnostics for a review manifest.

This script reads the generated MP4 paths referenced by a FineBio Wan2.2
``review_manifest.json``.  It never copies, transcodes, or otherwise rewrites
media.  The diagnostics intentionally measure only pixel-space temporal
change; they are not video-quality, action-correctness, realism, or physical-
consistency scores.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DEFAULT_VARIANT_COUNT = 5
PER_VIDEO_NAME = "temporal_diagnostics_per_video.csv"
PAIRWISE_NAME = "temporal_diagnostics_pairwise.csv"
SUMMARY_NAME = "temporal_diagnostics_summary.json"
METRICS = (
    "mean_adjacent_gray_absdiff",
    "first_last_gray_abs_similarity",
    "first_last_gray_ssim",
)
WARNING = (
    "These non-semantic pixel diagnostics are triage signals, not quality "
    "scores. They do not measure prompt following, action completion, contact, "
    "state transitions, realism, or physical consistency and must not be used "
    "to rank checkpoints without temporal visual review."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure adjacent-frame change and first/last-frame similarity for "
            "the exact generated videos in a FineBio comparison manifest."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--review-manifest",
        type=Path,
        required=True,
        help="Five-arm comparison review_manifest.json to inspect.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Fresh directory for CSV/JSON results. Required unless --dry-run; "
            "an existing directory is always refused."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, max(1, os.cpu_count() or 1)),
        help="Independent video-decoding worker processes.",
    )
    parser.add_argument(
        "--require-variant-count",
        type=int,
        default=DEFAULT_VARIANT_COUNT,
        help=(
            "Require this many display_order arms. The Step-2b comparison has "
            "five; overriding this is useful only for schema checks."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and enumerate inputs without decoding videos or writing files.",
    )
    return parser.parse_args()


def fail(message: str) -> None:
    raise ValueError(message)


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Review manifest does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        fail(f"Review manifest must be a JSON object: {path}")
    return payload


def require_nonempty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        fail(f"{field} must be a non-empty string")
    return value


def manifest_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_media_path(raw_path: str, manifest_dir: Path) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = manifest_dir / path
    return path


def collect_jobs(
    manifest: dict[str, Any],
    manifest_path: Path,
    required_variant_count: int,
) -> tuple[list[dict[str, Any]], list[str], list[int], dict[str, Any]]:
    if required_variant_count < 2:
        fail("--require-variant-count must be at least 2")

    raw_variants = manifest.get("display_order")
    if not isinstance(raw_variants, list):
        fail("review manifest display_order must be a list")
    variants = [require_nonempty_string(value, "display_order entry") for value in raw_variants]
    if len(variants) != len(set(variants)):
        fail("review manifest display_order contains duplicate variants")
    if len(variants) != required_variant_count:
        fail(
            f"Expected {required_variant_count} variants, found {len(variants)}: {variants}"
        )

    raw_offsets = manifest.get("seed_offsets")
    if not isinstance(raw_offsets, list) or not raw_offsets:
        fail("review manifest seed_offsets must be a non-empty list")
    try:
        seed_offsets = [int(value) for value in raw_offsets]
    except (TypeError, ValueError) as exc:
        raise ValueError("All seed_offsets must be integers") from exc
    if len(seed_offsets) != len(set(seed_offsets)):
        fail("review manifest seed_offsets contains duplicates")

    samples = manifest.get("samples")
    if not isinstance(samples, list) or not samples:
        fail("review manifest samples must be a non-empty list")

    jobs: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str]] = set()
    seen_paths: dict[str, tuple[str, int, str]] = {}
    splits: set[str] = set()
    manifest_dir = manifest_path.parent

    for sample_index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            fail(f"samples[{sample_index}] must be an object")
        sample_id = require_nonempty_string(
            sample.get("sample_id"), f"samples[{sample_index}].sample_id"
        )
        split = require_nonempty_string(
            sample.get("split"), f"samples[{sample_index}].split"
        )
        if split not in {"train", "test"}:
            fail(f"{sample_id}: expected split train or test, found {split!r}")
        splits.add(split)
        videos = sample.get("videos")
        if not isinstance(videos, dict):
            fail(f"{sample_id}: videos must be an object")
        effective_seeds = sample.get("effective_seeds", {})
        if not isinstance(effective_seeds, dict):
            fail(f"{sample_id}: effective_seeds must be an object when present")

        raw_expected_frames = sample.get("wan_num_frames", sample.get("num_frames"))
        try:
            expected_frames = int(raw_expected_frames)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{sample_id}: missing/invalid expected frame count") from exc
        if expected_frames < 2:
            fail(f"{sample_id}: expected frame count must be at least 2")

        for seed_offset in seed_offsets:
            offset_key = str(seed_offset)
            offset_videos = videos.get(offset_key)
            if not isinstance(offset_videos, dict):
                fail(f"{sample_id}: videos[{offset_key!r}] must be an object")
            effective_seed = effective_seeds.get(offset_key)
            if effective_seed is not None:
                try:
                    effective_seed = int(effective_seed)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{sample_id}: invalid effective seed for offset {seed_offset}"
                    ) from exc

            for variant_index, variant in enumerate(variants):
                raw_path = require_nonempty_string(
                    offset_videos.get(variant),
                    f"{sample_id}.videos[{offset_key!r}][{variant!r}]",
                )
                media_path = resolve_media_path(raw_path, manifest_dir)
                if media_path.suffix.lower() != ".mp4":
                    fail(f"Referenced media is not an MP4: {media_path}")
                if not media_path.is_file():
                    raise FileNotFoundError(
                        f"Referenced video does not exist: {media_path}"
                    )
                key = (sample_id, seed_offset, variant)
                if key in seen_keys:
                    fail(f"Duplicate manifest key: {key}")
                seen_keys.add(key)
                path_key = str(media_path)
                if path_key in seen_paths:
                    fail(
                        f"The same MP4 is assigned to two arms/pairs: {media_path}; "
                        f"first={seen_paths[path_key]}, second={key}"
                    )
                seen_paths[path_key] = key
                stat = media_path.stat()
                jobs.append(
                    {
                        "sample_index": sample_index,
                        "ordinal": sample.get("ordinal", sample_index + 1),
                        "sample_id": sample_id,
                        "clip_id": sample.get("clip_id", ""),
                        "split": split,
                        "seed_offset": seed_offset,
                        "effective_seed": effective_seed,
                        "variant_index": variant_index,
                        "variant": variant,
                        "video_path": raw_path,
                        "decode_path": str(media_path),
                        "expected_frames": expected_frames,
                        "file_size_bytes": stat.st_size,
                        "file_mtime_ns": stat.st_mtime_ns,
                    }
                )

    if splits != {"train", "test"}:
        fail(f"Expected both train and test samples, found: {sorted(splits)}")
    expected_jobs = len(samples) * len(seed_offsets) * len(variants)
    if len(jobs) != expected_jobs:
        fail(f"Expected {expected_jobs} video jobs, collected {len(jobs)}")

    models = manifest.get("models")
    if not isinstance(models, dict):
        models = {}
    labels = {
        variant: (
            models.get(variant, {}).get("label", variant)
            if isinstance(models.get(variant, {}), dict)
            else variant
        )
        for variant in variants
    }
    return jobs, variants, seed_offsets, labels


def gray_ssim(first: Any, last: Any, cv2: Any, np: Any) -> float:
    """Return conventional full-frame mean SSIM using an 11x11 Gaussian window."""

    first_f = first.astype(np.float64)
    last_f = last.astype(np.float64)
    mu_first = cv2.GaussianBlur(first_f, (11, 11), 1.5)
    mu_last = cv2.GaussianBlur(last_f, (11, 11), 1.5)
    mu_first_sq = mu_first * mu_first
    mu_last_sq = mu_last * mu_last
    mu_product = mu_first * mu_last
    sigma_first_sq = cv2.GaussianBlur(first_f * first_f, (11, 11), 1.5) - mu_first_sq
    sigma_last_sq = cv2.GaussianBlur(last_f * last_f, (11, 11), 1.5) - mu_last_sq
    sigma_cross = cv2.GaussianBlur(first_f * last_f, (11, 11), 1.5) - mu_product
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    numerator = (2.0 * mu_product + c1) * (2.0 * sigma_cross + c2)
    denominator = (mu_first_sq + mu_last_sq + c1) * (
        sigma_first_sq + sigma_last_sq + c2
    )
    score = float(np.mean(numerator / denominator))
    if not math.isfinite(score):
        fail("SSIM calculation produced a non-finite value")
    return score


def decode_one(job: dict[str, Any]) -> dict[str, Any]:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "This analysis requires the already-installed numpy and opencv-python modules"
        ) from exc

    cv2.setNumThreads(1)
    path = job["decode_path"]
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open {path}")
    reported_frames = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    reported_fps = float(capture.get(cv2.CAP_PROP_FPS))
    first = None
    previous = None
    last = None
    adjacent_changes: list[float] = []
    decoded_frames = 0
    width = 0
    height = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame is None or frame.ndim != 3:
                raise RuntimeError(f"Invalid decoded frame {decoded_frames} in {path}")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if first is None:
                first = gray.copy()
                height, width = gray.shape
            elif gray.shape != first.shape:
                raise RuntimeError(
                    f"Frame shape changed within {path}: {first.shape} -> {gray.shape}"
                )
            if previous is not None:
                delta = np.abs(gray.astype(np.int16) - previous.astype(np.int16))
                adjacent_changes.append(float(delta.mean() / 255.0))
            previous = gray
            last = gray
            decoded_frames += 1
    finally:
        capture.release()

    if first is None or last is None or decoded_frames < 2:
        raise RuntimeError(f"Expected at least two decodable frames in {path}")
    if decoded_frames != int(job["expected_frames"]):
        raise RuntimeError(
            f"Frame-count mismatch for {path}: decoded {decoded_frames}, "
            f"manifest expects {job['expected_frames']}"
        )

    first_last_delta = np.abs(first.astype(np.int16) - last.astype(np.int16))
    result = dict(job)
    result.pop("decode_path", None)
    result.update(
        {
            "reported_frames": reported_frames,
            "decoded_frames": decoded_frames,
            "adjacent_pairs": decoded_frames - 1,
            "decoded_width": width,
            "decoded_height": height,
            "reported_fps": reported_fps,
            "mean_adjacent_gray_absdiff": statistics.fmean(adjacent_changes),
            "first_last_gray_abs_similarity": 1.0
            - float(first_last_delta.mean() / 255.0),
            "first_last_gray_ssim": gray_ssim(first, last, cv2, np),
        }
    )
    return result


def analyze(jobs: list[dict[str, Any]], workers: int) -> list[dict[str, Any]]:
    if workers < 1:
        fail("--workers must be at least 1")
    results: list[dict[str, Any]] = []
    total = len(jobs)
    if workers == 1:
        for index, job in enumerate(jobs, start=1):
            results.append(decode_one(job))
            if index % 10 == 0 or index == total:
                print(f"decoded {index}/{total}", file=sys.stderr, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(decode_one, job): job for job in jobs}
            for index, future in enumerate(as_completed(pending), start=1):
                job = pending[future]
                try:
                    results.append(future.result())
                except Exception as exc:
                    raise RuntimeError(
                        "Temporal diagnostics failed for "
                        f"{job['sample_id']} / seed_offset={job['seed_offset']} / "
                        f"{job['variant']}: {exc}"
                    ) from exc
                if index % 10 == 0 or index == total:
                    print(f"decoded {index}/{total}", file=sys.stderr, flush=True)
    results.sort(key=lambda row: (row["sample_index"], row["seed_offset"], row["variant_index"]))
    return results


def describe(values: Iterable[float]) -> dict[str, float | int]:
    materialized = list(values)
    if not materialized:
        fail("Cannot summarize an empty metric group")
    return {
        "n": len(materialized),
        "mean": statistics.fmean(materialized),
        "population_stddev": statistics.pstdev(materialized),
        "minimum": min(materialized),
        "median": statistics.median(materialized),
        "maximum": max(materialized),
    }


def build_variant_summaries(
    rows: list[dict[str, Any]], variants: list[str]
) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    scopes = ["all", "train", "test"]
    for scope in scopes:
        summaries[scope] = {}
        for variant in variants:
            selected = [
                row
                for row in rows
                if row["variant"] == variant
                and (scope == "all" or row["split"] == scope)
            ]
            summaries[scope][variant] = {
                metric: describe(float(row[metric]) for row in selected)
                for metric in METRICS
            }
    return summaries


def relation(delta: float, tolerance: float = 1e-12) -> str:
    if delta > tolerance:
        return "b_higher"
    if delta < -tolerance:
        return "b_lower"
    return "tie"


def build_pairs(
    rows: list[dict[str, Any]], variants: list[str]
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for row in rows:
        key = (row["sample_id"], int(row["seed_offset"]))
        grouped.setdefault(key, {})[row["variant"]] = row

    pair_rows: list[dict[str, Any]] = []
    for sample_id, seed_offset in sorted(
        grouped, key=lambda key: (grouped[key][variants[0]]["sample_index"], key[1])
    ):
        by_variant = grouped[(sample_id, seed_offset)]
        if set(by_variant) != set(variants):
            fail(f"Incomplete variant set for {sample_id}, seed offset {seed_offset}")
        for variant_a, variant_b in itertools.combinations(variants, 2):
            row_a = by_variant[variant_a]
            row_b = by_variant[variant_b]
            pair: dict[str, Any] = {
                "ordinal": row_a["ordinal"],
                "sample_id": sample_id,
                "clip_id": row_a["clip_id"],
                "split": row_a["split"],
                "seed_offset": seed_offset,
                "effective_seed": row_a["effective_seed"],
                "variant_a": variant_a,
                "variant_b": variant_b,
                "video_a": row_a["video_path"],
                "video_b": row_b["video_path"],
            }
            for metric in METRICS:
                value_a = float(row_a[metric])
                value_b = float(row_b[metric])
                delta = value_b - value_a
                pair[f"{metric}_a"] = value_a
                pair[f"{metric}_b"] = value_b
                pair[f"{metric}_delta_b_minus_a"] = delta
                pair[f"{metric}_relation"] = relation(delta)
            pair_rows.append(pair)
    return pair_rows


def build_pairwise_summaries(
    pair_rows: list[dict[str, Any]], variants: list[str]
) -> dict[str, list[dict[str, Any]]]:
    summaries: dict[str, list[dict[str, Any]]] = {}
    for scope in ("all", "train", "test"):
        summaries[scope] = []
        for variant_a, variant_b in itertools.combinations(variants, 2):
            selected = [
                row
                for row in pair_rows
                if row["variant_a"] == variant_a
                and row["variant_b"] == variant_b
                and (scope == "all" or row["split"] == scope)
            ]
            record: dict[str, Any] = {
                "variant_a": variant_a,
                "variant_b": variant_b,
                "n_pairs": len(selected),
                "metrics": {},
            }
            for metric in METRICS:
                deltas = [float(row[f"{metric}_delta_b_minus_a"]) for row in selected]
                relations = [row[f"{metric}_relation"] for row in selected]
                record["metrics"][metric] = {
                    "variant_a_mean": statistics.fmean(
                        float(row[f"{metric}_a"]) for row in selected
                    ),
                    "variant_b_mean": statistics.fmean(
                        float(row[f"{metric}_b"]) for row in selected
                    ),
                    "delta_b_minus_a": describe(deltas),
                    "b_higher_count": relations.count("b_higher"),
                    "tie_count": relations.count("tie"),
                    "b_lower_count": relations.count("b_lower"),
                }
            summaries[scope].append(record)
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(
    output_dir: Path,
    per_video: list[dict[str, Any]],
    pairwise: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Refusing existing output directory: {output_dir}")
    parent = output_dir.parent
    if not parent.is_dir():
        raise FileNotFoundError(f"Output parent directory does not exist: {parent}")
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=parent))
    try:
        per_video_fields = [
            "ordinal",
            "sample_id",
            "clip_id",
            "split",
            "seed_offset",
            "effective_seed",
            "variant",
            "video_path",
            "file_size_bytes",
            "file_mtime_ns",
            "expected_frames",
            "reported_frames",
            "decoded_frames",
            "adjacent_pairs",
            "decoded_width",
            "decoded_height",
            "reported_fps",
            *METRICS,
        ]
        pair_fields = [
            "ordinal",
            "sample_id",
            "clip_id",
            "split",
            "seed_offset",
            "effective_seed",
            "variant_a",
            "variant_b",
            "video_a",
            "video_b",
        ]
        for metric in METRICS:
            pair_fields.extend(
                [
                    f"{metric}_a",
                    f"{metric}_b",
                    f"{metric}_delta_b_minus_a",
                    f"{metric}_relation",
                ]
            )
        write_csv(temporary / PER_VIDEO_NAME, per_video, per_video_fields)
        write_csv(temporary / PAIRWISE_NAME, pairwise, pair_fields)
        (temporary / SUMMARY_NAME).write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.rename(output_dir)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def dry_run_payload(
    manifest_path: Path,
    output_dir: Path | None,
    jobs: list[dict[str, Any]],
    variants: list[str],
    seed_offsets: list[int],
) -> dict[str, Any]:
    by_split: dict[str, int] = {}
    by_variant: dict[str, int] = {}
    for job in jobs:
        by_split[job["split"]] = by_split.get(job["split"], 0) + 1
        by_variant[job["variant"]] = by_variant.get(job["variant"], 0) + 1
    return {
        "dry_run": True,
        "will_decode": False,
        "will_write": False,
        "review_manifest": str(manifest_path),
        "output_dir": str(output_dir) if output_dir is not None else None,
        "variants": variants,
        "seed_offsets": seed_offsets,
        "video_count": len(jobs),
        "videos_by_split": by_split,
        "videos_by_variant": by_variant,
        "warning": WARNING,
    }


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        fail("--workers must be at least 1")
    if not args.dry_run and args.output_dir is None:
        fail("--output-dir is required unless --dry-run is set")

    manifest_path = args.review_manifest.expanduser()
    manifest = load_json(manifest_path)
    jobs, variants, seed_offsets, labels = collect_jobs(
        manifest, manifest_path, args.require_variant_count
    )
    if args.dry_run:
        print(
            json.dumps(
                dry_run_payload(
                    manifest_path, args.output_dir, jobs, variants, seed_offsets
                ),
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    assert args.output_dir is not None
    output_dir = args.output_dir.expanduser()
    if output_dir.exists():
        raise FileExistsError(f"Refusing existing output directory: {output_dir}")
    print(WARNING, file=sys.stderr, flush=True)
    rows = analyze(jobs, args.workers)
    pair_rows = build_pairs(rows, variants)
    summary = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "warning": WARNING,
        "interpretation_caveats": [
            "Adjacent grayscale change includes intended action, camera motion, flicker, and artifacts.",
            "High first/last similarity can indicate freezing, a valid return to the starting pose, or a static prompt.",
            "Resolution, active-image area, black borders, encoding, and clip length can change these values.",
            "Same seed labels across different latent tensor shapes are not identical latent-noise pairings.",
            "Use matched videos and temporal visual inspection for every substantive conclusion.",
        ],
        "metric_definitions": {
            "mean_adjacent_gray_absdiff": (
                "Mean over adjacent decoded frame pairs of full-frame 8-bit grayscale "
                "mean absolute pixel difference divided by 255; nominal range [0, 1]."
            ),
            "first_last_gray_abs_similarity": (
                "One minus full-frame 8-bit grayscale mean absolute difference between "
                "the first and last decoded frames divided by 255; range [0, 1]."
            ),
            "first_last_gray_ssim": (
                "Mean grayscale SSIM between first and last decoded frames using an "
                "11x11 Gaussian window (sigma 1.5), K1=0.01, K2=0.03, L=255."
            ),
        },
        "media_policy": (
            "Read-only sequential decode of exact MP4 paths in review_manifest samples[*].videos; "
            "no media copy, resize, crop, transcode, or rewrite."
        ),
        "pairing_key": ["sample_id", "seed_offset"],
        "review_manifest": str(manifest_path),
        "review_manifest_sha256": manifest_sha256(manifest_path),
        "display_order": variants,
        "variant_labels": labels,
        "seed_offsets": seed_offsets,
        "counts": {
            "videos": len(rows),
            "pair_rows": len(pair_rows),
            "variants": len(variants),
            "samples": len(manifest["samples"]),
        },
        "output_files": {
            "per_video_csv": PER_VIDEO_NAME,
            "pairwise_csv": PAIRWISE_NAME,
            "summary_json": SUMMARY_NAME,
        },
        "variant_summaries": build_variant_summaries(rows, variants),
        "pairwise_summaries": build_pairwise_summaries(pair_rows, variants),
    }
    write_outputs(output_dir, rows, pair_rows, summary)
    print(
        json.dumps(
            {
                "status": "complete",
                "output_dir": str(output_dir),
                "videos": len(rows),
                "pair_rows": len(pair_rows),
                "warning": WARNING,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
