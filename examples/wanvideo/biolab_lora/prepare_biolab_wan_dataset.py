#!/usr/bin/env python3
"""Prepare FineBio and LSV clips for first-frame-conditioned Wan2.2 LoRA.

The output is a DiffSynth universal dataset rooted at --output-root:

  metadata.csv
  videos/<source>/<clip_id>.mp4
  input_images/<source>/<clip_id>.jpg
  stats.json

DiffSynth's Wan trainer uses data["video"][0] as the conditioning image when
--extra_inputs input_image is set. The input_image column is written as an
auditable first-frame file, but the stock trainer conditions on the first frame
loaded from the video clip.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


DEFAULT_FINEBIO_ROOT = Path("/scratch/gpfs/MENGDIW/yl5928/LabOS/finebio")
DEFAULT_LSV_ROOT = Path("/scratch/gpfs/MENGDIW/yl5928/LabOS/LSV_slim/LSV")
DEFAULT_OUTPUT_ROOT = Path("data/biolab_wan_lora")


@dataclass(frozen=True)
class ClipSpec:
    source_dataset: str
    source_video_id: str
    source_video_path: Path
    start_s: float
    end_s: float
    protocol_title: str
    protocol_summary: str
    step_id: str
    step_order: int | None
    step_text: str
    prompt: str
    view_role: str
    clip_label: str
    source_protocol_id: str

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ascii_clean(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\n", " ").replace("\r", " ")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def natural_text(value: Any) -> str:
    return ascii_clean(value).replace("_", " ")


def list_text(values: Any, limit: int = 6) -> str:
    if not values:
        return ""
    if isinstance(values, str):
        values = [values]
    out = []
    seen = set()
    for item in values:
        if isinstance(item, dict):
            item = item.get("name") or item.get("text") or item
        text = natural_text(item)
        if text and text.lower() not in seen:
            out.append(text)
            seen.add(text.lower())
        if len(out) >= limit:
            break
    return ", ".join(out)


def sentence_text(value: Any) -> str:
    return natural_text(value).rstrip(". ")


def compose_prompt(
    *,
    view_role: str,
    title: str,
    summary: str,
    step_text: str,
    reagents: Any = None,
    equipment: Any = None,
    objects: Any = None,
    label: str = "",
) -> str:
    view = {
        "fpv": "first-person egocentric",
        "tpv": "third-person",
        "multiview": "multi-view",
    }.get(ascii_clean(view_role).lower(), ascii_clean(view_role) or "wet-lab")
    pieces = [
        f"{view} wet-lab video starting from the provided first frame.",
        "Continue the realistic lab motion for the annotated protocol step.",
    ]
    title = sentence_text(title)
    summary = sentence_text(summary)
    step_text = sentence_text(step_text)
    label = sentence_text(label)
    if title:
        pieces.append(f"Protocol: {title}.")
    if summary:
        pieces.append(f"Context: {summary}.")
    if step_text:
        pieces.append(f"Current step: {step_text}.")
    elif label:
        pieces.append(f"Current action: {label}.")
    reagents_text = list_text(reagents)
    equipment_text = list_text(equipment)
    objects_text = list_text(objects)
    if reagents_text:
        pieces.append(f"Reagents or materials: {reagents_text}.")
    if equipment_text:
        pieces.append(f"Equipment: {equipment_text}.")
    elif objects_text:
        pieces.append(f"Visible objects: {objects_text}.")
    pieces.append("No subtitles, no text overlays, no camera cuts.")
    return " ".join(pieces)


def stable_clip_id(spec: ClipSpec, part_index: int) -> str:
    raw = "|".join([
        spec.source_dataset,
        spec.source_video_id,
        f"{spec.start_s:.3f}",
        f"{spec.end_s:.3f}",
        spec.step_id,
        str(part_index),
    ])
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    safe_step = re.sub(r"[^A-Za-z0-9]+", "-", spec.step_id or "step").strip("-")[:20]
    return f"{spec.source_dataset}_{spec.source_video_id}_{safe_step}_{part_index:03d}_{digest}"


def split_windows(
    spec: ClipSpec,
    *,
    window_duration: float,
    window_overlap: float,
    min_duration: float,
) -> Iterable[tuple[ClipSpec, int]]:
    if window_duration <= 0 or spec.duration_s <= window_duration:
        if spec.duration_s >= min_duration:
            yield spec, 0
        return
    stride = max(0.1, window_duration - max(0.0, window_overlap))
    part = 0
    start = spec.start_s
    while start < spec.end_s:
        end = min(spec.end_s, start + window_duration)
        if end - start >= min_duration:
            yield ClipSpec(
                source_dataset=spec.source_dataset,
                source_video_id=spec.source_video_id,
                source_video_path=spec.source_video_path,
                start_s=start,
                end_s=end,
                protocol_title=spec.protocol_title,
                protocol_summary=spec.protocol_summary,
                step_id=spec.step_id,
                step_order=spec.step_order,
                step_text=spec.step_text,
                prompt=spec.prompt,
                view_role=spec.view_role,
                clip_label=spec.clip_label,
                source_protocol_id=spec.source_protocol_id,
            ), part
            part += 1
        if end >= spec.end_s:
            break
        start += stride


def finebio_specs(root: Path, max_videos: int | None = None) -> list[ClipSpec]:
    protocol_dir = root / "standardized" / "protocols_rich"
    video_dir = root / "videos"
    specs: list[ClipSpec] = []
    processed = 0
    for protocol_path in sorted(protocol_dir.glob("*.json")):
        protocol = read_json(protocol_path)
        source = protocol.get("source") or {}
        video_id = ascii_clean(source.get("video_id") or protocol_path.stem)
        # FineBio first-person videos are the base video IDs. The _T# files are
        # third-person cameras and are intentionally excluded here.
        video_path = video_dir / f"{video_id}.mp4"
        if not video_path.exists():
            continue
        processed += 1
        if max_videos is not None and processed > max_videos:
            break
        title = protocol.get("title") or ""
        summary = protocol.get("summary") or ""
        for step in protocol.get("steps") or []:
            start = step.get("t_start")
            end = step.get("t_end")
            if start is None or end is None:
                continue
            step_text = step.get("text") or ""
            prompt = compose_prompt(
                view_role="fpv",
                title=title,
                summary=summary,
                step_text=step_text,
                reagents=step.get("reagents"),
                equipment=step.get("equipment"),
                objects=step.get("objects"),
                label=step_text,
            )
            specs.append(ClipSpec(
                source_dataset="finebio",
                source_video_id=video_id,
                source_video_path=video_path,
                start_s=float(start),
                end_s=float(end),
                protocol_title=ascii_clean(title),
                protocol_summary=ascii_clean(summary),
                step_id=ascii_clean(step.get("step_id") or step.get("order") or ""),
                step_order=int(step["order"]) if step.get("order") is not None else None,
                step_text=ascii_clean(step_text),
                prompt=prompt,
                view_role="fpv",
                clip_label=ascii_clean(step_text),
                source_protocol_id=ascii_clean(protocol.get("protocol_id") or protocol_path.stem),
            ))
    return specs


def read_lsv_rows(parquet_path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "LSV parquet support requires pyarrow. Run setup_env.sh or install pyarrow "
            "in the active environment."
        ) from exc
    return pq.read_table(parquet_path).to_pylist()


def parse_protocol_json(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        return json.loads(value)
    return {}


def lsv_specs(root: Path, max_rows: int | None = None, prefer_640: bool = True) -> list[ClipSpec]:
    rows = read_lsv_rows(root / "data" / "clips.parquet")
    specs: list[ClipSpec] = []
    aligned_seen = 0
    for row in rows:
        if not bool(row.get("aligned")):
            continue
        aligned_seen += 1
        if max_rows is not None and aligned_seen > max_rows:
            break
        rel_video = row.get("video_640_path") if prefer_640 else row.get("video_path")
        if not rel_video:
            rel_video = row.get("video_path")
        video_path = root / str(rel_video)
        if not video_path.exists():
            eprint(f"Skipping missing LSV video: {video_path}")
            continue
        protocol = parse_protocol_json(row.get("protocol_json"))
        title = protocol.get("title") or row.get("protocol_title") or row.get("operation") or ""
        summary = protocol.get("summary") or ""
        view_role = ascii_clean(row.get("view_role") or "")
        clip_id = ascii_clean(row.get("clip_id") or video_path.stem)
        protocol_id = ascii_clean(protocol.get("protocol_id") or row.get("protocol") or clip_id)
        for step in protocol.get("steps") or []:
            if step.get("demonstrated") is False:
                continue
            start = step.get("t_start")
            end = step.get("t_end")
            if start is None or end is None:
                continue
            step_text = step.get("text") or ""
            prompt = compose_prompt(
                view_role=view_role,
                title=title,
                summary=summary,
                step_text=step_text,
                reagents=step.get("reagents_used") or step.get("reagents"),
                equipment=step.get("equipment_used") or step.get("equipment"),
                objects=step.get("expected_objects") or step.get("objects"),
                label=step_text,
            )
            specs.append(ClipSpec(
                source_dataset="lsv",
                source_video_id=clip_id,
                source_video_path=video_path,
                start_s=float(start),
                end_s=float(end),
                protocol_title=ascii_clean(title),
                protocol_summary=ascii_clean(summary),
                step_id=ascii_clean(step.get("step_id") or step.get("order") or ""),
                step_order=int(step["order"]) if step.get("order") is not None else None,
                step_text=ascii_clean(step_text),
                prompt=prompt,
                view_role=view_role,
                clip_label=ascii_clean(step_text),
                source_protocol_id=protocol_id,
            ))
    return specs


def run(cmd: list[str], dry_run: bool = False) -> None:
    if dry_run:
        print(" ".join(cmd))
        return
    subprocess.run(cmd, check=True)


def ffmpeg_path() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError("ffmpeg is required but was not found on PATH.")
    return path


def extraction_fps(duration_s: float, output_fps: float, target_num_frames: int) -> float:
    if duration_s <= 0:
        return output_fps
    if target_num_frames > 0 and duration_s * output_fps > target_num_frames:
        return max(1.0, target_num_frames / duration_s)
    return output_fps


def extract_clip(
    spec: ClipSpec,
    out_video: Path,
    out_image: Path,
    *,
    output_fps: float,
    target_num_frames: int,
    crf: int,
    overwrite: bool,
    dry_run: bool,
) -> None:
    out_video.parent.mkdir(parents=True, exist_ok=True)
    out_image.parent.mkdir(parents=True, exist_ok=True)
    if out_video.exists() and out_image.exists() and not overwrite:
        return
    ffmpeg = ffmpeg_path()
    duration = spec.duration_s
    fps = extraction_fps(duration, output_fps, target_num_frames)
    video_cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y" if overwrite else "-n",
        "-ss",
        f"{spec.start_s:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(spec.source_video_path),
        "-an",
        "-vf",
        f"fps={fps:.6f},scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        str(out_video),
    ]
    run(video_cmd, dry_run=dry_run)
    image_cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y" if overwrite else "-n",
        "-i",
        str(out_video),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(out_image),
    ]
    run(image_cmd, dry_run=dry_run)


def metadata_row(spec: ClipSpec, clip_id: str, out_video: Path, out_image: Path, output_root: Path) -> dict[str, Any]:
    return {
        "video": out_video.relative_to(output_root).as_posix(),
        "prompt": spec.prompt,
        "input_image": out_image.relative_to(output_root).as_posix(),
        "source_dataset": spec.source_dataset,
        "source_video_id": spec.source_video_id,
        "source_video_path": str(spec.source_video_path),
        "clip_id": clip_id,
        "clip_start_s": f"{spec.start_s:.3f}",
        "clip_end_s": f"{spec.end_s:.3f}",
        "clip_duration_s": f"{spec.duration_s:.3f}",
        "protocol_title": spec.protocol_title,
        "protocol_summary": spec.protocol_summary,
        "source_protocol_id": spec.source_protocol_id,
        "step_id": spec.step_id,
        "step_order": "" if spec.step_order is None else str(spec.step_order),
        "step_text": spec.step_text,
        "view_role": spec.view_role,
        "clip_label": spec.clip_label,
        "conditioning_note": "DiffSynth Wan trainer uses the first loaded video frame for --extra_inputs input_image.",
    }


def split_group_key(row: dict[str, Any], fields: list[str]) -> str:
    return "|".join(str(row.get(field, "")) for field in fields)


def split_score(group_key: str, seed: str) -> int:
    digest = hashlib.sha1(f"{seed}|{group_key}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def assign_splits(
    rows: list[dict[str, Any]],
    *,
    test_fraction: float,
    split_seed: str,
    split_group_fields: list[str],
) -> dict[str, Any]:
    if not 0 <= test_fraction < 1:
        raise ValueError("--test-fraction must be >= 0 and < 1.")
    groups = sorted({split_group_key(row, split_group_fields) for row in rows})
    if not groups:
        return {"train_groups": 0, "test_groups": 0, "split_group_fields": split_group_fields}

    scored_groups = sorted((split_score(group, split_seed), group) for group in groups)
    test_group_count = int(round(len(scored_groups) * test_fraction))
    if test_fraction > 0 and len(scored_groups) > 1:
        test_group_count = max(1, test_group_count)
    if len(scored_groups) > 1:
        test_group_count = min(test_group_count, len(scored_groups) - 1)

    test_groups = {group for _, group in scored_groups[:test_group_count]}
    for row in rows:
        row["split"] = "test" if split_group_key(row, split_group_fields) in test_groups else "train"

    return {
        "train_groups": len(scored_groups) - len(test_groups),
        "test_groups": len(test_groups),
        "split_group_fields": split_group_fields,
        "split_seed": split_seed,
        "test_fraction": test_fraction,
    }


def write_metadata(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "video",
        "prompt",
        "input_image",
        "source_dataset",
        "source_video_id",
        "source_video_path",
        "clip_id",
        "clip_start_s",
        "clip_end_s",
        "clip_duration_s",
        "protocol_title",
        "protocol_summary",
        "source_protocol_id",
        "step_id",
        "step_order",
        "step_text",
        "view_role",
        "clip_label",
        "split",
        "conditioning_note",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_stats(rows: list[dict[str, Any]], args: argparse.Namespace, path: Path, split_stats: dict[str, Any]) -> None:
    by_source: dict[str, int] = {}
    by_view: dict[str, int] = {}
    by_split: dict[str, int] = {}
    for row in rows:
        by_source[row["source_dataset"]] = by_source.get(row["source_dataset"], 0) + 1
        by_view[row["view_role"]] = by_view.get(row["view_role"], 0) + 1
        by_split[row["split"]] = by_split.get(row["split"], 0) + 1
    stats = {
        "num_clips": len(rows),
        "by_source_dataset": by_source,
        "by_view_role": by_view,
        "by_split": by_split,
        "split": split_stats,
        "output_root": str(args.output_root),
        "window_duration": args.window_duration,
        "window_overlap": args.window_overlap,
        "output_fps": args.output_fps,
        "target_num_frames": args.target_num_frames,
        "first_frame_conditioning": True,
    }
    path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finebio-root", type=Path, default=DEFAULT_FINEBIO_ROOT)
    parser.add_argument("--lsv-root", type=Path, default=DEFAULT_LSV_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--sources", default="finebio,lsv", help="Comma-separated: finebio,lsv")
    parser.add_argument("--max-finebio-videos", type=int, default=None)
    parser.add_argument("--max-lsv-rows", type=int, default=None)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--min-duration", type=float, default=1.0)
    parser.add_argument("--window-duration", type=float, default=6.125, help="Split long annotation steps into training windows; 6.125s at 8 fps gives 49 frames. Use <=0 to keep full steps.")
    parser.add_argument("--window-overlap", type=float, default=0.0)
    parser.add_argument("--output-fps", type=float, default=8.0)
    parser.add_argument("--target-num-frames", type=int, default=49)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--prefer-lsv-640", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--test-fraction", type=float, default=0.1, help="Fraction of source groups assigned to metadata_test.csv.")
    parser.add_argument("--split-seed", default="biolab-wan-lora-v1")
    parser.add_argument("--split-group-fields", default="source_dataset,source_video_id", help="Comma-separated metadata fields used to keep train/test groups disjoint.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--clean-output", action="store_true", help="Remove --output-root before writing new clips.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.clean_output and args.output_root.exists() and not args.dry_run:
        shutil.rmtree(args.output_root)
    wanted = {item.strip().lower() for item in args.sources.split(",") if item.strip()}
    specs: list[ClipSpec] = []
    if "finebio" in wanted:
        specs.extend(finebio_specs(args.finebio_root, max_videos=args.max_finebio_videos))
    if "lsv" in wanted:
        specs.extend(lsv_specs(args.lsv_root, max_rows=args.max_lsv_rows, prefer_640=args.prefer_lsv_640))
    if not specs:
        raise RuntimeError("No clip specs found. Check dataset roots and filters.")

    rows: list[dict[str, Any]] = []
    emitted = 0
    output_root = args.output_root
    for spec in specs:
        if spec.end_s <= spec.start_s:
            continue
        for window_spec, part_index in split_windows(
            spec,
            window_duration=args.window_duration,
            window_overlap=args.window_overlap,
            min_duration=args.min_duration,
        ):
            if args.max_clips is not None and emitted >= args.max_clips:
                break
            clip_id = stable_clip_id(window_spec, part_index)
            out_video = output_root / "videos" / window_spec.source_dataset / f"{clip_id}.mp4"
            out_image = output_root / "input_images" / window_spec.source_dataset / f"{clip_id}.jpg"
            extract_clip(
                window_spec,
                out_video,
                out_image,
                output_fps=args.output_fps,
                target_num_frames=args.target_num_frames,
                crf=args.crf,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
            rows.append(metadata_row(window_spec, clip_id, out_video, out_image, output_root))
            emitted += 1
        if args.max_clips is not None and emitted >= args.max_clips:
            break

    split_fields = [field.strip() for field in args.split_group_fields.split(",") if field.strip()]
    split_stats = assign_splits(
        rows,
        test_fraction=args.test_fraction,
        split_seed=args.split_seed,
        split_group_fields=split_fields,
    )
    train_rows = [row for row in rows if row["split"] == "train"]
    test_rows = [row for row in rows if row["split"] == "test"]

    if not args.dry_run:
        write_metadata(rows, output_root / "metadata.csv")
        write_metadata(train_rows, output_root / "metadata_train.csv")
        write_metadata(test_rows, output_root / "metadata_test.csv")
        write_stats(rows, args, output_root / "stats.json", split_stats)
    print(f"Prepared {len(rows)} clips at {output_root}")
    print(f"Metadata: {output_root / 'metadata.csv'}")
    print(f"Train metadata: {output_root / 'metadata_train.csv'} ({len(train_rows)} rows)")
    print(f"Test metadata: {output_root / 'metadata_test.csv'} ({len(test_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
