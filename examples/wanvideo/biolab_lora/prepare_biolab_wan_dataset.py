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
from concurrent.futures import ProcessPoolExecutor, as_completed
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


DEFAULT_OUTPUT_ROOT = Path("data/biolab_wan_lora")
DEFAULT_CONDITIONING_NOTE = "DiffSynth Wan trainer uses the first loaded video frame for --extra_inputs input_image; prompts instruct the model to treat that image as exact frame 0."


def server_profile() -> str:
    value = os.environ.get("BIOLAB_SERVER_PROFILE", "auto")
    if value and value != "auto":
        return value
    if Path("/workspace/shilong/data").exists() or os.environ.get("RUNPOD_POD_ID"):
        return "runpod"
    return "slurm"


def first_existing(paths: list[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path
    return paths[0]


def default_finebio_root() -> Path:
    if os.environ.get("FINEBIO_ROOT"):
        return Path(os.environ["FINEBIO_ROOT"])
    if server_profile() == "runpod":
        return first_existing([
            Path("/workspace/shilong/data/finebio"),
            Path("/workspace/shilong/data/cong-lab__finebio"),
        ])
    return Path("/scratch/gpfs/MENGDIW/yl5928/LabOS/finebio")


def default_lsv_root() -> Path:
    if os.environ.get("LSV_ROOT"):
        return Path(os.environ["LSV_ROOT"])
    if server_profile() == "runpod":
        return Path("/workspace/shilong/data/cong-lab__lsv")
    return Path("/scratch/gpfs/MENGDIW/yl5928/LabOS/LSV_slim/LSV")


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
    prompt_template: str
    view_role: str
    clip_label: str
    source_protocol_id: str

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


@dataclass(frozen=True)
class FramePlan:
    mode: str
    action: str
    raw_frames_at_output_fps: int
    rounded_frames: int
    frame_division_factor: int
    target_frames: int
    output_fps: float
    extraction_fps: float
    extraction_duration_s: float


@dataclass(frozen=True)
class ExtractionTask:
    order: int
    spec: ClipSpec
    clip_id: str
    out_video: Path
    out_image: Path
    frame_plan: FramePlan


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ascii_clean(value: Any) -> str:
    text = "" if value is None else str(value)
    replacements = {
        "\u00b5": "u",
        "\u03bc": "u",
        "\u00b0": " degrees ",
        "\u00d7": "x",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2080": "0",
        "\u2081": "1",
        "\u2082": "2",
        "\u2083": "3",
        "\u2084": "4",
        "\u2085": "5",
        "\u2086": "6",
        "\u2087": "7",
        "\u2088": "8",
        "\u2089": "9",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = text.replace("\n", " ").replace("\r", " ")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def natural_text(value: Any) -> str:
    return ascii_clean(value).replace("_", " ")


def material_item_text(item: Any) -> str:
    if isinstance(item, dict):
        name = item.get("name") or item.get("text") or item.get("label") or ""
        amount = item.get("amount") or item.get("quantity") or item.get("volume") or ""
        if name and amount:
            return natural_text(f"{amount} {name}")
        return natural_text(name or item)
    return natural_text(item)


def list_text(values: Any, limit: int = 5) -> str:
    if not values:
        return ""
    if isinstance(values, str) or isinstance(values, dict):
        values = [values]
    out = []
    seen = set()
    for item in values:
        text = material_item_text(item)
        if text and text.lower() not in seen:
            out.append(text)
            seen.add(text.lower())
        if len(out) >= limit:
            break
    return ", ".join(out)


def sentence_text(value: Any) -> str:
    return natural_text(value).rstrip(". ")


def compact_sentence(value: Any, max_words: int = 32) -> str:
    text = sentence_text(value)
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).rstrip(",;:") + "..."


def normalize_prompt_template(value: str | None) -> str:
    template = ascii_clean(value or "").lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "rich": "rich_step",
        "rich_step": "rich_step",
        "finebio_rich": "rich_step",
        "protocol": "protocol_card",
        "protocol_card": "protocol_card",
        "lsv_protocol": "protocol_card",
        "sparse": "sparse",
        "fallback": "sparse",
    }
    return aliases.get(template, "sparse")


def choose_prompt_template(reagents: Any = None, equipment: Any = None, objects: Any = None) -> str:
    if list_text(objects):
        return "rich_step"
    if list_text(reagents) or list_text(equipment):
        return "protocol_card"
    return "sparse"


def view_prompt_parts(view_role: str) -> tuple[str, str, str]:
    role = ascii_clean(view_role).lower()
    if role == "fpv":
        return (
            "first-person egocentric wet-lab video",
            "Viewpoint: first-person operator-eye view from the same camera position as the first frame, looking at the bench and hands.",
            "Camera motion: natural subtle head or body motion only; keep the viewpoint continuous and do not switch cameras.",
        )
    if role == "tpv":
        return (
            "third-person fixed-camera wet-lab video",
            "Viewpoint: fixed external camera view from the same position as the first frame.",
            "Camera motion: keep the camera stable and continuous with no viewpoint switch.",
        )
    if role == "multiview":
        return (
            "wet-lab video from the same selected camera view",
            "Viewpoint: preserve the exact selected camera view shown in the first frame.",
            "Camera motion: keep the camera path continuous with no view changes.",
        )
    view = ascii_clean(view_role) or "wet-lab"
    return (
        f"{view} video",
        "Viewpoint: preserve the exact camera viewpoint shown in the first frame.",
        "Camera motion: keep the camera path continuous with no view changes.",
    )


def visual_outcome_text(action: str) -> str:
    if action:
        return f"Visual outcome: by the end, the visible bench state reflects completion of the action: {action}."
    return "Visual outcome: by the end, the current protocol step is visibly completed while the scene remains consistent."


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
    step_order: int | None = None,
    total_steps: int | None = None,
    prompt_template: str | None = None,
) -> str:
    template = normalize_prompt_template(prompt_template or choose_prompt_template(reagents, equipment, objects))
    view, viewpoint_line, camera_line = view_prompt_parts(view_role)
    pieces = [
        f"{view}. The provided first frame is the conditioning image and exact frame 0; preserve its camera viewpoint, any visible hands, workspace layout, visible tools, containers, lighting, scale, and object identities. Continue from that frame as one continuous shot."
    ]
    title = sentence_text(title)
    summary = compact_sentence(summary)
    step_text = sentence_text(step_text)
    label = sentence_text(label)
    action = step_text or label
    if action:
        pieces.append(f"Action: {action}.")
    if title:
        pieces.append(f"Protocol: {title}.")
    if step_order is not None:
        if total_steps:
            pieces.append(f"Protocol step {step_order} of {total_steps}.")
        else:
            pieces.append(f"Protocol step {step_order}.")
    if summary:
        pieces.append(f"Context: {summary}.")

    reagents_text = list_text(reagents)
    equipment_text = list_text(equipment)
    objects_text = list_text(objects)
    if template in {"rich_step", "protocol_card"}:
        if reagents_text:
            pieces.append(f"Materials: {reagents_text}.")
        if equipment_text:
            pieces.append(f"Equipment: {equipment_text}.")
    if template == "rich_step" and objects_text:
        pieces.append(f"Visible items: {objects_text}.")

    pieces.append(viewpoint_line)
    pieces.append("Hands: gloved hands move naturally and deliberately, with realistic grip changes, finger motion, hand-object contact, and occlusion.")
    pieces.append(camera_line)
    if template == "rich_step":
        pieces.append("Object interaction: hands physically contact the visible items and equipment; tool tips align with containers; liquid or material motion follows the action.")
    elif template == "protocol_card":
        pieces.append("Object interaction: hands manipulate the protocol materials and equipment that are visible or naturally present from the first frame; contact, placement, liquid flow, and container state stay physically plausible.")
    else:
        pieces.append("Object interaction: hands interact only with visible or context-implied lab items, with physically plausible contact, occlusion, and placement.")
    pieces.append(visual_outcome_text(action))
    pieces.append("Do not replace, redraw, or reinterpret the first frame; no artificial subtitles, captions, text overlays, jump cuts, scene cuts, camera switches, or unrelated added objects.")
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
                prompt_template=spec.prompt_template,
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
        steps = protocol.get("steps") or []
        total_steps = len(steps) or None
        for step in steps:
            start = step.get("t_start")
            end = step.get("t_end")
            if start is None or end is None:
                continue
            step_text = step.get("text") or ""
            prompt_reagents = step.get("reagents") or protocol.get("reagents")
            prompt_equipment = step.get("equipment") or protocol.get("equipment")
            prompt_objects = step.get("objects")
            prompt_template = choose_prompt_template(prompt_reagents, prompt_equipment, prompt_objects)
            prompt = compose_prompt(
                view_role="fpv",
                title=title,
                summary=summary,
                step_text=step_text,
                reagents=prompt_reagents,
                equipment=prompt_equipment,
                objects=prompt_objects,
                label=step_text,
                step_order=int(step["order"]) if step.get("order") is not None else None,
                total_steps=total_steps,
                prompt_template=prompt_template,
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
                prompt_template=prompt_template,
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


def parse_list_arg(value: str) -> set[str]:
    return {item.strip().lower() for item in value.split(",") if item.strip()}


def lsv_row_has_token(row: dict[str, Any], token: str) -> bool:
    token = token.lower()
    fields = ["clip_id", "video_name", "video_path", "video_640_path", "view_name", "view_code"]
    return any(token in ascii_clean(row.get(field) or "").lower() for field in fields)


def lsv_row_endswith_token(row: dict[str, Any], token: str) -> bool:
    token = token.lower()
    fields = ["clip_id", "video_path", "video_640_path", "view_code"]
    for field in fields:
        value = ascii_clean(row.get(field) or "").lower()
        stem = Path(value).stem
        if value == token or stem == token or value.endswith(f"_{token}") or stem.endswith(f"_{token}"):
            return True
    return False


def normalized_lsv_training_view_role(row: dict[str, Any]) -> str:
    raw_view_role = ascii_clean(row.get("view_role") or "").lower()
    view_name = ascii_clean(row.get("view_name") or "").lower()
    if raw_view_role == "fpv":
        return "fpv"
    if raw_view_role == "tpv" and lsv_row_has_token(row, "dji"):
        return "fpv"
    if raw_view_role == "multiview" and (lsv_row_endswith_token(row, "hd") or view_name == "head"):
        return "fpv"
    return raw_view_role


def lsv_specs(
    root: Path,
    max_rows: int | None = None,
    prefer_640: bool = True,
    allowed_view_roles: set[str] | None = None,
) -> list[ClipSpec]:
    rows = read_lsv_rows(root / "data" / "clips.parquet")
    specs: list[ClipSpec] = []
    selected_seen = 0
    for row in rows:
        if not bool(row.get("aligned")):
            continue
        view_role = normalized_lsv_training_view_role(row)
        if allowed_view_roles is not None and view_role not in allowed_view_roles:
            continue
        selected_seen += 1
        if max_rows is not None and selected_seen > max_rows:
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
        clip_id = ascii_clean(row.get("clip_id") or video_path.stem)
        protocol_id = ascii_clean(protocol.get("protocol_id") or row.get("protocol") or clip_id)
        steps = protocol.get("steps") or []
        total_steps = int(row["num_steps"]) if row.get("num_steps") is not None else len(steps) or None
        for step in steps:
            if step.get("demonstrated") is False:
                continue
            start = step.get("t_start")
            end = step.get("t_end")
            if start is None or end is None:
                continue
            step_text = step.get("text") or ""
            prompt_reagents = step.get("reagents_used") or step.get("reagents") or protocol.get("reagents")
            prompt_equipment = step.get("equipment_used") or step.get("equipment") or protocol.get("equipment")
            prompt_objects = step.get("expected_objects") or step.get("objects")
            prompt_template = choose_prompt_template(prompt_reagents, prompt_equipment, prompt_objects)
            prompt = compose_prompt(
                view_role=view_role,
                title=title,
                summary=summary,
                step_text=step_text,
                reagents=prompt_reagents,
                equipment=prompt_equipment,
                objects=prompt_objects,
                label=step_text,
                step_order=int(step["order"]) if step.get("order") is not None else None,
                total_steps=total_steps,
                prompt_template=prompt_template,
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
                prompt_template=prompt_template,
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


def round_down_4n_plus_1(frame_count: int) -> int:
    return round_down_division_plus_1(frame_count, 4)


def round_down_division_plus_1(frame_count: int, division_factor: int) -> int:
    if frame_count < 1:
        return 0
    if division_factor < 1:
        raise ValueError("division_factor must be >= 1")
    return frame_count - ((frame_count - 1) % division_factor)


def extraction_fps(duration_s: float, output_fps: float, target_num_frames: int) -> float:
    if duration_s <= 0:
        return output_fps
    if target_num_frames > 0 and duration_s * output_fps > target_num_frames:
        return max(1.0, target_num_frames / duration_s)
    return output_fps


def plan_frame_count(
    spec: ClipSpec,
    *,
    mode: str,
    output_fps: float,
    target_num_frames: int,
    min_bucket_frames: int,
    max_bucket_frames: int,
    discard_raw_frames_above: int,
    frame_division_factor: int = 4,
) -> tuple[FramePlan | None, str]:
    duration = spec.duration_s
    if duration <= 0:
        return None, "nonpositive_duration"
    raw_frames = int(math.floor(duration * output_fps + 1e-6))
    rounded_frames = round_down_division_plus_1(raw_frames, frame_division_factor)
    if mode == "fixed":
        target_frames = target_num_frames if target_num_frames > 0 else rounded_frames
        if target_frames <= 0:
            return None, "too_short"
        fps = extraction_fps(duration, output_fps, target_frames)
        return FramePlan(
            mode=mode,
            action="fixed",
            raw_frames_at_output_fps=raw_frames,
            rounded_frames=rounded_frames,
            frame_division_factor=frame_division_factor,
            target_frames=target_frames,
            output_fps=output_fps,
            extraction_fps=fps,
            extraction_duration_s=duration,
        ), ""

    if mode != "bucket":
        raise ValueError(f"Unsupported frame count mode: {mode}")
    if rounded_frames < min_bucket_frames:
        return None, "too_short"
    if rounded_frames <= max_bucket_frames:
        target_frames = rounded_frames
        action = "rounded_down"
    else:
        if discard_raw_frames_above > 0 and raw_frames > discard_raw_frames_above:
            return None, "too_long"
        target_frames = max_bucket_frames
        action = "capped_to_max"
    return FramePlan(
        mode=mode,
        action=action,
        raw_frames_at_output_fps=raw_frames,
        rounded_frames=rounded_frames,
        frame_division_factor=frame_division_factor,
        target_frames=target_frames,
        output_fps=output_fps,
        extraction_fps=output_fps,
        extraction_duration_s=target_frames / output_fps,
    ), ""


def scale_filter(output_width: int, output_height: int, scale_mode: str) -> str:
    if output_width <= 0 or output_height <= 0:
        return "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    if scale_mode == "stretch":
        return f"scale={output_width}:{output_height},setsar=1"
    if scale_mode == "crop":
        return f"scale={output_width}:{output_height}:force_original_aspect_ratio=increase,crop={output_width}:{output_height},setsar=1"
    if scale_mode != "pad":
        raise ValueError(f"Unsupported scale mode: {scale_mode}")
    return f"scale={output_width}:{output_height}:force_original_aspect_ratio=decrease,pad={output_width}:{output_height}:(ow-iw)/2:(oh-ih)/2,setsar=1"


def video_filter(plan: FramePlan, output_width: int, output_height: int, scale_mode: str) -> str:
    parts = [
        f"fps={plan.extraction_fps:.6f}",
        f"trim=end_frame={plan.target_frames}",
        "setpts=PTS-STARTPTS",
        scale_filter(output_width, output_height, scale_mode),
    ]
    return ",".join(parts)


def extract_clip(
    spec: ClipSpec,
    out_video: Path,
    out_image: Path,
    *,
    frame_plan: FramePlan,
    output_width: int,
    output_height: int,
    scale_mode: str,
    crf: int,
    overwrite: bool,
    dry_run: bool,
) -> None:
    out_video.parent.mkdir(parents=True, exist_ok=True)
    out_image.parent.mkdir(parents=True, exist_ok=True)
    if out_video.exists() and out_image.exists() and not overwrite:
        return
    ffmpeg = ffmpeg_path()
    video_cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y" if overwrite else "-n",
        "-ss",
        f"{spec.start_s:.3f}",
        "-t",
        f"{frame_plan.extraction_duration_s:.6f}",
        "-i",
        str(spec.source_video_path),
        "-an",
        "-vf",
        video_filter(frame_plan, output_width, output_height, scale_mode),
        "-frames:v",
        str(frame_plan.target_frames),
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


def metadata_row(
    spec: ClipSpec,
    clip_id: str,
    out_video: Path,
    out_image: Path,
    output_root: Path,
    frame_plan: FramePlan,
    *,
    output_width: int,
    output_height: int,
    scale_mode: str,
    conditioning_note: str = DEFAULT_CONDITIONING_NOTE,
) -> dict[str, Any]:
    clip_end_s = spec.start_s + frame_plan.extraction_duration_s
    return {
        "video": out_video.relative_to(output_root).as_posix(),
        "prompt": spec.prompt,
        "input_image": out_image.relative_to(output_root).as_posix(),
        "source_dataset": spec.source_dataset,
        "source_video_id": spec.source_video_id,
        "source_video_path": str(spec.source_video_path),
        "clip_id": clip_id,
        "clip_start_s": f"{spec.start_s:.3f}",
        "clip_end_s": f"{clip_end_s:.3f}",
        "source_step_end_s": f"{spec.end_s:.3f}",
        "clip_duration_s": f"{frame_plan.extraction_duration_s:.3f}",
        "source_step_duration_s": f"{spec.duration_s:.3f}",
        "raw_frames_at_output_fps": str(frame_plan.raw_frames_at_output_fps),
        "rounded_frames": str(frame_plan.rounded_frames),
        "rounded_4n_plus_1_frames": str(frame_plan.rounded_frames) if frame_plan.frame_division_factor == 4 else "",
        "rounded_8n_plus_1_frames": str(frame_plan.rounded_frames) if frame_plan.frame_division_factor == 8 else "",
        "frame_division_factor": str(frame_plan.frame_division_factor),
        "num_frames": str(frame_plan.target_frames),
        "processed_fps": f"{frame_plan.extraction_fps:.6f}",
        "output_width": str(output_width),
        "output_height": str(output_height),
        "scale_mode": scale_mode,
        "frame_count_mode": frame_plan.mode,
        "frame_bucket_action": frame_plan.action,
        "protocol_title": spec.protocol_title,
        "protocol_summary": spec.protocol_summary,
        "source_protocol_id": spec.source_protocol_id,
        "step_id": spec.step_id,
        "step_order": "" if spec.step_order is None else str(spec.step_order),
        "step_text": spec.step_text,
        "view_role": spec.view_role,
        "prompt_template": spec.prompt_template,
        "clip_label": spec.clip_label,
        "conditioning_note": conditioning_note,
    }


def extract_task(
    task: ExtractionTask,
    *,
    output_root: Path,
    output_width: int,
    output_height: int,
    scale_mode: str,
    crf: int,
    overwrite: bool,
    dry_run: bool,
    conditioning_note: str = DEFAULT_CONDITIONING_NOTE,
) -> dict[str, Any]:
    extract_clip(
        task.spec,
        task.out_video,
        task.out_image,
        frame_plan=task.frame_plan,
        output_width=output_width,
        output_height=output_height,
        scale_mode=scale_mode,
        crf=crf,
        overwrite=overwrite,
        dry_run=dry_run,
    )
    row = metadata_row(
        task.spec,
        task.clip_id,
        task.out_video,
        task.out_image,
        output_root,
        task.frame_plan,
        output_width=output_width,
        output_height=output_height,
        scale_mode=scale_mode,
        conditioning_note=conditioning_note,
    )
    row["_order"] = task.order
    return row


def extract_tasks(
    tasks: list[ExtractionTask],
    *,
    output_root: Path,
    output_width: int,
    output_height: int,
    scale_mode: str,
    crf: int,
    overwrite: bool,
    dry_run: bool,
    extract_workers: int,
    conditioning_note: str = DEFAULT_CONDITIONING_NOTE,
) -> list[dict[str, Any]]:
    if not tasks:
        return []
    if dry_run or extract_workers <= 1:
        rows = []
        total = len(tasks)
        for index, task in enumerate(tasks, start=1):
            rows.append(extract_task(
                task,
                output_root=output_root,
                output_width=output_width,
                output_height=output_height,
                scale_mode=scale_mode,
                crf=crf,
                overwrite=overwrite,
                conditioning_note=conditioning_note,
                dry_run=dry_run,
            ))
            if index == total or index % 100 == 0:
                print(f"Extracted {index}/{total} clips", flush=True)
        rows.sort(key=lambda row: int(row.pop("_order")))
        return rows

    rows = []
    total = len(tasks)
    print(f"Extracting {total} clips with {extract_workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=extract_workers) as executor:
        futures = [
            executor.submit(
                extract_task,
                task,
                output_root=output_root,
                output_width=output_width,
                output_height=output_height,
                scale_mode=scale_mode,
                crf=crf,
                overwrite=overwrite,
                conditioning_note=conditioning_note,
                dry_run=dry_run,
            )
            for task in tasks
        ]
        for index, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if index == total or index % 100 == 0:
                print(f"Extracted {index}/{total} clips", flush=True)
    rows.sort(key=lambda row: int(row.pop("_order")))
    return rows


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
        "source_step_end_s",
        "clip_duration_s",
        "source_step_duration_s",
        "raw_frames_at_output_fps",
        "rounded_frames",
        "rounded_4n_plus_1_frames",
        "rounded_8n_plus_1_frames",
        "frame_division_factor",
        "num_frames",
        "processed_fps",
        "output_width",
        "output_height",
        "scale_mode",
        "frame_count_mode",
        "frame_bucket_action",
        "protocol_title",
        "protocol_summary",
        "source_protocol_id",
        "step_id",
        "step_order",
        "step_text",
        "view_role",
        "prompt_template",
        "clip_label",
        "split",
        "conditioning_note",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_stats(
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    path: Path,
    split_stats: dict[str, Any],
    skipped_stats: dict[str, int],
) -> None:
    by_source: dict[str, int] = {}
    by_view: dict[str, int] = {}
    by_split: dict[str, int] = {}
    by_template: dict[str, int] = {}
    by_frame_count: dict[str, int] = {}
    by_frame_action: dict[str, int] = {}
    for row in rows:
        by_source[row["source_dataset"]] = by_source.get(row["source_dataset"], 0) + 1
        by_view[row["view_role"]] = by_view.get(row["view_role"], 0) + 1
        by_template[row["prompt_template"]] = by_template.get(row["prompt_template"], 0) + 1
        by_frame_count[row["num_frames"]] = by_frame_count.get(row["num_frames"], 0) + 1
        by_frame_action[row["frame_bucket_action"]] = by_frame_action.get(row["frame_bucket_action"], 0) + 1
        by_split[row["split"]] = by_split.get(row["split"], 0) + 1
    discard_raw_frames_above = args.discard_raw_frames_above
    if args.frame_count_mode == "bucket" and discard_raw_frames_above <= 0:
        discard_raw_frames_above = args.max_bucket_frames * args.discard_raw_frame_multiple
    stats = {
        "num_clips": len(rows),
        "skipped": skipped_stats,
        "by_source_dataset": by_source,
        "by_view_role": by_view,
        "by_prompt_template": by_template,
        "by_frame_count": by_frame_count,
        "by_frame_bucket_action": by_frame_action,
        "by_split": by_split,
        "split": split_stats,
        "output_root": str(args.output_root),
        "window_duration": args.window_duration,
        "window_overlap": args.window_overlap,
        "output_fps": args.output_fps,
        "output_width": args.output_width,
        "frame_division_factor": args.frame_division_factor,
        "output_height": args.output_height,
        "scale_mode": args.scale_mode,
        "frame_count_mode": args.frame_count_mode,
        "target_num_frames": args.target_num_frames,
        "min_bucket_frames": args.min_bucket_frames,
        "max_bucket_frames": args.max_bucket_frames,
        "discard_raw_frames_above": discard_raw_frames_above,
        "lsv_view_roles": args.lsv_view_roles,
        "first_frame_conditioning": True,
    }
    path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finebio-root", type=Path, default=default_finebio_root())
    parser.add_argument("--lsv-root", type=Path, default=default_lsv_root())
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--sources", default="finebio,lsv", help="Comma-separated: finebio,lsv")
    parser.add_argument("--max-finebio-videos", type=int, default=None)
    parser.add_argument("--max-lsv-rows", type=int, default=None)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--min-duration", type=float, default=1.0)
    parser.add_argument("--window-duration", type=float, default=0.0, help="Split long annotation steps into training windows; use 0 to keep one protocol step per clip.")
    parser.add_argument("--window-overlap", type=float, default=0.0)
    parser.add_argument("--output-fps", type=float, default=8.0)
    parser.add_argument("--output-width", type=int, default=832)
    parser.add_argument("--output-height", type=int, default=480)
    parser.add_argument("--scale-mode", choices=["pad", "crop", "stretch"], default="pad")
    parser.add_argument("--frame-division-factor", type=int, default=4, help="Round bucketed clips down to division_factor*n+1 frames. Wan uses 4; LTX-Video uses 8.")
    parser.add_argument("--frame-count-mode", choices=["fixed", "bucket"], default="fixed")
    parser.add_argument("--target-num-frames", type=int, default=49, help="Fixed-mode target frame count; bucket mode ignores this.")
    parser.add_argument("--min-bucket-frames", type=int, default=17)
    parser.add_argument("--max-bucket-frames", type=int, default=241)
    parser.add_argument("--discard-raw-frames-above", type=int, default=0, help="Bucket mode: discard clips with raw output-fps frames above this value. 0 uses max_bucket_frames * discard_raw_frame_multiple.")
    parser.add_argument("--discard-raw-frame-multiple", type=int, default=4, help="Bucket mode default too-long cutoff multiplier when --discard-raw-frames-above is 0.")
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--extract-workers", type=int, default=1, help="Number of parallel clip extraction workers. 1 keeps the original sequential behavior.")
    parser.add_argument("--conditioning-note", default=DEFAULT_CONDITIONING_NOTE, help="Audit note stored in each metadata row.")
    parser.add_argument("--prefer-lsv-640", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lsv-view-roles", default="fpv", help="Comma-separated normalized LSV training view roles to include. The default fpv includes native fpv, DJI tpv clips, and multiview HD/head clips; use 'all' to disable filtering.")
    parser.add_argument("--test-fraction", type=float, default=0.1, help="Fraction of source groups assigned to metadata_test.csv.")
    parser.add_argument("--split-seed", default="biolab-wan-lora-v1")
    parser.add_argument("--split-group-fields", default="source_dataset,source_video_id", help="Comma-separated metadata fields used to keep train/test groups disjoint.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--clean-output", action="store_true", help="Remove --output-root before writing new clips.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.clean_output and args.output_root.exists() and not args.dry_run:
        shutil.rmtree(args.output_root)
    wanted = {item.strip().lower() for item in args.sources.split(",") if item.strip()}
    specs: list[ClipSpec] = []
    if "finebio" in wanted:
        specs.extend(finebio_specs(args.finebio_root, max_videos=args.max_finebio_videos))
    if "lsv" in wanted:
        lsv_view_roles = None if args.lsv_view_roles.strip().lower() == "all" else parse_list_arg(args.lsv_view_roles)
        specs.extend(lsv_specs(
            args.lsv_root,
            max_rows=args.max_lsv_rows,
            prefer_640=args.prefer_lsv_640,
            allowed_view_roles=lsv_view_roles,
        ))
    if not specs:
        raise RuntimeError("No clip specs found. Check dataset roots and filters.")

    if args.output_fps <= 0:
        raise ValueError("--output-fps must be positive.")
    if args.frame_division_factor < 1:
        raise ValueError("--frame-division-factor must be >= 1.")
    if args.frame_count_mode == "bucket":
        if args.min_bucket_frames < 1 or (args.min_bucket_frames - 1) % args.frame_division_factor != 0:
            raise ValueError(f"--min-bucket-frames must be {args.frame_division_factor}n+1.")
        if args.max_bucket_frames < args.min_bucket_frames or (args.max_bucket_frames - 1) % args.frame_division_factor != 0:
            raise ValueError(f"--max-bucket-frames must be {args.frame_division_factor}n+1 and >= --min-bucket-frames.")
    discard_raw_frames_above = args.discard_raw_frames_above
    if args.frame_count_mode == "bucket" and discard_raw_frames_above <= 0:
        discard_raw_frames_above = args.max_bucket_frames * args.discard_raw_frame_multiple

    tasks: list[ExtractionTask] = []
    skipped_stats: dict[str, int] = {}
    emitted = 0
    output_root = args.output_root
    for spec in specs:
        if spec.end_s <= spec.start_s:
            skipped_stats["nonpositive_duration"] = skipped_stats.get("nonpositive_duration", 0) + 1
            continue
        for window_spec, part_index in split_windows(
            spec,
            window_duration=args.window_duration,
            window_overlap=args.window_overlap,
            min_duration=args.min_duration,
        ):
            frame_plan, skip_reason = plan_frame_count(
                window_spec,
                mode=args.frame_count_mode,
                output_fps=args.output_fps,
                target_num_frames=args.target_num_frames,
                min_bucket_frames=args.min_bucket_frames,
                max_bucket_frames=args.max_bucket_frames,
                discard_raw_frames_above=discard_raw_frames_above,
                frame_division_factor=args.frame_division_factor,
            )
            if frame_plan is None:
                skipped_stats[skip_reason] = skipped_stats.get(skip_reason, 0) + 1
                continue
            if args.max_clips is not None and emitted >= args.max_clips:
                break
            clip_id = stable_clip_id(window_spec, part_index)
            out_video = output_root / "videos" / window_spec.source_dataset / f"{clip_id}.mp4"
            out_image = output_root / "input_images" / window_spec.source_dataset / f"{clip_id}.jpg"
            tasks.append(ExtractionTask(
                order=emitted,
                spec=window_spec,
                clip_id=clip_id,
                out_video=out_video,
                out_image=out_image,
                frame_plan=frame_plan,
            ))
            emitted += 1
        if args.max_clips is not None and emitted >= args.max_clips:
            break

    if args.extract_workers < 1:
        raise ValueError("--extract-workers must be >= 1.")
    rows = extract_tasks(
        tasks,
        output_root=output_root,
        output_width=args.output_width,
        output_height=args.output_height,
        scale_mode=args.scale_mode,
        crf=args.crf,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        conditioning_note=args.conditioning_note,
        extract_workers=args.extract_workers,
    )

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
        write_stats(rows, args, output_root / "stats.json", split_stats, skipped_stats)
    print(f"Prepared {len(rows)} clips at {output_root}")
    if skipped_stats:
        print(f"Skipped: {json.dumps(skipped_stats, sort_keys=True)}")
    print(f"Metadata: {output_root / 'metadata.csv'}")
    print(f"Train metadata: {output_root / 'metadata_train.csv'} ({len(train_rows)} rows)")
    print(f"Test metadata: {output_root / 'metadata_test.csv'} ({len(test_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
