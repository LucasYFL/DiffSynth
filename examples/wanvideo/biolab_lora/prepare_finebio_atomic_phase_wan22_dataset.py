#!/usr/bin/env python3
"""Adapt the verified 16-FPS FineBio atomic-phase dataset for Wan2.2 training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE_PROJECT = Path(
    "/workspace/yifu/code/LTX-2/projects/"
    "i2v-finebio-atomic-phase-16fps-ltx23-20260723"
)
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "data/finebio_atomic_phase_wan22_16fps_512x384"
POLICY_VERSION = "finebio-complete-atomic-phase-min5-16fps-v1"
WIDTH = 512
HEIGHT = 384
FPS = 16.0
SPLITS = ("train", "test")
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
    "prompt_sha256",
    "policy_version",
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


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def source_rows(source_project: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dataset = source_project / "dataset"
    prepared_path = source_project / "PREPARED.json"
    verified_path = source_project / "VERIFIED.json"
    required = [prepared_path, verified_path]
    required.extend(dataset / f"{split}.jsonl" for split in SPLITS)
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing source inputs: " + ", ".join(map(str, missing)))

    prepared = read_json(prepared_path)
    verified = read_json(verified_path)
    errors: list[str] = []
    if prepared.get("policy_version") != POLICY_VERSION:
        errors.append("source PREPARED policy mismatch")
    if verified.get("policy_version") != POLICY_VERSION:
        errors.append("source VERIFIED policy mismatch")
    if verified.get("all_media_present") is not True:
        errors.append("source media are not marked complete")
    if verified.get("frame_counts_exact") is not True:
        errors.append("source frame counts are not marked exact")
    if verified.get("dimensions") != [WIDTH, HEIGHT]:
        errors.append(f"source dimensions are not {WIDTH}x{HEIGHT}")
    if abs(float(verified.get("fps", 0.0)) - FPS) > 0.001:
        errors.append(f"source FPS is not {FPS}")

    rows: list[dict[str, Any]] = []
    source_hashes: dict[str, str] = {}
    for split in SPLITS:
        path = dataset / f"{split}.jsonl"
        source_hashes[split] = sha256_file(path)
        split_rows = read_jsonl(path)
        expected = int(prepared["counts"][split])
        if len(split_rows) != expected:
            errors.append(f"{split}: found {len(split_rows)} rows, expected {expected}")
        for row in split_rows:
            clip_id = str(row.get("clip_id", "unknown"))
            prompt = str(row.get("caption", ""))
            if row.get("split") != split:
                errors.append(f"{clip_id}: split mismatch")
            if row.get("policy_version") != POLICY_VERSION:
                errors.append(f"{clip_id}: policy mismatch")
            if not prompt:
                errors.append(f"{clip_id}: empty prompt")
            if row.get("caption_sha256") != sha256_text(prompt):
                errors.append(f"{clip_id}: prompt hash mismatch")
            frames = int(row.get("num_frames", 0))
            if frames < 81 or (frames - 1) % 16:
                errors.append(f"{clip_id}: invalid full-clip frame count {frames}")
            if abs(float(row.get("encoded_fps", 0.0)) - FPS) > 0.001:
                errors.append(f"{clip_id}: FPS mismatch")
            for key in ("video", "input_image"):
                if not Path(row.get(key, "")).is_file():
                    errors.append(f"{clip_id}: missing {key}")
            rows.append(row)

    clip_ids = [str(row["clip_id"]) for row in rows]
    if len(set(clip_ids)) != len(clip_ids):
        errors.append("duplicate clip IDs")
    train_groups = {
        str(row["source_video_id"]) for row in rows if row["split"] == "train"
    }
    test_groups = {
        str(row["source_video_id"]) for row in rows if row["split"] == "test"
    }
    if train_groups & test_groups:
        errors.append("source-video leakage between train and test")
    if len(rows) != int(prepared["clips"]):
        errors.append(f"found {len(rows)} total rows, expected {prepared['clips']}")
    if errors:
        raise ValueError("; ".join(errors[:30]))
    return rows, {
        "prepared_sha256": sha256_file(prepared_path),
        "verified_sha256": sha256_file(verified_path),
        "source_jsonl_sha256": source_hashes,
    }


def adapted_row(row: dict[str, Any]) -> dict[str, str]:
    prompt = str(row["caption"])
    return {
        "video": str(Path(row["video"]).resolve()),
        "prompt": prompt,
        "input_image": str(Path(row["input_image"]).resolve()),
        "clip_id": str(row["clip_id"]),
        "split": str(row["split"]),
        "source_video_id": str(row["source_video_id"]),
        "source_protocol_id": str(row["source_protocol_id"]),
        "step_id": str(row["step_id"]),
        "step_order": str(row["step_order"]),
        "phase_index": str(row["phase_index"]),
        "phase_count": str(row["phase_count"]),
        "num_frames": str(int(row["num_frames"])),
        "processed_fps": f"{float(row['encoded_fps']):.1f}",
        "output_width": str(WIDTH),
        "output_height": str(HEIGHT),
        "prompt_sha256": sha256_text(prompt),
        "policy_version": str(row["policy_version"]),
    }


def probe_video(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(Fraction(stream["r_frame_rate"])),
        "frames": int(stream["nb_read_frames"]),
    }


def probe_indices(total: int, count: int) -> list[int]:
    if count <= 0:
        return []
    if count == 1:
        return [0]
    if count >= total:
        return list(range(total))
    return sorted({round(index * (total - 1) / (count - 1)) for index in range(count)})


def verify_probes(rows: list[dict[str, Any]], count: int) -> int:
    selected = probe_indices(len(rows), count)
    for index in selected:
        row = rows[index]
        actual = probe_video(Path(row["video"]))
        expected = {
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "frames": int(row["num_frames"]),
        }
        if actual != expected:
            raise ValueError(
                f"{row['clip_id']}: media mismatch; expected={expected}, actual={actual}"
            )
    return len(selected)


def expected_output(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [adapted_row(row) for row in rows]


def stats_payload(
    rows: list[dict[str, Any]],
    source_project: Path,
    hashes: dict[str, Any],
    probed_videos: int,
) -> dict[str, Any]:
    prompts_digest = hashlib.sha256()
    for row in rows:
        prompts_digest.update(str(row["clip_id"]).encode())
        prompts_digest.update(b"\0")
        prompts_digest.update(str(row["caption_sha256"]).encode())
        prompts_digest.update(b"\n")
    return {
        "adapter": "FineBio atomic-phase to DiffSynth Wan2.2 I2V",
        "source_project": str(source_project),
        "policy_version": POLICY_VERSION,
        "media_reencoded": False,
        "prompt_mapping": "source caption -> Wan prompt, byte-identical",
        "resolution": [WIDTH, HEIGHT],
        "fps": FPS,
        "clips": len(rows),
        "clips_by_split": dict(Counter(str(row["split"]) for row in rows)),
        "source_videos_by_split": {
            split: len(
                {
                    str(row["source_video_id"])
                    for row in rows
                    if row["split"] == split
                }
            )
            for split in SPLITS
        },
        "frame_buckets": dict(
            sorted(
                (str(frames), count)
                for frames, count in Counter(int(row["num_frames"]) for row in rows).items()
            )
        ),
        "min_num_frames": min(int(row["num_frames"]) for row in rows),
        "max_num_frames": max(int(row["num_frames"]) for row in rows),
        "prompt_set_sha256": prompts_digest.hexdigest(),
        "probed_videos": probed_videos,
        **hashes,
    }


def verify_output(
    output_root: Path,
    expected: list[dict[str, str]],
    stats: dict[str, Any],
) -> None:
    for split in (*SPLITS, "all"):
        name = "metadata.csv" if split == "all" else f"metadata_{split}.csv"
        path = output_root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8", newline="") as handle:
            actual = list(csv.DictReader(handle))
        wanted = expected if split == "all" else [
            row for row in expected if row["split"] == split
        ]
        if actual != wanted:
            raise ValueError(f"{path}: adapted metadata drift")
    if read_json(output_root / "stats.json") != stats:
        raise ValueError("stats.json drift")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("prepare", "verify"), default="prepare")
    parser.add_argument("--source-project", type=path_arg, default=DEFAULT_SOURCE_PROJECT)
    parser.add_argument("--output-root", type=path_arg, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--probe-count",
        type=int,
        default=24,
        help="Deterministically ffprobe this many source clips; 0 disables probing.",
    )
    args = parser.parse_args()

    rows, hashes = source_rows(args.source_project)
    expected = expected_output(rows)
    probed = verify_probes(rows, args.probe_count)
    stats = stats_payload(rows, args.source_project, hashes, probed)
    if args.action == "prepare":
        write_csv(args.output_root / "metadata.csv", expected)
        for split in SPLITS:
            write_csv(
                args.output_root / f"metadata_{split}.csv",
                [row for row in expected if row["split"] == split],
            )
        write_json(args.output_root / "stats.json", stats)
    verify_output(args.output_root, expected, stats)
    print(
        f"Verified {len(rows)} clips ({stats['clips_by_split']}) at "
        f"{WIDTH}x{HEIGHT}, {FPS:g} FPS; max {stats['max_num_frames']} frames; "
        f"probed {probed} videos."
    )


if __name__ == "__main__":
    main()
