#!/usr/bin/env python3
"""Regenerate the frozen 20-sample FineBio evaluation media under data/.

The historical LTX evaluation manifest is retained as the sample-selection
authority, while its deleted media paths are rebased to a durable data root.
Clips are replanned and materialized from the original FineBio source videos
with the preserved LTX planner and extraction recipe.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[3]
LTX_REPO = Path("/workspace/yifu/code/LTX-2")
FROZEN_COMPARISON = LTX_REPO / "outputs/finebio_atomic_phase_16fps_base_vs_lora"
FROZEN_MANIFEST = FROZEN_COMPARISON / "manifest.json"
FROZEN_VERIFICATION = FROZEN_COMPARISON / "verification.json"
LEGACY_PLANNER = LTX_REPO / "scripts/finebio_atomic_phase_data_prep.py"
DATA_ROOT = Path("/workspace/yifu/data")
CURRENT_DATASET = DATA_ROOT / (
    "finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1"
)
SPLIT_AUTHORITY = CURRENT_DATASET / "metadata.csv"
SOURCE_RECEIPTS = CURRENT_DATASET / ".source_receipts"
SOURCE_MEDIA_AUTHORITY = CURRENT_DATASET / "source_media_sha256.jsonl"
SHARED_PREPARER = REPO / "examples/wanvideo/biolab_lora/prepare_biolab_wan_dataset.py"
ATOMIC_ANNOTATIONS = Path(
    "/workspace/yifu/code/FineBio/atomic_operation_detection/"
    "actionformer2/data/annotations/annotation_all.json"
)
DEFAULT_OUTPUT = DATA_ROOT / (
    "finebio_atomic_phase_ltx23_frozen_eval_20_16fps_512x384_v1"
)
FFMPEG = Path(shutil.which("ffmpeg") or "/missing/ffmpeg")
FFPROBE = Path(shutil.which("ffprobe") or "/missing/ffprobe")
EXPECTED_SHA256 = {
    FROZEN_MANIFEST: "596ff36022a62d8c75b3834539e5b05e60879ba9f669f7d8822220dd681e1cfd",
    FROZEN_VERIFICATION: "2255e667544c7fe63b2232d0bf9fb69770bde178860044e52606d08ffb54af81",
    LEGACY_PLANNER: "977083b2cb12e2c7e73a52e97448a6a6ead7c8c09d6ba392869b930fd94189c1",
    SPLIT_AUTHORITY: "ec1494eeb2021d60c7c69e780ce1b076ab1708d4a3cda73d24ee0adeb2eb3627",
    SOURCE_MEDIA_AUTHORITY: "06602e38cff1b68940b3a1003294b5784959a7052ccc0fa90b8ce1a8952ab31b",
    SHARED_PREPARER: "69cae9d01f01ee0fabfff3544cacf7a6adfd2e8bfe70af571da058b432a7b197",
    ATOMIC_ANNOTATIONS: "9d16f1aac8f532db159976f5c3b58620517cbe405efceaca3ec6f329678499c3",
    FFMPEG: "ed16af623947494a72e284b6eb8ff225f2da22b38b5d5069c2fd4b4ba3384e41",
    FFPROBE: "272f6ebc634a63d9c8b4ca68e964119d980f25154e5aa2c35e5487da48e9a58f",
}
EXPECTED_ROWS = 20
EXPECTED_SPLITS = {"train": 10, "test": 10}
WIDTH = 512
HEIGHT = 384
FPS = 16.0
POLICY_VERSION = "finebio-ltx23-frozen-eval-media-recovery-v1"
LEGACY_VERIFICATION_SHA256 = (
    "1f68e63c08d5c20cac76b7b2895c8fae2b80f83eff2fb6fab59e69e3abcedf33"
)
FFMPEG_VERSION = (
    "ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023 the FFmpeg developers"
)
FFPROBE_VERSION = (
    "ffprobe version 6.1.1-3ubuntu5 Copyright (c) 2007-2023 the FFmpeg developers"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(16 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_json(path: Path, payload: Any) -> None:
    atomic_write(
        path,
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    atomic_write(
        path,
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
    )


def validate_output_root(path: Path) -> Path:
    output = path.expanduser().resolve()
    data_root = DATA_ROOT.resolve()
    if output == data_root or not output.is_relative_to(data_root):
        raise ValueError(f"Recovery output must be a child of {data_root}: {output}")
    return output


def recovery_owned(output: Path) -> bool:
    verification = output / "verification.json"
    if not verification.is_file() or verification.is_symlink():
        return False
    try:
        return read_json(verification).get("policy_version") == POLICY_VERSION
    except (OSError, ValueError, TypeError):
        return False


def validate_owned_layout(output: Path) -> None:
    allowed = {
        ".recovery.lock",
        "dataset_plan.jsonl",
        "input_images",
        "manifest.json",
        "media_sha256.jsonl",
        "regeneration_failures.json",
        "split_groups.json",
        "verification.json",
        "videos",
    }
    unexpected = sorted(
        path.name for path in output.iterdir() if path.name not in allowed
    )
    if unexpected:
        raise ValueError(f"Unexpected entries in recovery root: {unexpected}")
    for name in ("input_images", "videos"):
        path = output / name
        if path.exists() and (path.is_symlink() or not path.is_dir()):
            raise ValueError(f"Unsafe recovery directory: {path}")


@contextmanager
def recovery_lock(output: Path, *, exclusive: bool):
    if not output.is_dir():
        if not exclusive:
            raise FileNotFoundError(output)
        output.mkdir(parents=True, exist_ok=False)
    if output.is_symlink():
        raise ValueError(f"Recovery root cannot be a symlink: {output}")
    lock_path = output / ".recovery.lock"
    with lock_path.open("a+", encoding="utf-8") as handle:
        operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        try:
            fcntl.flock(handle, operation | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another recovery process holds {lock_path}") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def load_legacy_planner():
    spec = importlib.util.spec_from_file_location(
        "_finebio_ltx23_frozen_recovery", LEGACY_PLANNER
    )
    if spec is None or spec.loader is None:
        raise ImportError(LEGACY_PLANNER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def validate_authorities() -> list[dict[str, Any]]:
    for path, expected in EXPECTED_SHA256.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"Immutable recovery authority drifted: {path}: {actual}")
    verification = read_json(FROZEN_VERIFICATION)
    if verification.get("complete") is not True or verification.get("errors"):
        raise ValueError("Frozen LTX selection is not verified")
    rows = read_json(FROZEN_MANIFEST)
    if (
        len(rows) != EXPECTED_ROWS
        or len({row["clip_id"] for row in rows}) != EXPECTED_ROWS
    ):
        raise ValueError("Frozen manifest must contain 20 unique clips")
    counts = {
        split: sum(row["split"] == split for row in rows) for split in EXPECTED_SPLITS
    }
    if counts != EXPECTED_SPLITS:
        raise ValueError(f"Frozen split counts drifted: {counts}")
    for row in rows:
        if row["prompt_sha256"] != sha256_text(row["prompt"]):
            raise ValueError(f"Prompt hash mismatch: {row['clip_id']}")
    return rows


def split_groups() -> dict[str, list[str]]:
    groups = {split: set() for split in EXPECTED_SPLITS}
    with SPLIT_AUTHORITY.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            groups[row["split"]].add(row["source_video_id"])
    actual = {split: len(values) for split, values in groups.items()}
    if actual != {"train": 201, "test": 25}:
        raise ValueError(f"Source-level frozen split drifted: {actual}")
    if groups["train"] & groups["test"]:
        raise ValueError("Source-level train/test groups overlap")
    return {split: sorted(values) for split, values in groups.items()}


def replay_selected_plan(
    legacy, frozen_rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, list[str]], dict[str, Any]]:
    groups = split_groups()
    with tempfile.TemporaryDirectory(prefix="finebio-ltx23-split-") as temporary:
        split_root = Path(temporary)
        for split, source_ids in groups.items():
            write_jsonl(
                split_root / f"{split}.jsonl",
                [{"source_video_id": source_id} for source_id in source_ids],
            )
        planner_args = argparse.Namespace(
            finebio_root=legacy.FINEBIO_ROOT,
            annotation_json=legacy.ANNOTATION_JSON,
            split_root=split_root,
            run_dir=Path(temporary) / "unused",
        )
        all_rows, _, stats = legacy.plan_dataset(planner_args)
    by_id = {row["clip_id"]: row for row in all_rows}
    selected: list[dict[str, Any]] = []
    for frozen in frozen_rows:
        clip_id = frozen["clip_id"]
        if clip_id not in by_id:
            raise ValueError(f"Frozen clip was not reproduced by planner: {clip_id}")
        planned = by_id[clip_id]
        expected = {
            "split": frozen["split"],
            "source_video_id": frozen["source_video_id"],
            "phase_index": frozen["phase_index"],
            "phase_count": frozen["phase_count"],
            "num_frames": frozen["num_frames"],
            "caption": frozen["prompt"],
            "caption_sha256": frozen["prompt_sha256"],
        }
        bad = {
            key: (planned.get(key), value)
            for key, value in expected.items()
            if planned.get(key) != value
        }
        if len(planned["atomic_actions"]) != int(frozen["atomic_actions"]):
            bad["atomic_actions"] = (
                len(planned["atomic_actions"]),
                frozen["atomic_actions"],
            )
        if bad:
            raise ValueError(f"Planner replay mismatch for {clip_id}: {bad}")
        selected.append(planned)
    return selected, groups, stats


def validate_raw_sources(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    authority_rows = read_jsonl(SOURCE_MEDIA_AUTHORITY)
    authority = {row["source_video_id"]: row for row in authority_rows}
    if len(authority) != len(authority_rows):
        raise ValueError("Source-media authority contains duplicate IDs")
    results = []
    by_source = {
        row["source_video_id"]: Path(row["source_video_path"]) for row in selected
    }
    for source_id, source_path in sorted(by_source.items()):
        receipt_path = SOURCE_RECEIPTS / f"{source_id}.json"
        if source_id not in authority or not receipt_path.is_file():
            raise FileNotFoundError(receipt_path)
        receipt = read_json(receipt_path)
        if receipt != authority[source_id]:
            raise ValueError(
                f"Mutable source receipt differs from pinned authority: {source_id}"
            )
        if source_path.is_symlink() or not source_path.is_file():
            raise FileNotFoundError(source_path)
        if source_path.resolve() != Path(receipt["source_video_path"]).resolve():
            raise ValueError(f"Raw FineBio source path mismatch: {source_id}")
        actual = sha256_file(source_path)
        if actual != receipt[
            "source_video_sha256"
        ] or source_path.stat().st_size != int(receipt["file_size_bytes"]):
            raise ValueError(f"Raw FineBio source hash/size mismatch: {source_id}")
        results.append(
            {
                "source_video_id": source_id,
                "path": str(source_path.resolve()),
                "sha256": actual,
                "source_full_pts_sha256": receipt["source_full_pts_sha256"],
                "size_bytes": source_path.stat().st_size,
            }
        )
    return results


def expected_manifest(
    output: Path,
    frozen_rows: list[dict[str, Any]],
    selected: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    plan = {row["clip_id"]: row for row in selected}
    result = []
    for frozen in frozen_rows:
        current = dict(frozen)
        row = plan[frozen["clip_id"]]
        current["ground_truth"] = str((output / row["video"]).resolve())
        current["input_image"] = str((output / row["input_image"]).resolve())
        result.append(current)
    return result


def probe_video(path: Path) -> dict[str, Any]:
    command = [
        str(FFPROBE),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=codec_name,codec_tag_string,pix_fmt,width,height,r_frame_rate,nb_read_frames",
        "-of",
        "json",
        str(path),
    ]
    return json.loads(subprocess.check_output(command, text=True))["streams"][0]


def frame_zero_jpeg(path: Path) -> bytes:
    return subprocess.check_output(
        [
            str(FFMPEG),
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "pipe:1",
        ]
    )


def verify_media(
    output: Path,
    manifest: list[dict[str, Any]],
    recorded_media: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    from PIL import Image

    output = output.resolve()
    results = []
    for row in manifest:
        video = Path(row["ground_truth"])
        image = Path(row["input_image"])
        for path in (video, image):
            if path.is_symlink() or not path.is_file():
                raise ValueError(
                    f"Recovered media must be a regular non-symlink file: {path}"
                )
            resolved = path.resolve()
            if resolved != path or not resolved.is_relative_to(output):
                raise ValueError(
                    f"Recovered path escapes data root: {row['clip_id']}: {path}"
                )
        probe = probe_video(video)
        expected_probe = {
            "codec_name": "h264",
            "codec_tag_string": "avc1",
            "pix_fmt": "yuv420p",
            "width": WIDTH,
            "height": HEIGHT,
            "nb_read_frames": str(row["num_frames"]),
        }
        bad = {
            key: (probe.get(key), value)
            for key, value in expected_probe.items()
            if probe.get(key) != value
        }
        if float(Fraction(probe["r_frame_rate"])) != FPS:
            bad["r_frame_rate"] = (probe["r_frame_rate"], FPS)
        with Image.open(image) as handle:
            if handle.size != (WIDTH, HEIGHT) or handle.format != "JPEG":
                bad["input_image"] = (
                    (handle.size, handle.format),
                    ((WIDTH, HEIGHT), "JPEG"),
                )
        image_hash = sha256_file(image)
        replay_hash = hashlib.sha256(frame_zero_jpeg(video)).hexdigest()
        if replay_hash != image_hash:
            bad["frame_zero_jpeg_sha256"] = (replay_hash, image_hash)
        if bad:
            raise ValueError(f"Recovered media mismatch for {row['clip_id']}: {bad}")
        current = {
            "clip_id": row["clip_id"],
            "video": str(video),
            "video_sha256": sha256_file(video),
            "video_size_bytes": video.stat().st_size,
            "input_image": str(image),
            "input_image_sha256": image_hash,
            "input_image_size_bytes": image.stat().st_size,
            "probe": probe,
        }
        if recorded_media is not None and current != recorded_media.get(row["clip_id"]):
            raise ValueError(f"Recovered media hash/probe drift: {row['clip_id']}")
        results.append(current)
    return results


def tool_version(path: Path) -> str:
    return subprocess.check_output([str(path), "-version"], text=True).splitlines()[0]


def recovery_payload(
    output: Path,
    raw_sources: list[dict[str, Any]],
    planner_stats: dict[str, Any],
) -> dict[str, Any]:
    return {
        "complete": True,
        "errors": [],
        "policy_version": POLICY_VERSION,
        "artifact_origin": "regenerated_from_hash_verified_original_sources",
        "historical_output_byte_identity": "unverifiable_deleted_outputs_had_no_recorded_hashes",
        "samples": EXPECTED_SPLITS,
        "videos": {"ground_truth": EXPECTED_ROWS},
        "dimensions": [WIDTH, HEIGHT],
        "fps": FPS,
        "planner_rows_replayed": int(planner_stats["clips"]),
        "selected_rows": EXPECTED_ROWS,
        "authorities_sha256": {
            str(path): digest for path, digest in EXPECTED_SHA256.items()
        },
        "dataset_plan_sha256": sha256_file(output / "dataset_plan.jsonl"),
        "split_groups_sha256": sha256_file(output / "split_groups.json"),
        "manifest_sha256": sha256_file(output / "manifest.json"),
        "media_sha256_sha256": sha256_file(output / "media_sha256.jsonl"),
        "raw_sources": raw_sources,
        "toolchain": {
            "ffmpeg": {
                "path": str(FFMPEG),
                "sha256": EXPECTED_SHA256[FFMPEG],
                "version": FFMPEG_VERSION,
            },
            "ffprobe": {
                "path": str(FFPROBE),
                "sha256": EXPECTED_SHA256[FFPROBE],
                "version": FFPROBE_VERSION,
            },
        },
        "extraction": {
            "implementation": str(LEGACY_PLANNER),
            "fps": FPS,
            "dimensions": [WIDTH, HEIGHT],
            "codec": "libx264",
            "preset": "veryfast",
            "crf": 15,
            "pixel_format": "yuv420p",
            "conditioning_image": "byte-exact ffmpeg q:v 2 replay of encoded ground-truth frame zero",
            "frame_zero_jpeg_exact_replay": True,
            "regular_files_only": True,
        },
    }


def materialize_one(legacy, row: dict[str, Any], output: Path) -> None:
    with tempfile.TemporaryDirectory(
        prefix=f".recover-{row['clip_id']}-", dir=output
    ) as temporary:
        temporary_root = Path(temporary)
        legacy._extract_one(row, temporary_root, overwrite=True)
        for field in ("video", "input_image"):
            source = temporary_root / row[field]
            destination = output / row[field]
            if not source.is_file() or source.is_symlink():
                raise ValueError(f"Temporary extraction failed: {source}")
            current = output
            for component in destination.relative_to(output).parts[:-1]:
                current = current / component
                if current.exists() and current.is_symlink():
                    raise ValueError(
                        f"Recovered media directory is a symlink: {current}"
                    )
                current.mkdir(exist_ok=True)
                if current.is_symlink() or not current.is_dir():
                    raise ValueError(f"Unsafe recovered media directory: {current}")
            os.replace(source, destination)


def regenerate(args: argparse.Namespace) -> None:
    output = validate_output_root(args.output)
    entries = [path for path in output.iterdir() if path.name != ".recovery.lock"]
    if entries and not recovery_owned(output):
        raise ValueError(
            f"Refusing non-empty recovery root without owned provenance: {output}"
        )
    if entries:
        validate_owned_layout(output)
    if entries and not args.overwrite:
        verify(args)
        print(f"Recovered dataset is already verified: {output}")
        return
    frozen_rows = validate_authorities()
    legacy = load_legacy_planner()
    selected, groups, stats = replay_selected_plan(legacy, frozen_rows)
    raw_sources = validate_raw_sources(selected)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(materialize_one, legacy, row, output): row["clip_id"]
            for row in selected
        }
        for future in as_completed(futures):
            clip_id = futures[future]
            try:
                future.result()
                print(f"materialized {clip_id}")
            except Exception as error:  # noqa: BLE001
                failures.append({"clip_id": clip_id, "error": repr(error)})
    if failures:
        write_json(output / "regeneration_failures.json", failures)
        raise RuntimeError(f"{len(failures)} recovered media jobs failed")
    manifest = expected_manifest(output, frozen_rows, selected)
    media = verify_media(output, manifest)
    write_jsonl(output / "dataset_plan.jsonl", selected)
    write_json(output / "split_groups.json", groups)
    write_json(output / "manifest.json", manifest)
    write_jsonl(output / "media_sha256.jsonl", media)
    recovery = recovery_payload(output, raw_sources, stats)
    write_json(output / "verification.json", recovery)
    print(json.dumps(recovery, indent=2))


def verified_inputs(
    output: Path,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, list[str]],
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    validate_owned_layout(output)
    frozen_rows = validate_authorities()
    legacy = load_legacy_planner()
    selected, groups, stats = replay_selected_plan(legacy, frozen_rows)
    raw_sources = validate_raw_sources(selected)
    manifest_path = output / "manifest.json"
    plan_path = output / "dataset_plan.jsonl"
    groups_path = output / "split_groups.json"
    media_path = output / "media_sha256.jsonl"
    for path in (manifest_path, plan_path, groups_path, media_path):
        if path.is_symlink() or not path.is_file():
            raise ValueError(
                f"Required recovery artifact is not a regular file: {path}"
            )
    manifest = read_json(manifest_path)
    if manifest != expected_manifest(output, frozen_rows, selected):
        raise ValueError(
            "Recovered manifest drifted from frozen selection/rebased paths"
        )
    if read_jsonl(plan_path) != selected:
        raise ValueError("Recovered deterministic plan drifted")
    if read_json(groups_path) != groups:
        raise ValueError("Recovered source split groups drifted")
    recorded_rows = read_jsonl(media_path)
    expected_ids = {row["clip_id"] for row in manifest}
    if (
        len(recorded_rows) != EXPECTED_ROWS
        or len({row.get("clip_id") for row in recorded_rows}) != EXPECTED_ROWS
        or {row.get("clip_id") for row in recorded_rows} != expected_ids
    ):
        raise ValueError("Media hash ledger must contain exactly the 20 expected clips")
    recorded = {row["clip_id"]: row for row in recorded_rows}
    media = verify_media(output, manifest, recorded)
    return manifest, selected, groups, stats, raw_sources, media


def verify(args: argparse.Namespace) -> None:
    output = validate_output_root(args.output)
    _, _, _, stats, raw_sources, media = verified_inputs(output)
    recovery_path = output / "verification.json"
    if recovery_path.is_symlink() or not recovery_path.is_file():
        raise ValueError(
            f"Recovery verification must be a regular file: {recovery_path}"
        )
    recovery = read_json(recovery_path)
    expected = recovery_payload(output, raw_sources, stats)
    if recovery != expected:
        bad_keys = sorted(
            key
            for key in set(recovery) | set(expected)
            if recovery.get(key) != expected.get(key)
        )
        raise ValueError(f"Recovery provenance drifted in fields: {bad_keys}")
    if (
        tool_version(FFMPEG) != FFMPEG_VERSION
        or tool_version(FFPROBE) != FFPROBE_VERSION
    ):
        raise ValueError("Recovery toolchain version drifted")
    print(
        json.dumps(
            {
                "complete": True,
                "samples": EXPECTED_SPLITS,
                "media": len(media),
                "output": str(output),
                "artifact_origin": expected["artifact_origin"],
                "historical_output_byte_identity": expected[
                    "historical_output_byte_identity"
                ],
            },
            indent=2,
        )
    )


def refresh_verification(args: argparse.Namespace) -> None:
    output = validate_output_root(args.output)
    old_path = output / "verification.json"
    if old_path.is_symlink() or not old_path.is_file():
        raise ValueError("Cannot refresh an unowned recovery without verification.json")
    old = read_json(old_path)
    if (
        output != DEFAULT_OUTPUT.resolve()
        or sha256_file(old_path) != LEGACY_VERIFICATION_SHA256
        or old.get("policy_version") != POLICY_VERSION
        or old.get("complete") is not True
    ):
        raise ValueError(
            "Provenance refresh is limited to the exact legacy default ledger"
        )
    _, _, _, stats, raw_sources, _ = verified_inputs(output)
    old_hashes = {
        "dataset_plan_sha256": sha256_file(output / "dataset_plan.jsonl"),
        "manifest_sha256": sha256_file(output / "manifest.json"),
        "media_sha256_sha256": sha256_file(output / "media_sha256.jsonl"),
    }
    if any(old.get(key) != value for key, value in old_hashes.items()):
        raise ValueError(
            "Existing recovery hashes drifted; refusing provenance refresh"
        )
    write_json(old_path, recovery_payload(output, raw_sources, stats))
    verify(args)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--action",
        choices=("regenerate", "verify", "refresh-verification"),
        required=True,
    )
    result.add_argument(
        "--output",
        type=lambda value: Path(value).expanduser().resolve(),
        default=DEFAULT_OUTPUT,
    )
    result.add_argument("--workers", type=int, default=8)
    result.add_argument("--overwrite", action="store_true")
    return result


def main() -> None:
    args = parser().parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    output = validate_output_root(args.output)
    args.output = output
    exclusive = args.action != "verify"
    with recovery_lock(output, exclusive=exclusive):
        {
            "regenerate": regenerate,
            "verify": verify,
            "refresh-verification": refresh_verification,
        }[args.action](args)


if __name__ == "__main__":
    main()
