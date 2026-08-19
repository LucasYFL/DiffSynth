#!/usr/bin/env python3
"""Decode saved Wan2.2 RDPO preferred latents for visual auditing.

This helper is intentionally separate from pair generation.  It loads only
the Wan VAE, validates every selected pair against its recorded SHA-256
digests, and writes a labeled side-by-side comparison with the immutable real
training clip on the left and the decoded RDPO preferred latent on the right.
It never edits pair records or latent payloads.

Example:

  python audit_wan22_rdpo_pairs.py \
    --record /path/to/pairs/iter1/records/0123456789abcdef.json \
    --output-dir /path/to/visual_audit --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from wan22_rdpo_common import (
    atomic_write_json,
    sha256_file,
    validate_pair_latents,
    validate_pair_record,
)


SCRIPT = Path(__file__).resolve()
REPO_ROOT = SCRIPT.parents[3]
DEFAULT_MODEL_BASE = REPO_ROOT / "models"
DEFAULT_MODEL_ID = "Wan-AI/Wan2.2-I2V-A14B"
DEFAULT_FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def path_arg(value: str) -> Path:
    return Path(value).expanduser().resolve()


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def tuple2(value: str) -> tuple[int, int]:
    left, separator, right = value.partition(",")
    if not separator:
        raise argparse.ArgumentTypeError("expected two comma-separated integers")
    parsed = (int(left), int(right))
    if min(parsed) <= 0:
        raise argparse.ArgumentTypeError("both values must be positive")
    return parsed


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Decode and compare saved Wan2.2 RDPO preferred pairs.",
    )
    result.add_argument(
        "--record",
        type=path_arg,
        action="append",
        required=True,
        help="Pair-record JSON; repeat for multiple comparisons.",
    )
    result.add_argument("--output-dir", type=path_arg, required=True)
    result.add_argument("--model-base", type=path_arg, default=DEFAULT_MODEL_BASE)
    result.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--vram-limit", type=float, default=80.0)
    result.add_argument("--tile-size", type=tuple2, default=(30, 52))
    result.add_argument("--tile-stride", type=tuple2, default=(15, 26))
    result.add_argument("--quality", type=positive_int, default=9)
    result.add_argument("--contact-frames", type=positive_int, default=6)
    result.add_argument("--font", type=path_arg, default=DEFAULT_FONT)
    result.add_argument("--force", action="store_true")
    return result


def configure_offline(args: argparse.Namespace) -> Path:
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.model_base)
    os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "True")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    vae_path = args.model_base / args.model_id / "Wan2.1_VAE.pth"
    if not vae_path.is_file():
        raise FileNotFoundError(f"missing Wan VAE: {vae_path}")
    if not args.font.is_file():
        raise FileNotFoundError(f"missing comparison-label font: {args.font}")
    return vae_path


def load_vae_pipeline(args: argparse.Namespace, vae_path: Path):
    import torch
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=args.device,
        model_configs=[
            ModelConfig(
                path=str(vae_path),
                skip_download=True,
            )
        ],
        tokenizer_config=None,
        redirect_common_files=False,
        vram_limit=args.vram_limit,
    )
    if pipe.vae is None:
        raise RuntimeError("Wan pipeline did not load a VAE")
    pipe.load_models_to_device(["vae"])
    return pipe


def read_and_validate_record(path: Path) -> dict[str, Any]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError(f"pair record is not a JSON object: {path}")
    validate_pair_record(record, require_files=True)
    return record


def decode_preferred(
    pipe,
    record: dict[str, Any],
    destination: Path,
    args: argparse.Namespace,
) -> None:
    import torch
    from diffsynth.utils.data import save_video
    from safetensors.torch import load_file

    payload = load_file(record["latents_path"], device="cpu")
    validate_pair_latents(
        payload,
        require_real="real" in record.get("latent_payload_keys", ["real"]),
    )
    expected_shape = tuple(int(value) for value in record["latent_shape"])
    if tuple(payload["preferred"].shape) != expected_shape:
        raise ValueError(
            f"preferred latent shape mismatch: {tuple(payload['preferred'].shape)} "
            f"!= {expected_shape}"
        )
    preferred = payload["preferred"].to(
        device=pipe.device,
        dtype=pipe.torch_dtype,
    )
    with torch.inference_mode():
        decoded = pipe.vae.decode(
            preferred,
            device=pipe.device,
            tiled=True,
            tile_size=args.tile_size,
            tile_stride=args.tile_stride,
        )
        video = pipe.vae_output_to_video(decoded)
    if len(video) != int(record["num_frames"]):
        raise ValueError(
            f"decoded frame count mismatch: {len(video)} != {record['num_frames']}"
        )
    temporary = destination.with_name(f".{destination.stem}.tmp-{os.getpid()}.mp4")
    try:
        save_video(
            video,
            str(temporary),
            fps=float(record["fps"]),
            quality=args.quality,
            ffmpeg_params=["-movflags", "+faststart"],
        )
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    del preferred, payload, decoded, video
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_ffmpeg(command: list[str], temporary: Path, destination: Path) -> None:
    try:
        completed = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if completed.returncode:
            raise RuntimeError(
                "ffmpeg failed with exit code "
                f"{completed.returncode}:\n{completed.stderr[-8000:]}"
            )
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def make_comparison(
    record: dict[str, Any],
    preferred: Path,
    destination: Path,
    args: argparse.Namespace,
) -> None:
    width = int(record["width"])
    height = int(record["height"])
    fps = float(record["fps"])
    font = str(args.font).replace("\\", "\\\\").replace(":", "\\:")
    label_style = (
        f"fontfile='{font}':fontsize=24:fontcolor=white:box=1:"
        "boxcolor=black@0.65:boxborderw=8:x=(w-text_w)/2:y=12"
    )
    filters = (
        f"[0:v]fps={fps},scale={width}:{height}:flags=lanczos,setsar=1,"
        f"drawtext=text='REAL GROUND TRUTH':{label_style}[real];"
        f"[1:v]fps={fps},scale={width}:{height}:flags=lanczos,setsar=1,"
        f"drawtext=text='RDPO PREFERRED':{label_style}[preferred];"
        "[real][preferred]hstack=inputs=2:shortest=1[comparison]"
    )
    temporary = destination.with_name(f".{destination.stem}.tmp-{os.getpid()}.mp4")
    run_ffmpeg(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            record["real_video"],
            "-i",
            str(preferred),
            "-filter_complex",
            filters,
            "-map",
            "[comparison]",
            "-frames:v",
            str(int(record["num_frames"])),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(temporary),
        ],
        temporary,
        destination,
    )


def contact_indices(num_frames: int, count: int) -> list[int]:
    if count == 1:
        return [0]
    values = [round(index * (num_frames - 1) / (count - 1)) for index in range(count)]
    return sorted(set(values))


def make_contact_sheet(
    comparison: Path,
    num_frames: int,
    destination: Path,
    args: argparse.Namespace,
) -> None:
    indices = contact_indices(num_frames, args.contact_frames)
    select = "+".join(f"eq(n\\,{index})" for index in indices)
    columns = 2 if len(indices) > 1 else 1
    rows = (len(indices) + columns - 1) // columns
    filters = (
        f"select='{select}',"
        f"tile={columns}x{rows}:padding=8:margin=8:color=black"
    )
    temporary = destination.with_name(f".{destination.stem}.tmp-{os.getpid()}.png")
    run_ffmpeg(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(comparison),
            "-vf",
            filters,
            "-frames:v",
            "1",
            str(temporary),
        ],
        temporary,
        destination,
    )


def output_paths(output_dir: Path, record_path: Path) -> dict[str, Path]:
    stem = record_path.stem
    return {
        "preferred": output_dir / "preferred" / f"{stem}.mp4",
        "comparison": output_dir / "comparisons" / f"{stem}.mp4",
        "contact_sheet": output_dir / "contact_sheets" / f"{stem}.png",
    }


def main() -> None:
    args = parser().parse_args()
    if len(set(args.record)) != len(args.record):
        raise ValueError("duplicate --record paths are not allowed")
    vae_path = configure_offline(args)
    records = [(path, read_and_validate_record(path)) for path in args.record]
    outputs = [output_paths(args.output_dir, path) for path, _ in records]
    all_destinations = [path for group in outputs for path in group.values()]
    if len(set(all_destinations)) != len(all_destinations):
        raise ValueError(
            "selected records have colliding output stems; use records with unique "
            "filenames or separate --output-dir values"
        )
    existing = [path for path in all_destinations if path.exists()]
    if existing and not args.force:
        raise FileExistsError(
            "audit outputs already exist; pass --force to replace them: "
            + ", ".join(map(str, existing))
        )
    for destination in all_destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)

    pipe = load_vae_pipeline(args, vae_path)
    manifest_records: list[dict[str, Any]] = []
    for (record_path, record), paths in zip(records, outputs, strict=True):
        decode_preferred(pipe, record, paths["preferred"], args)
        make_comparison(record, paths["preferred"], paths["comparison"], args)
        make_contact_sheet(
            paths["comparison"],
            int(record["num_frames"]),
            paths["contact_sheet"],
            args,
        )
        manifest_records.append(
            {
                "pair_id": record["pair_id"],
                "record": str(record_path),
                "record_sha256": sha256_file(record_path),
                "source_video_id": record["source_video_id"],
                "real_video": record["real_video"],
                "real_video_sha256": record["real_video_sha256"],
                "latents_path": record["latents_path"],
                "latents_sha256": record["latents_sha256"],
                "num_frames": int(record["num_frames"]),
                "fps": float(record["fps"]),
                "selected_candidate": int(record["selected_candidate"]),
                "selected_distance": float(record["selected_distance"]),
                "preferred_video": str(paths["preferred"]),
                "preferred_video_sha256": sha256_file(paths["preferred"]),
                "comparison_video": str(paths["comparison"]),
                "comparison_video_sha256": sha256_file(paths["comparison"]),
                "comparison_order": ["real_ground_truth", "rdpo_preferred"],
                "contact_sheet": str(paths["contact_sheet"]),
                "contact_sheet_sha256": sha256_file(paths["contact_sheet"]),
                "contact_frame_indices": contact_indices(
                    int(record["num_frames"]), args.contact_frames
                ),
            }
        )
        print(
            json.dumps(
                {
                    "pair_id": record["pair_id"],
                    "comparison": str(paths["comparison"]),
                    "contact_sheet": str(paths["contact_sheet"]),
                }
            ),
            flush=True,
        )

    manifest = {
        "schema": "biolab-wan22-rdpo-visual-audit",
        "schema_version": 1,
        "argv": sys.argv,
        "script": str(SCRIPT),
        "script_sha256": sha256_file(SCRIPT),
        "common_sha256": sha256_file(SCRIPT.with_name("wan22_rdpo_common.py")),
        "vae": str(vae_path),
        "vae_sha256": sha256_file(vae_path),
        "device": args.device,
        "tile_size": list(args.tile_size),
        "tile_stride": list(args.tile_stride),
        "records": manifest_records,
    }
    atomic_write_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
