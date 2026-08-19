#!/usr/bin/env python3
"""Generate frozen FineBio atomic-phase prompts with base Wan2.2 I2V A14B."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
LTX_REPO = Path("/workspace/yifu/code/LTX-2")
SOURCE_COMPARISON = LTX_REPO / "outputs/finebio_atomic_phase_16fps_base_vs_lora"
SOURCE_MANIFEST = SOURCE_COMPARISON / "manifest.json"
SOURCE_VERIFICATION = SOURCE_COMPARISON / "verification.json"
DEFAULT_OUTPUT = (
    REPO / "outputs/finebio_atomic_phase_16fps_wan22_base_512x384"
)
DEFAULT_LORA_OUTPUT = (
    REPO / "outputs/finebio_atomic_phase_16fps_wan22_lora_512x384"
)
DEFAULT_MODEL_BASE = REPO / "models"
DEFAULT_MODEL_ID = "Wan-AI/Wan2.2-I2V-A14B"
DEFAULT_TOKENIZER = REPO / "models/Wan-AI/Wan2.2-I2V-A14B/google/umt5-xxl"
DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, JPEG "
    "compression residue, ugly, incomplete, extra fingers, poorly drawn hands, "
    "poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, "
    "still picture, messy background, three legs, many people in the background, "
    "walking backwards"
)
WIDTH = 512
HEIGHT = 384
FPS = 16.0
EXPECTED_ROWS = 20
SEED_MODULUS = 2**32


def checkpoint_mode(args: argparse.Namespace) -> str:
    """Return the selected DiT source while keeping the legacy modes intact."""
    has_lora = args.lora_high_path is not None or args.lora_low_path is not None
    has_full = args.full_high_path is not None or args.full_low_path is not None
    if has_lora and has_full:
        raise ValueError(
            "LoRA and full-weight checkpoint arguments are mutually exclusive"
        )
    if has_full and (
        args.full_high_path is None or args.full_low_path is None
    ):
        raise ValueError(
            "Full-weight inference requires both --full-high-path and "
            "--full-low-path"
        )
    if has_full:
        return "full_weight"
    if has_lora:
        return "lora"
    return "base"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def source_rows(
    source_manifest: Path = SOURCE_MANIFEST,
    source_verification: Path = SOURCE_VERIFICATION,
) -> list[dict[str, Any]]:
    if not source_manifest.is_file() or not source_verification.is_file():
        raise FileNotFoundError("Missing verified LTX comparison manifest")
    verification = read_json(source_verification)
    if verification.get("complete") is not True or verification.get("errors"):
        raise ValueError(f"Source comparison is not verified: {verification}")
    rows = read_json(source_manifest)
    errors: list[str] = []
    if len(rows) != EXPECTED_ROWS:
        errors.append(f"found {len(rows)} source rows, expected {EXPECTED_ROWS}")
    if len({row["clip_id"] for row in rows}) != len(rows):
        errors.append("duplicate clip IDs")
    for split in ("train", "test"):
        count = sum(row["split"] == split for row in rows)
        if count != 10:
            errors.append(f"{split} has {count} rows")
    for row in rows:
        clip = row["clip_id"]
        if row["prompt_sha256"] != sha256_text(row["prompt"]):
            errors.append(f"{clip}: prompt hash mismatch")
        if int(row["num_frames"]) % 4 != 1:
            errors.append(f"{clip}: frame count is not 4n+1")
        if abs(float(row["fps"]) - FPS) > 0.001:
            errors.append(f"{clip}: source FPS is not {FPS}")
        for field in ("ground_truth", "input_image"):
            if not Path(row[field]).is_file():
                errors.append(f"{clip}: missing {field}")
    if errors:
        raise ValueError("; ".join(errors))
    return rows


def output_rows(
    output: Path,
    seed_offset: int = 0,
    width: int = WIDTH,
    height: int = HEIGHT,
    source_manifest: Path = SOURCE_MANIFEST,
    source_verification: Path = SOURCE_VERIFICATION,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in source_rows(source_manifest, source_verification):
        current = dict(row)
        current.update(
            {
                "wan_model": DEFAULT_MODEL_ID,
                "wan_width": width,
                "wan_height": height,
                "wan_num_frames": int(row["num_frames"]),
                "wan_fps": FPS,
                "wan_video": str(
                    (
                        output
                        / "generated"
                        / row["split"]
                        / f"{row['clip_id']}.mp4"
                    ).resolve()
                ),
            }
        )
        if seed_offset:
            current.update(
                {
                    "seed_offset": seed_offset,
                    "wan_seed": (int(row["seed"]) + seed_offset) % SEED_MODULUS,
                }
            )
        rows.append(current)
    return rows


def generation_config(args: argparse.Namespace) -> dict[str, Any]:
    model = args.model_base / args.model_id
    mode = checkpoint_mode(args)
    return {
        "source_manifest": str(args.source_manifest),
        "source_verification": str(args.source_verification),
        "model": {
            "id": args.model_id,
            "path": str(model),
            "variant": {
                "base": "base; no LoRA",
                "lora": "FineBio atomic-phase LoRA",
                "full_weight": "FineBio atomic-phase full weight",
            }[mode],
            "torch_dtype": "bfloat16",
            "vram_limit_gb": args.vram_limit,
        },
        "lora": {
            "high_noise": str(args.lora_high_path) if args.lora_high_path else None,
            "low_noise": str(args.lora_low_path) if args.lora_low_path else None,
            "alpha": args.lora_alpha,
        } if mode == "lora" else None,
        "full_weight": {
            "high_noise": str(args.full_high_path),
            "low_noise": str(args.full_low_path),
        } if mode == "full_weight" else None,
        "generation": {
            "pipeline": "DiffSynth WanVideoPipeline, Wan2.2 I2V A14B two experts",
            "width": args.width,
            "height": args.height,
            "conditioning_image_policy": args.conditioning_policy,
            "aspect_policy": (
                (
                    f"stretch: decoded RGB input is passed unchanged to "
                    f"WanVideoPipeline, which resizes it to {args.width}x{args.height}"
                )
                if args.conditioning_policy == "stretch"
                else (
                    f"fit-black: decoded RGB input is aspect-preserving LANCZOS "
                    f"contained and centered on a black {args.width}x{args.height} "
                    "canvas before WanVideoPipeline"
                )
            ),
            "frame_count": "exact per source row; all are valid 4n+1 Wan lengths",
            "framewise_decoding": False,
            "save_fps": FPS,
            "positive_prompt": "byte-identical to the frozen LTX comparison row",
            "negative_prompt": args.negative_prompt,
            "cfg_scale": args.cfg_scale,
            "switch_dit_boundary": args.switch_dit_boundary,
            "num_inference_steps": args.steps,
            "sigma_shift": args.sigma_shift,
            "vae_tiled": True,
            "tile_size": list(args.tile_size),
            "tile_stride": list(args.tile_stride),
            "quality": args.quality,
            "mp4_faststart": True,
        },
        "controlled_from_ltx_comparison": [
            "positive prompt",
            "conditioning selection and deterministic source recipe",
            "frame count",
            "16-fps playback duration",
            "sample identity and split",
        ],
        "seed_protocol": {
            "source_field": "seed",
            "effective_field": "wan_seed when offset is nonzero; otherwise seed",
            "offset": args.seed_offset,
            "rule": "(source seed + offset) modulo 2**32",
        },
        "model_specific": [
            "resolution",
            "negative prompt",
            "guidance and denoising schedule",
        ],
        "samples": {"train": 10, "test": 10},
    }


def validate_models(args: argparse.Namespace) -> None:
    model = args.model_base / args.model_id
    mode = checkpoint_mode(args)
    required = [
        model / "Wan2.1_VAE.pth",
        model / "models_t5_umt5-xxl-enc-bf16.pth",
        args.tokenizer / "tokenizer.json",
    ]
    if mode != "full_weight":
        required.extend(
            [
                model
                / "high_noise_model/diffusion_pytorch_model.safetensors.index.json",
                model
                / "low_noise_model/diffusion_pytorch_model.safetensors.index.json",
            ]
        )
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Wan input(s): " + ", ".join(map(str, missing)))
    if mode != "full_weight":
        for stage in ("high_noise_model", "low_noise_model"):
            shards = list(
                (model / stage).glob(
                    "diffusion_pytorch_model-*-of-*.safetensors"
                )
            )
            if len(shards) != 6:
                raise ValueError(
                    f"Expected six {stage} shards, found {len(shards)}"
                )
    for label, path in (
        ("high-noise LoRA", args.lora_high_path),
        ("low-noise LoRA", args.lora_low_path),
    ):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")
    for label, path in (
        ("high-noise full checkpoint", args.full_high_path),
        ("low-noise full checkpoint", args.full_low_path),
    ):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")


def prepare(args: argparse.Namespace) -> None:
    validate_models(args)
    rows = output_rows(
        args.output,
        args.seed_offset,
        width=args.width,
        height=args.height,
        source_manifest=args.source_manifest,
        source_verification=args.source_verification,
    )
    write_json(args.output / "manifest.json", rows)
    write_json(args.output / "generation_config.json", generation_config(args))
    loads = shard_loads(rows, args.world_size)
    print(f"Prepared {len(rows)} frozen rows at {args.output}")
    print(f"Balanced {args.world_size}-worker frame loads: {loads}")


def configure_offline(args: argparse.Namespace) -> None:
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.model_base)
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "True"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def prepare_conditioning_image(image, width: int, height: int, policy: str):
    if policy == "stretch":
        return image
    if policy != "fit-black":
        raise ValueError(f"Unknown conditioning image policy: {policy}")
    if image.size == (width, height):
        return image

    from PIL import Image

    source_width, source_height = image.size
    scale = min(
        width / max(1, source_width),
        height / max(1, source_height),
    )
    resized_width = min(width, max(1, round(source_width * scale)))
    resized_height = min(height, max(1, round(source_height * scale)))
    resized = image.resize(
        (resized_width, resized_height),
        Image.Resampling.LANCZOS,
    )
    conditioned = Image.new("RGB", (width, height), color=(0, 0, 0))
    conditioned.paste(
        resized,
        ((width - resized_width) // 2, (height - resized_height) // 2),
    )
    return conditioned


def pipeline_model_configs(args: argparse.Namespace, model_config_class):
    """Build the ordered high, low, T5, VAE model configuration list."""
    mode = checkpoint_mode(args)
    if mode == "full_weight":
        dit_configs = [
            model_config_class(path=str(args.full_high_path)),
            model_config_class(path=str(args.full_low_path)),
        ]
    else:
        dit_configs = [
            model_config_class(
                model_id=args.model_id,
                origin_file_pattern=(
                    "high_noise_model/diffusion_pytorch_model*.safetensors"
                ),
            ),
            model_config_class(
                model_id=args.model_id,
                origin_file_pattern=(
                    "low_noise_model/diffusion_pytorch_model*.safetensors"
                ),
            ),
        ]
    return [
        *dit_configs,
        model_config_class(
            model_id=args.model_id,
            origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
        ),
        model_config_class(
            model_id=args.model_id,
            origin_file_pattern="Wan2.1_VAE.pth",
        ),
    ]


def load_pipeline(args: argparse.Namespace):
    import torch
    from PIL import Image
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
    from diffsynth.utils.data import save_video

    configure_offline(args)
    configs = pipeline_model_configs(args, ModelConfig)
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=configs,
        tokenizer_config=ModelConfig(path=str(args.tokenizer)),
        redirect_common_files=False,
        vram_limit=args.vram_limit,
    )
    if args.lora_high_path is not None:
        if pipe.dit is None:
            raise RuntimeError("Wan pipeline has no high-noise DiT")
        pipe.load_lora(pipe.dit, str(args.lora_high_path), alpha=args.lora_alpha)
    if args.lora_low_path is not None:
        if pipe.dit2 is None:
            raise RuntimeError("Wan pipeline has no low-noise DiT")
        pipe.load_lora(pipe.dit2, str(args.lora_low_path), alpha=args.lora_alpha)
    return pipe, Image, save_video


def balanced_shards(rows: list[dict[str, Any]], world_size: int) -> list[list[dict[str, Any]]]:
    shards: list[list[dict[str, Any]]] = [[] for _ in range(world_size)]
    loads = [0] * world_size
    for row in sorted(rows, key=lambda item: (-int(item["wan_num_frames"]), item["clip_id"])):
        rank = min(range(world_size), key=lambda index: (loads[index], index))
        shards[rank].append(row)
        loads[rank] += int(row["wan_num_frames"])
    return shards


def shard_loads(rows: list[dict[str, Any]], world_size: int) -> list[int]:
    return [sum(int(row["wan_num_frames"]) for row in shard) for shard in balanced_shards(rows, world_size)]


def generate(args: argparse.Namespace) -> None:
    validate_models(args)
    manifest = args.output / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError("Run --action prepare first")
    rows = read_json(manifest)
    mismatched_dimensions = [
        row["clip_id"]
        for row in rows
        if row.get("wan_width") != args.width
        or row.get("wan_height") != args.height
    ]
    if mismatched_dimensions:
        raise ValueError(
            f"Prepared manifest dimensions do not match requested "
            f"{args.width}x{args.height}: {', '.join(mismatched_dimensions)}"
        )
    if args.sample_id:
        wanted = set(args.sample_id)
        rows = [
            row
            for row in rows
            if row["sample_id"] in wanted or row["clip_id"] in wanted
        ]
        if not rows:
            raise ValueError("No rows matched --sample-id")
        selected = rows
    else:
        selected = balanced_shards(rows, args.world_size)[args.rank]
    pending = [
        row for row in selected if args.force or not Path(row["wan_video"]).is_file()
    ]
    print(
        f"Worker {args.rank}/{args.world_size}: {len(pending)}/{len(selected)} "
        f"Wan videos pending ({sum(int(row['wan_num_frames']) for row in pending)} frames)",
        flush=True,
    )
    if not pending:
        return
    pipe, Image, save_video = load_pipeline(args)
    for row in pending:
        destination = Path(row["wan_video"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.stem}.rank{args.rank}.tmp.mp4")
        if temporary.exists():
            temporary.unlink()
        with Image.open(row["input_image"]) as handle:
            image = handle.convert("RGB")
        source_width, source_height = image.size
        image = prepare_conditioning_image(
            image,
            args.width,
            args.height,
            args.conditioning_policy,
        )
        if args.conditioning_policy == "stretch":
            conditioned_width, conditioned_height = args.width, args.height
        else:
            conditioned_width, conditioned_height = image.size
        wan_seed = int(row.get("wan_seed", row["seed"]))
        print(
            f"[wan-{checkpoint_mode(args).replace('_', '-')}] "
            f"{row['split']} {row['clip_id']} seed={wan_seed} "
            f"{row['wan_num_frames']}f@{row['wan_fps']}fps "
            f"{args.width}x{args.height} conditioning="
            f"{source_width}x{source_height}->{conditioned_width}x{conditioned_height} "
            f"policy={args.conditioning_policy}",
            flush=True,
        )
        video = pipe(
            prompt=row["prompt"],
            negative_prompt=args.negative_prompt,
            input_image=image,
            seed=wan_seed,
            height=args.height,
            width=args.width,
            num_frames=int(row["wan_num_frames"]),
            cfg_scale=args.cfg_scale,
            switch_DiT_boundary=args.switch_dit_boundary,
            num_inference_steps=args.steps,
            sigma_shift=args.sigma_shift,
            tiled=True,
            tile_size=args.tile_size,
            tile_stride=args.tile_stride,
            framewise_decoding=False,
        )
        try:
            save_video(
                video,
                str(temporary),
                fps=FPS,
                quality=args.quality,
                ffmpeg_params=["-movflags", "+faststart"],
            )
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        del video


def probe_video(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,profile,codec_tag_string,pix_fmt,width,height,r_frame_rate,nb_frames,nb_read_frames",
        "-of",
        "json",
        str(path),
    ]
    stream = json.loads(subprocess.check_output(command, text=True))["streams"][0]
    frames = stream.get("nb_read_frames") or stream.get("nb_frames")
    return {
        "codec": stream.get("codec_name"),
        "profile": stream.get("profile"),
        "codec_tag": stream.get("codec_tag_string"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "frames": int(frames),
        "fps": float(Fraction(stream["r_frame_rate"])),
    }


def verify(args: argparse.Namespace) -> None:
    rows = output_rows(
        args.output,
        args.seed_offset,
        width=args.width,
        height=args.height,
        source_manifest=args.source_manifest,
        source_verification=args.source_verification,
    )
    manifest_path = args.output / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Run --action prepare first")
    frozen = read_json(manifest_path)
    errors: list[str] = []
    if frozen != rows:
        errors.append("Wan manifest drifted from the frozen source comparison")
    completed = 0
    for row in frozen:
        path = Path(row["wan_video"])
        if not path.is_file():
            errors.append(f"{row['clip_id']}: missing Wan video")
            continue
        actual = probe_video(path)
        expected = {
            "codec": "h264",
            "codec_tag": "avc1",
            "pix_fmt": "yuv420p",
            "width": args.width,
            "height": args.height,
            "frames": int(row["wan_num_frames"]),
            "fps": FPS,
        }
        mismatches = [
            key
            for key in ("codec", "codec_tag", "pix_fmt", "width", "height", "frames")
            if actual[key] != expected[key]
        ]
        if abs(actual["fps"] - expected["fps"]) > 0.01:
            mismatches.append("fps")
        if mismatches:
            errors.append(
                f"{row['clip_id']}: mismatch {mismatches}; expected={expected}, actual={actual}"
            )
        else:
            completed += 1
    report = {
        "complete": not errors,
        "samples": {"train": 10, "test": 10},
        {
            "base": "wan_base_videos",
            "lora": "wan_lora_videos",
            "full_weight": "wan_full_weight_videos",
        }[checkpoint_mode(args)]: completed,
        "errors": errors,
    }
    write_json(args.output / "verification.json", report)
    marker = args.output / "GENERATION_COMPLETE.json"
    if errors:
        if marker.exists():
            marker.unlink()
    else:
        write_json(marker, report)
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


def tuple2(value: str) -> tuple[int, int]:
    left, separator, right = value.partition(",")
    if not separator:
        raise argparse.ArgumentTypeError("Expected two comma-separated integers")
    return int(left), int(right)


def path_arg(value: str) -> Path:
    return Path(value).expanduser().resolve()


def dimension_arg(value: str) -> int:
    try:
        dimension = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if dimension <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    if dimension % 16:
        raise argparse.ArgumentTypeError("must be divisible by 16")
    return dimension


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--action", choices=("prepare", "generate", "verify"), required=True)
    result.add_argument("--output", type=path_arg, default=DEFAULT_OUTPUT)
    result.add_argument("--source-manifest", type=path_arg, default=SOURCE_MANIFEST)
    result.add_argument(
        "--source-verification", type=path_arg, default=SOURCE_VERIFICATION
    )
    result.add_argument("--width", type=dimension_arg, default=WIDTH)
    result.add_argument("--height", type=dimension_arg, default=HEIGHT)
    result.add_argument(
        "--conditioning-policy",
        choices=("stretch", "fit-black"),
        default="stretch",
    )
    result.add_argument("--model-base", type=path_arg, default=DEFAULT_MODEL_BASE)
    result.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    result.add_argument("--tokenizer", type=path_arg, default=DEFAULT_TOKENIZER)
    result.add_argument("--lora-high-path", type=path_arg)
    result.add_argument("--lora-low-path", type=path_arg)
    result.add_argument("--lora-alpha", type=float, default=1.0)
    result.add_argument("--full-high-path", type=path_arg)
    result.add_argument("--full-low-path", type=path_arg)
    result.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    result.add_argument("--steps", type=int, default=50)
    result.add_argument("--cfg-scale", type=float, default=5.0)
    result.add_argument("--switch-dit-boundary", type=float, default=0.875)
    result.add_argument("--sigma-shift", type=float, default=5.0)
    result.add_argument("--seed-offset", type=int, default=0)
    result.add_argument("--quality", type=int, default=5)
    result.add_argument("--vram-limit", type=float, default=120.0)
    result.add_argument("--tile-size", type=tuple2, default=(30, 52))
    result.add_argument("--tile-stride", type=tuple2, default=(15, 26))
    result.add_argument("--rank", type=int, default=0)
    result.add_argument("--world-size", type=int, default=1)
    result.add_argument("--sample-id", action="append", default=[])
    result.add_argument("--force", action="store_true")
    return result


def main() -> None:
    args = parser().parse_args()
    try:
        checkpoint_mode(args)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if not 0 <= args.seed_offset < SEED_MODULUS:
        raise SystemExit(f"seed-offset must satisfy 0 <= value < {SEED_MODULUS}")
    if not 0 <= args.rank < args.world_size:
        raise SystemExit("rank must satisfy 0 <= rank < world-size")
    {"prepare": prepare, "generate": generate, "verify": verify}[args.action](args)


if __name__ == "__main__":
    main()
