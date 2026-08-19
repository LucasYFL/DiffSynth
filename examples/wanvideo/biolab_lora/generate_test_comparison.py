#!/usr/bin/env python3
"""Generate base-vs-LoRA Wan2.2 I2V examples from the BioLab test split."""

from __future__ import annotations

import argparse
import csv
import glob
import html
import json
import os
import random
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_DATASET_ROOT = Path("data/biolab_wan_lora_bucket_8fps_17f401_832x480")
DEFAULT_OUTPUT_ROOT = Path("outputs/biolab_wan22_i2v_a14b_test_compare")
DEFAULT_MODEL_ID = "Wan-AI/Wan2.2-I2V-A14B"
DEFAULT_MODEL_BASE = Path("models")
DEFAULT_TOKENIZER_PATH = Path("models/Wan-AI/Wan2.2-I2V-A14B/google/umt5-xxl")
DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, many people "
    "in the background, walking backwards"
)


@dataclass
class PreparedExample:
    ordinal: int
    row_index: int
    sample_id: str
    clip_id: str
    source_dataset: str
    prompt: str
    input_image: Path
    target_video: Path
    output_dir: Path
    base_video: Path
    lora_video: Path
    seed: int
    height: int
    width: int
    num_frames: int
    metadata_num_frames: int
    save_fps: float
    row: dict[str, str]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def parse_int_set(value: str) -> set[int]:
    result: set[int] = set()
    for chunk in value.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start_text, end_text = chunk.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise argparse.ArgumentTypeError(f"Bad row range: {chunk}")
            result.update(range(start, end + 1))
        else:
            result.add(int(chunk))
    return result


def parse_csv_list(value: str | None) -> list[str]:
    if value is None:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_tuple2(value: str) -> tuple[int, int]:
    left, sep, right = value.partition(",")
    if not sep:
        raise argparse.ArgumentTypeError("Expected two comma-separated integers")
    return int(left), int(right)


def safe_name(value: str, fallback: str) -> str:
    value = value.strip() or fallback
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    value = value.strip("._")
    return value[:120] or fallback


def resolve_path(base: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return base / path


def read_metadata(metadata_path: Path) -> list[tuple[int, dict[str, str]]]:
    with metadata_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        return [(idx, row) for idx, row in enumerate(reader)]


def select_rows(
    rows: list[tuple[int, dict[str, str]]],
    sample_count: int,
    samples_per_source: int,
    sample_seed: str,
    row_indices: set[int] | None,
    clip_ids: set[str],
    source_datasets: set[str],
) -> list[tuple[int, dict[str, str]]]:
    selected = rows
    if source_datasets:
        selected = [
            item for item in selected
            if item[1].get("source_dataset", "").strip() in source_datasets
        ]
    if row_indices is not None:
        selected = [item for item in selected if item[0] in row_indices]
    if clip_ids:
        selected = [item for item in selected if item[1].get("clip_id", "") in clip_ids]
    if row_indices is None and not clip_ids:
        if samples_per_source > 0:
            source_counts: dict[str, int] = {}
            top_per_source: list[tuple[int, dict[str, str]]] = []
            for item in selected:
                source = item[1].get("source_dataset", "").strip()
                count = source_counts.get(source, 0)
                if count >= samples_per_source:
                    continue
                top_per_source.append(item)
                source_counts[source] = count + 1
            selected = top_per_source
        elif sample_count > 0 and len(selected) > sample_count:
            rng = random.Random(sample_seed)
            selected = rng.sample(selected, sample_count)
            selected.sort(key=lambda item: item[0])
    return selected


def clamp_4n_plus_1(value: int) -> int:
    if value < 1:
        raise ValueError("num_frames must be positive")
    return ((value - 1) // 4) * 4 + 1


def resolve_num_frames(row: dict[str, str], num_frames_arg: str, max_num_frames: int) -> tuple[int, int]:
    metadata_num_frames = int(float(row.get("num_frames", "81")))
    if num_frames_arg == "metadata":
        num_frames = metadata_num_frames
    else:
        num_frames = int(num_frames_arg)
    if max_num_frames > 0:
        num_frames = min(num_frames, max_num_frames)
    return clamp_4n_plus_1(num_frames), metadata_num_frames


def resolve_dimension(row: dict[str, str], key: str, override: int | None, fallback: int) -> int:
    if override is not None:
        return override
    value = row.get(key)
    return int(float(value)) if value else fallback


def resolve_save_fps(row: dict[str, str], save_fps_arg: str) -> float:
    if save_fps_arg == "metadata":
        value = row.get("processed_fps") or "8"
        return float(value)
    return float(save_fps_arg)


def ensure_link_or_copy(source: Path, destination: Path, mode: str) -> None:
    if not source.exists() or destination.exists() or destination.is_symlink():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "none":
        return
    if mode == "copy":
        shutil.copy2(source, destination)
        return
    try:
        relative_source = os.path.relpath(source, destination.parent)
        os.symlink(relative_source, destination)
    except FileExistsError:
        # Another concurrently launched variant prepared this sidecar first.
        return
    except OSError:
        if destination.exists() or destination.is_symlink():
            return
        shutil.copy2(source, destination)


def prepare_examples(args: argparse.Namespace, rows: list[tuple[int, dict[str, str]]]) -> list[PreparedExample]:
    examples: list[PreparedExample] = []
    for ordinal, (row_index, row) in enumerate(rows, start=1):
        clip_id = row.get("clip_id") or f"row_{row_index}"
        sample_id = f"{ordinal:03d}_{safe_name(clip_id, f'row_{row_index}')}"
        output_dir = args.output_root / sample_id
        input_image = resolve_path(args.dataset_root, row[args.input_image_column])
        target_video = resolve_path(args.dataset_root, row[args.video_column])
        num_frames, metadata_num_frames = resolve_num_frames(row, args.num_frames, args.max_num_frames)
        seed = args.seed if args.seed_strategy == "fixed" else args.seed + ordinal - 1
        example = PreparedExample(
            ordinal=ordinal,
            row_index=row_index,
            sample_id=sample_id,
            clip_id=clip_id,
            source_dataset=row.get("source_dataset", ""),
            prompt=row[args.prompt_column],
            input_image=input_image,
            target_video=target_video,
            output_dir=output_dir,
            base_video=output_dir / "base.mp4",
            lora_video=output_dir / "lora.mp4",
            seed=seed,
            height=resolve_dimension(row, "output_height", args.height, 480),
            width=resolve_dimension(row, "output_width", args.width, 832),
            num_frames=num_frames,
            metadata_num_frames=metadata_num_frames,
            save_fps=resolve_save_fps(row, args.save_fps),
            row=row,
        )
        examples.append(example)
    return examples


def write_example_sidecars(args: argparse.Namespace, examples: Iterable[PreparedExample]) -> None:
    for example in examples:
        example.output_dir.mkdir(parents=True, exist_ok=True)
        ensure_link_or_copy(example.input_image, example.output_dir / "input.jpg", args.link_inputs)
        ensure_link_or_copy(example.target_video, example.output_dir / "target.mp4", args.link_inputs)
        (example.output_dir / "prompt.txt").write_text(example.prompt + "\n", encoding="utf-8")
        metadata = {
            "row_index": example.row_index,
            "clip_id": example.clip_id,
            "source_dataset": example.source_dataset,
            "seed": example.seed,
            "height": example.height,
            "width": example.width,
            "num_frames": example.num_frames,
            "metadata_num_frames": example.metadata_num_frames,
            "save_fps": example.save_fps,
            "input_image": str(example.input_image),
            "target_video": str(example.target_video),
            "base_video": str(example.base_video),
            "lora_video": str(example.lora_video),
            "row": example.row,
        }
        (example.output_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def relative_to_output(output_root: Path, path: Path) -> str:
    try:
        return os.path.relpath(path, output_root)
    except ValueError:
        return str(path)


def write_manifest(args: argparse.Namespace, examples: list[PreparedExample]) -> None:
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_root / "manifest.csv"
    fieldnames = [
        "ordinal",
        "row_index",
        "sample_id",
        "clip_id",
        "source_dataset",
        "seed",
        "height",
        "width",
        "num_frames",
        "metadata_num_frames",
        "save_fps",
        "input_image",
        "target_video",
        "base_video",
        "lora_video",
        "prompt",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for example in examples:
            writer.writerow({
                "ordinal": example.ordinal,
                "row_index": example.row_index,
                "sample_id": example.sample_id,
                "clip_id": example.clip_id,
                "source_dataset": example.source_dataset,
                "seed": example.seed,
                "height": example.height,
                "width": example.width,
                "num_frames": example.num_frames,
                "metadata_num_frames": example.metadata_num_frames,
                "save_fps": example.save_fps,
                "input_image": str(example.input_image),
                "target_video": str(example.target_video),
                "base_video": str(example.base_video),
                "lora_video": str(example.lora_video),
                "prompt": example.prompt,
            })


def media_cell(output_root: Path, path: Path, kind: str) -> str:
    if not path.exists():
        return '<div class="pending">pending</div>'
    src = html.escape(relative_to_output(output_root, path))
    if kind == "image":
        return f'<img src="{src}" loading="lazy" />'
    return f'<video src="{src}" controls muted loop preload="metadata"></video>'


def write_review_html(args: argparse.Namespace, examples: list[PreparedExample]) -> None:
    cards: list[str] = []
    for example in examples:
        sample_rel = html.escape(relative_to_output(args.output_root, example.output_dir))
        prompt = html.escape(example.prompt)
        cards.append(f"""
        <section class="sample">
          <header>
            <h2>{html.escape(example.sample_id)}</h2>
            <dl>
              <dt>row</dt><dd>{example.row_index}</dd>
              <dt>source</dt><dd>{html.escape(example.source_dataset)}</dd>
              <dt>seed</dt><dd>{example.seed}</dd>
              <dt>frames</dt><dd>{example.num_frames} of {example.metadata_num_frames}</dd>
            </dl>
          </header>
          <div class="grid">
            <figure><figcaption>Input</figcaption>{media_cell(args.output_root, example.output_dir / "input.jpg", "image")}</figure>
            <figure><figcaption>Original clip</figcaption>{media_cell(args.output_root, example.output_dir / "target.mp4", "video")}</figure>
            <figure><figcaption>Base</figcaption>{media_cell(args.output_root, example.base_video, "video")}</figure>
            <figure><figcaption>LoRA</figcaption>{media_cell(args.output_root, example.lora_video, "video")}</figure>
          </div>
          <details>
            <summary>Prompt and files</summary>
            <p>{prompt}</p>
            <p><code>{sample_rel}</code></p>
          </details>
        </section>
        """)
    body = "\n".join(cards)
    config = html.escape(json.dumps(serializable_args(args), indent=2))
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>BioLab Wan2.2 Test Comparisons</title>
  <style>
    body {{ margin: 0; font-family: system-ui, sans-serif; background: #f5f5f2; color: #1c2520; }}
    main {{ width: min(1500px, calc(100% - 32px)); margin: 24px auto 48px; }}
    h1 {{ margin: 0 0 8px; font-size: 28px; }}
    .subtitle {{ margin: 0 0 24px; color: #526158; }}
    .sample {{ background: white; border: 1px solid #d8ddd6; border-radius: 8px; padding: 16px; margin: 18px 0; }}
    header {{ display: flex; gap: 16px; align-items: baseline; justify-content: space-between; flex-wrap: wrap; }}
    h2 {{ margin: 0; font-size: 18px; }}
    dl {{ display: grid; grid-template-columns: repeat(4, auto auto); gap: 4px 10px; margin: 0; font-size: 13px; }}
    dt {{ color: #667169; }}
    dd {{ margin: 0; font-weight: 650; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, minmax(180px, 1fr)); gap: 12px; margin-top: 14px; }}
    figure {{ margin: 0; border: 1px solid #dde2dc; border-radius: 8px; overflow: hidden; background: #f8f9f7; }}
    figcaption {{ padding: 8px 10px; font-size: 13px; font-weight: 700; border-bottom: 1px solid #dde2dc; }}
    img, video {{ display: block; width: 100%; aspect-ratio: 832 / 480; object-fit: contain; background: #111; }}
    details {{ margin-top: 12px; }}
    summary {{ cursor: pointer; font-weight: 700; }}
    p {{ line-height: 1.45; }}
    code, pre {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
    pre {{ overflow: auto; background: #eef1ed; border-radius: 8px; padding: 12px; }}
    .pending {{ display: grid; place-items: center; aspect-ratio: 832 / 480; color: #7b857d; background: #ecefec; }}
    @media (max-width: 1000px) {{ .grid {{ grid-template-columns: repeat(2, minmax(160px, 1fr)); }} dl {{ grid-template-columns: repeat(2, auto auto); }} }}
    @media (max-width: 620px) {{ main {{ width: min(100% - 20px, 1500px); margin-top: 12px; }} .grid {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <main>
    <h1>BioLab Wan2.2 Test Comparisons</h1>
    <p class="subtitle">Base and LoRA generations use the same test rows, prompts, input frames, seeds, and generation settings.</p>
    {body}
    <details>
      <summary>Run configuration</summary>
      <pre>{config}</pre>
    </details>
  </main>
</body>
</html>
"""
    (args.output_root / "index.html").write_text(document, encoding="utf-8")


def serializable_args(args: argparse.Namespace) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            result[key] = str(value)
        elif isinstance(value, set):
            result[key] = sorted(value)
        else:
            result[key] = value
    return result


def newest_match(patterns: Iterable[str], repo: Path) -> Path | None:
    candidates: list[Path] = []
    for pattern in patterns:
        full_pattern = pattern if Path(pattern).is_absolute() else str(repo / pattern)
        candidates.extend(Path(path) for path in glob.glob(full_pattern, recursive=True))
    candidates = [path for path in candidates if path.is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def resolve_lora_paths(args: argparse.Namespace, repo: Path) -> None:
    if args.auto_lora and args.lora_high_path is None:
        args.lora_high_path = newest_match(args.auto_high_lora_globs, repo)
    if args.auto_lora and args.lora_low_path is None:
        args.lora_low_path = newest_match(args.auto_low_lora_globs, repo)
    if args.lora_high_path is not None:
        args.lora_high_path = resolve_path(repo, str(args.lora_high_path))
    if args.lora_low_path is not None:
        args.lora_low_path = resolve_path(repo, str(args.lora_low_path))


def paths_to_generate(args: argparse.Namespace, examples: list[PreparedExample]) -> dict[str, list[PreparedExample]]:
    variants = set(parse_csv_list(args.variants))
    unknown = variants - {"base", "lora"}
    if unknown:
        raise SystemExit(f"Unknown variant(s): {', '.join(sorted(unknown))}")
    if not variants:
        raise SystemExit("At least one variant is required: base, lora, or base,lora")
    result: dict[str, list[PreparedExample]] = {}
    if "base" in variants:
        result["base"] = [
            example for example in examples
            if args.force or not example.base_video.exists()
        ]
    if "lora" in variants:
        result["lora"] = [
            example for example in examples
            if args.force or not example.lora_video.exists()
        ]
    return result


def validate_generation_args(args: argparse.Namespace, needed: dict[str, list[PreparedExample]]) -> None:
    if needed.get("lora") and args.lora_high_path is None and args.lora_low_path is None:
        raise SystemExit(
            "LoRA generation was requested, but no LoRA checkpoint was provided. "
            "Pass --lora-high-path and/or --lora-low-path, or use --auto-lora after checkpoints exist."
        )
    for label, path in (("high LoRA", args.lora_high_path), ("low LoRA", args.lora_low_path)):
        if path is not None and not path.is_file():
            raise SystemExit(f"Missing {label} checkpoint: {path}")


def lazy_pipeline_imports():
    import torch
    from PIL import Image
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
    from diffsynth.utils.data import save_video

    return torch, Image, ModelConfig, WanVideoPipeline, save_video


def parse_torch_dtype(torch_module, value: str):
    dtype_map = {
        "bf16": torch_module.bfloat16,
        "bfloat16": torch_module.bfloat16,
        "fp16": torch_module.float16,
        "float16": torch_module.float16,
        "fp32": torch_module.float32,
        "float32": torch_module.float32,
    }
    if value not in dtype_map:
        raise SystemExit(f"Unsupported torch dtype: {value}")
    return dtype_map[value]


def configure_offline_model_env(args: argparse.Namespace) -> None:
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.model_base)
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "True"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONNOUSERSITE", "1")


def load_pipeline(args: argparse.Namespace):
    torch, Image, ModelConfig, WanVideoPipeline, save_video = lazy_pipeline_imports()
    configure_offline_model_env(args)
    torch_dtype = parse_torch_dtype(torch, args.torch_dtype)
    model_configs = [
        ModelConfig(model_id=args.model_id, origin_file_pattern="high_noise_model/diffusion_pytorch_model*.safetensors"),
        ModelConfig(model_id=args.model_id, origin_file_pattern="low_noise_model/diffusion_pytorch_model*.safetensors"),
        ModelConfig(model_id=args.model_id, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
        ModelConfig(model_id=args.model_id, origin_file_pattern="Wan2.1_VAE.pth"),
    ]
    tokenizer_config = ModelConfig(path=str(args.tokenizer_path))
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch_dtype,
        device=args.device,
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
        redirect_common_files=False,
        vram_limit=args.vram_limit,
    )
    return pipe, Image, save_video


def load_loras(args: argparse.Namespace, pipe) -> None:
    if args.lora_high_path is not None:
        if pipe.dit is None:
            raise SystemExit("The pipeline has no high-noise DiT to patch.")
        pipe.load_lora(pipe.dit, str(args.lora_high_path), alpha=args.lora_alpha)
    if args.lora_low_path is not None:
        if pipe.dit2 is None:
            raise SystemExit("The pipeline has no low-noise DiT to patch.")
        pipe.load_lora(pipe.dit2, str(args.lora_low_path), alpha=args.lora_alpha)


def generate_one(args: argparse.Namespace, pipe, Image, save_video, example: PreparedExample, output_path: Path) -> None:
    if output_path.exists() and args.force:
        output_path.unlink()
    with Image.open(example.input_image) as image:
        input_image = image.convert("RGB")
    video = pipe(
        prompt=example.prompt,
        negative_prompt=args.negative_prompt,
        input_image=input_image,
        seed=example.seed,
        height=example.height,
        width=example.width,
        num_frames=example.num_frames,
        cfg_scale=args.cfg_scale,
        switch_DiT_boundary=args.switch_dit_boundary,
        num_inference_steps=args.num_inference_steps,
        sigma_shift=args.sigma_shift,
        tiled=args.tiled,
        tile_size=args.tile_size,
        tile_stride=args.tile_stride,
        framewise_decoding=args.framewise_decoding,
    )
    save_video(video, str(output_path), fps=example.save_fps, quality=args.quality)


def run_generation(args: argparse.Namespace, examples: list[PreparedExample], needed: dict[str, list[PreparedExample]]) -> None:
    pipe, Image, save_video = load_pipeline(args)
    if needed.get("base"):
        print(f"Generating {len(needed['base'])} base videos")
        for example in needed["base"]:
            print(f"[base] {example.sample_id}")
            generate_one(args, pipe, Image, save_video, example, example.base_video)
    if needed.get("lora"):
        load_loras(args, pipe)
        print(f"Generating {len(needed['lora'])} LoRA videos")
        for example in needed["lora"]:
            print(f"[lora] {example.sample_id}")
            generate_one(args, pipe, Image, save_video, example, example.lora_video)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate visual base-vs-LoRA Wan2.2 I2V examples from BioLab metadata_test.csv.",
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--metadata-path", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--sample-count", type=int, default=4)
    parser.add_argument("--samples-per-source", type=int, default=0, help="Select the first N metadata rows for each source_dataset; takes precedence over --sample-count.")
    parser.add_argument("--sample-seed", default="biolab-wan-test-compare-v1")
    parser.add_argument("--row-indices", type=parse_int_set, default=None, help="Zero-based metadata rows, for example 0,5,8-10.")
    parser.add_argument("--clip-ids", default="", help="Comma-separated clip_id values to generate.")
    parser.add_argument("--source-datasets", default="", help="Optional comma-separated source_dataset filter.")
    parser.add_argument("--prompt-column", default="prompt")
    parser.add_argument("--input-image-column", default="input_image")
    parser.add_argument("--video-column", default="video")
    parser.add_argument("--num-frames", default="metadata", help="Use 'metadata' or a fixed 4n+1 frame count.")
    parser.add_argument("--max-num-frames", type=int, default=0, help="Cap generated frames. The default 0 uses each ground-truth metadata row's full frame count.")
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--save-fps", default="metadata")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seed-strategy", choices=("increment", "fixed"), default="increment")
    parser.add_argument("--variants", default="base,lora", help="Comma-separated subset of base,lora.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing generated videos.")
    parser.add_argument("--dry-run", action="store_true", help="Write manifest/review scaffolding without loading models.")
    parser.add_argument("--link-inputs", choices=("symlink", "copy", "none"), default="symlink")

    parser.add_argument("--model-base", type=Path, default=DEFAULT_MODEL_BASE)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", default="bf16")
    parser.add_argument("--vram-limit", type=float, default=None)
    parser.add_argument("--lora-high-path", type=Path, default=None)
    parser.add_argument("--lora-low-path", type=Path, default=None)
    parser.add_argument("--lora-alpha", type=float, default=1.0)
    parser.add_argument("--auto-lora", action="store_true", help="Use newest matching high/low LoRA checkpoints under models/train.")
    parser.add_argument(
        "--auto-high-lora-globs",
        nargs="+",
        default=["models/train/**/*high*/**/*.safetensors"],
    )
    parser.add_argument(
        "--auto-low-lora-globs",
        nargs="+",
        default=["models/train/**/*low*/**/*.safetensors"],
    )

    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--cfg-scale", type=float, default=5.0)
    parser.add_argument("--switch-dit-boundary", type=float, default=0.875)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--sigma-shift", type=float, default=5.0)
    parser.add_argument("--quality", type=int, default=5)
    parser.add_argument("--tile-size", type=parse_tuple2, default=(30, 52))
    parser.add_argument("--tile-stride", type=parse_tuple2, default=(15, 26))
    parser.add_argument("--no-tiled", dest="tiled", action="store_false")
    parser.set_defaults(tiled=True)
    parser.add_argument("--framewise-decoding", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo = repo_root()
    os.chdir(repo)

    args.dataset_root = resolve_path(repo, str(args.dataset_root))
    args.output_root = resolve_path(repo, str(args.output_root))
    args.model_base = resolve_path(repo, str(args.model_base))
    args.tokenizer_path = resolve_path(repo, str(args.tokenizer_path))
    if args.metadata_path is None:
        args.metadata_path = args.dataset_root / "metadata_test.csv"
    else:
        args.metadata_path = resolve_path(repo, str(args.metadata_path))
    args.clip_ids = set(parse_csv_list(args.clip_ids))
    args.source_datasets = set(parse_csv_list(args.source_datasets))
    resolve_lora_paths(args, repo)

    if not args.metadata_path.is_file():
        raise SystemExit(f"Missing metadata file: {args.metadata_path}")

    rows = select_rows(
        read_metadata(args.metadata_path),
        sample_count=args.sample_count,
        sample_seed=args.sample_seed,
        samples_per_source=args.samples_per_source,
        row_indices=args.row_indices,
        clip_ids=args.clip_ids,
        source_datasets=args.source_datasets,
    )
    if not rows:
        raise SystemExit("No metadata rows matched the requested selection.")

    examples = prepare_examples(args, rows)
    write_example_sidecars(args, examples)
    write_manifest(args, examples)
    write_review_html(args, examples)

    print(f"Prepared {len(examples)} examples")
    print(f"Manifest: {args.output_root / 'manifest.csv'}")
    print(f"Review HTML: {args.output_root / 'index.html'}")
    if args.lora_high_path:
        print(f"High LoRA: {args.lora_high_path}")
    if args.lora_low_path:
        print(f"Low LoRA: {args.lora_low_path}")

    needed = paths_to_generate(args, examples)
    if args.dry_run:
        print("Dry run only: no model was loaded and no GPU work was started.")
        return 0
    needed = {key: value for key, value in needed.items() if value}
    if not needed:
        print("All requested outputs already exist. Use --force to regenerate.")
        return 0
    validate_generation_args(args, needed)
    run_generation(args, examples, needed)
    write_review_html(args, examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
