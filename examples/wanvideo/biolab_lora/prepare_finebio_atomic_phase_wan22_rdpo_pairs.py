#!/usr/bin/env python3
"""Plan, generate, mix, and verify latent RDPO pairs for BioLab Wan2.2.

This is an additive implementation of Algorithm 1 in
https://arxiv.org/abs/2506.18655.  For each real training clip it:

1. runs a normal T-to-0 Wan trajectory and keeps both its final latent (the
   paper's ``x_model`` loser) and its intermediate latent at ``t``;
2. forward-noises the real latent K independent times at the same ``t``;
3. selects the noised-real candidate with minimum latent L2 distance to the
   model trajectory;
4. reverse-denoises that candidate from t to 0 to obtain ``x_preferred``;
5. saves preferred/model clean latents with complete provenance and, by
   default, the real latent too; ``--omit-real-latent`` avoids that duplicate.

K is intentionally configurable because the paper does not disclose it.  The
paper's 42/50 and 40/50 schedules map to descending scheduler indices 8 and 10.
Only source ``split=train`` rows can enter an optimization manifest.  Decoded
MP4s are optional audit artifacts; training consumes lossless latent tensors.

Typical first-stage pilot:

  python prepare_finebio_atomic_phase_wan22_rdpo_pairs.py --action plan \
    --pair-root outputs/wan22_rdpo_pairs/iter1 --stage iter1 \
    --reverse-steps 42 --exact-num-frames 81 --max-pairs 64
  python prepare_finebio_atomic_phase_wan22_rdpo_pairs.py --action generate \
    --pair-root outputs/wan22_rdpo_pairs/iter1
  python prepare_finebio_atomic_phase_wan22_rdpo_pairs.py --action verify \
    --pair-root outputs/wan22_rdpo_pairs/iter1

Run ``plan`` again with the same complete model/checkpoint arguments before a
real generation if they differ from the defaults; ``generate`` fails closed on
plan/config drift.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from wan22_rdpo_common import (
    PAIR_SCHEMA,
    PAIR_SCHEMA_VERSION,
    atomic_write_json,
    atomic_write_jsonl,
    canonical_json_sha256,
    pair_record_embeds_real,
    read_jsonl,
    reverse_steps_to_start_index,
    sha256_file,
    tensor_sha256,
    validate_pair_latents,
    validate_pair_record,
)


SCRIPT = Path(__file__).resolve()
REPO_ROOT = SCRIPT.parents[3]
DEFAULT_DATASET = Path(
    "/workspace/yifu/data/"
    "finebio_atomic_phase_wan22_step2_exactpts_16fps_512x384_337f_v1"
)
DEFAULT_CURRICULUM_METADATA = (
    DEFAULT_DATASET / "curriculum_length_121_161_337_v1" / "metadata_train_le337.csv"
)
DEFAULT_MODEL_BASE = REPO_ROOT / "models"
DEFAULT_MODEL_ID = "Wan-AI/Wan2.2-I2V-A14B"
DEFAULT_TOKENIZER = DEFAULT_MODEL_BASE / DEFAULT_MODEL_ID / "google/umt5-xxl"
DEFAULT_S3_ROOT = (
    DEFAULT_MODEL_BASE
    / "train"
    / "finebio_step2_v5_512x384_wan22_i2v_a14b_r128_6gpu_seed17_"
    "length_curriculum_v1_20260731"
)
DEFAULT_S3_HIGH = DEFAULT_S3_ROOT / "high_noise/stage3_le337f/step-816.safetensors"
DEFAULT_S3_LOW = DEFAULT_S3_ROOT / "low_noise/stage3_le337f/step-816.safetensors"
DEFAULT_PAIR_ROOT = REPO_ROOT / "outputs/wan22_rdpo_pairs/iter1"
DEFAULT_NEGATIVE_PROMPT = (
    "overexposed, blurred, low quality, compression artifacts, subtitles, text, "
    "deformed hands, fused fingers, malformed tools, duplicate objects, still image"
)


def path_arg(value: str) -> Path:
    return Path(value).expanduser().resolve()


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def tuple2(value: str) -> tuple[int, int]:
    left, separator, right = value.partition(",")
    if not separator:
        raise argparse.ArgumentTypeError("expected two comma-separated integers")
    parsed = (int(left), int(right))
    if min(parsed) <= 0:
        raise argparse.ArgumentTypeError("both values must be positive")
    return parsed


def resolve_from(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def optional_file_provenance(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def stable_order_key(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def derived_seed(seed: int, pair_id: str, label: str, index: int = 0) -> int:
    payload = f"{seed}:{pair_id}:{label}:{index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def normalized_sha256(value: Any, *, name: str) -> str:
    digest = str(value).strip().lower()
    if len(digest) != 64:
        raise ValueError(f"{name} must be a 64-character SHA-256 digest")
    try:
        int(digest, 16)
    except ValueError as error:
        raise ValueError(f"{name} is not hexadecimal") from error
    return digest


def verify_frozen_source(row: dict[str, Any]) -> None:
    checks = {
        "prompt_sha256": hashlib.sha256(row["prompt"].encode("utf-8")).hexdigest(),
        "input_image_sha256": sha256_file(row["input_image"]),
        "real_video_sha256": sha256_file(row["real_video"]),
    }
    for field, actual in checks.items():
        expected = normalized_sha256(row[field], name=f"{row['pair_id']}:{field}")
        if actual != expected:
            raise ValueError(
                f"{row['pair_id']}: frozen source mismatch for {field}: "
                f"expected {expected}, got {actual}"
            )


def verify_record_against_plan(
    record: dict[str, Any],
    row: dict[str, Any],
    config: dict[str, Any],
) -> None:
    if record.get("plan_fingerprint") != config["fingerprint"]:
        raise ValueError("record plan fingerprint mismatch")
    for field in (
        "pair_id",
        "clip_id",
        "source_video_id",
        "split",
        "prompt",
        "prompt_sha256",
        "input_image",
        "input_image_sha256",
        "real_video",
        "real_video_sha256",
        "num_frames",
        "width",
        "height",
        "fps",
        "source_metadata",
    ):
        if record.get(field) != row.get(field):
            raise ValueError(f"record {field} does not match frozen plan")

    generation = config["generation"]
    expected_config_fields = {
        "stage": config["stage"],
        "total_steps": generation["total_steps"],
        "reverse_steps": generation["reverse_steps"],
        "start_index": generation["start_index"],
        "candidate_count": generation["candidate_count"],
        "cfg_scale": generation["cfg_scale"],
        "negative_prompt": generation["negative_prompt"],
        "sigma_shift": generation["sigma_shift"],
        "switch_dit_boundary": generation["switch_dit_boundary"],
        "rand_device": generation["rand_device"],
    }
    for field, expected in expected_config_fields.items():
        if record.get(field) != expected:
            raise ValueError(f"record {field} does not match frozen generation config")
    expected_real = bool(generation.get("store_real_latent", True))
    if pair_record_embeds_real(record) != expected_real:
        raise ValueError("record real-latent payload does not match frozen plan")

    expected_model_seed = derived_seed(generation["seed"], row["pair_id"], "model")
    if record.get("model_seed") != expected_model_seed:
        raise ValueError("record model_seed does not match frozen generation config")
    expected_candidate_seeds = [
        derived_seed(generation["seed"], row["pair_id"], "candidate", candidate_id)
        for candidate_id in range(generation["candidate_count"])
    ]
    if record.get("candidate_seeds") != expected_candidate_seeds:
        raise ValueError("record candidate_seeds do not match frozen generation config")


def plan_config(args: argparse.Namespace) -> dict[str, Any]:
    start_index = reverse_steps_to_start_index(args.total_steps, args.reverse_steps)
    checkpoints = {
        "preset_high": optional_file_provenance(args.preset_high_lora),
        "preset_low": optional_file_provenance(args.preset_low_lora),
        "current_rdpo_high": optional_file_provenance(args.current_rdpo_high_lora),
        "current_rdpo_low": optional_file_provenance(args.current_rdpo_low_lora),
    }
    config = {
        "schema": "biolab-wan22-rdpo-plan",
        "schema_version": 1,
        "paper": "https://arxiv.org/abs/2506.18655",
        "stage": args.stage,
        "source": {
            "dataset_root": str(args.dataset_root),
            "metadata": str(args.source_metadata),
            "metadata_sha256": sha256_file(args.source_metadata),
            "required_split": "train",
            "exact_num_frames": args.exact_num_frames or None,
            "max_pairs": args.max_pairs or None,
            "selection_seed": args.selection_seed,
        },
        "model": {
            "model_base": str(args.model_base),
            "model_id": args.model_id,
            "tokenizer": str(args.tokenizer),
            "checkpoints": checkpoints,
            "initialization_recipe": {
                "name": "FineBio Step-2 v5 512x384 length curriculum",
                "chain": [
                    "base Wan2.2",
                    "cumulative <=121 frames",
                    "weights-only warm start cumulative <=161 frames",
                    "weights-only warm start cumulative <=337 frames",
                ],
                "reference_checkpoint": (
                    "stage3_le337f/step-816.safetensors immutable pin"
                ),
                "source_lora": {
                    "rank": 128,
                    "alpha": 128,
                    "target_modules": "q,k,v,o,ffn.0,ffn.2",
                    "learning_rate": 1e-4,
                },
                "expert_chains": "high and low noise experts trained independently",
            },
            "lora_scale": args.lora_scale,
            "dtype": "bfloat16",
        },
        "generation": {
            "total_steps": args.total_steps,
            "reverse_steps": args.reverse_steps,
            "start_index": start_index,
            "candidate_count": args.candidate_count,
            "candidate_count_source": "user configured; K is undisclosed by RDPO",
            "seed": args.seed,
            "rand_device": args.rand_device,
            "cfg_scale": args.cfg_scale,
            "negative_prompt": args.negative_prompt,
            "sigma_shift": args.sigma_shift,
            "switch_dit_boundary": args.switch_dit_boundary,
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
            "tile_size": list(args.tile_size),
            "tile_stride": list(args.tile_stride),
            "decode_audit": args.decode_audit,
            "audit_quality": args.audit_quality,
        },
        "algorithm_interpretation": {
            "model_branch": (
                "Algorithm 1 literal reading: maximally noised real latent; at sigma=1 "
                "this is ordinary Gaussian initialization"
            ),
            "selected_variable": (
                "denoise the minimum-L2 candidate x_t_preferred; the paper's final "
                "pseudocode line uses an inconsistent hat variable"
            ),
            "reverse_step_mapping": "descending index = total_steps - reverse_steps",
        },
    }
    if args.omit_real_latent:
        config["generation"]["store_real_latent"] = False
    config["fingerprint"] = canonical_json_sha256(config)
    return config


def plan_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = read_csv_rows(args.source_metadata)
    selected: list[dict[str, Any]] = []
    seen_clips: set[str] = set()
    for source in rows:
        if source.get("split") != "train":
            continue
        clip_id = str(source.get("clip_id", ""))
        if not clip_id or clip_id in seen_clips:
            raise ValueError(f"missing or duplicate clip_id: {clip_id!r}")
        seen_clips.add(clip_id)
        num_frames = int(source["num_frames"])
        if num_frames < 1 or (num_frames - 1) % 4:
            raise ValueError(f"{clip_id}: invalid Wan frame count {num_frames}")
        if args.exact_num_frames and num_frames != args.exact_num_frames:
            continue
        if int(source.get("output_width", args.width)) != args.width:
            raise ValueError(f"{clip_id}: source width does not match --width")
        if int(source.get("output_height", args.height)) != args.height:
            raise ValueError(f"{clip_id}: source height does not match --height")
        video = resolve_from(args.dataset_root, source["video"])
        input_image = resolve_from(args.dataset_root, source["input_image"])
        if not video.is_file() or not input_image.is_file():
            raise FileNotFoundError(f"{clip_id}: missing video or input image")
        pair_id = f"{args.stage}__{clip_id}"
        prompt_sha256 = normalized_sha256(
            source.get("prompt_sha256"), name=f"{clip_id}:prompt_sha256"
        )
        input_image_sha256 = normalized_sha256(
            source.get("input_image_sha256"), name=f"{clip_id}:input_image_sha256"
        )
        real_video_sha256 = normalized_sha256(
            source.get("video_sha256"), name=f"{clip_id}:video_sha256"
        )
        selected.append(
            {
                "pair_id": pair_id,
                "clip_id": clip_id,
                "source_video_id": source["source_video_id"],
                "split": "train",
                "prompt": source["prompt"],
                "prompt_sha256": prompt_sha256,
                "real_video": str(video),
                "real_video_sha256": real_video_sha256,
                "input_image": str(input_image),
                "input_image_sha256": input_image_sha256,
                "num_frames": num_frames,
                "width": args.width,
                "height": args.height,
                "fps": float(source.get("processed_fps", args.fps)),
                "source_metadata": source,
            }
        )
    selected.sort(key=lambda row: stable_order_key(args.selection_seed, row["pair_id"]))
    if args.max_pairs:
        selected = selected[: args.max_pairs]
    if not selected:
        raise ValueError("selection produced no train rows")
    selected.sort(key=lambda row: row["pair_id"])
    for row in selected:
        verify_frozen_source(row)
    return selected


def action_plan(args: argparse.Namespace) -> None:
    if not args.source_metadata.is_file():
        raise FileNotFoundError(args.source_metadata)
    config = plan_config(args)
    rows = plan_rows(args)
    args.pair_root.mkdir(parents=True, exist_ok=True)
    config_path = args.pair_root / "plan_config.json"
    plan_path = args.pair_root / "plan.jsonl"
    if (config_path.exists() or plan_path.exists()) and not args.force:
        if config_path.is_file() and plan_path.is_file():
            old_config = json.loads(config_path.read_text(encoding="utf-8"))
            old_rows = read_jsonl(plan_path)
            if old_config == config and old_rows == rows:
                print(f"Plan already matches at {args.pair_root} ({len(rows)} rows)")
                return
        raise FileExistsError(
            f"plan artifacts already exist under {args.pair_root}; use --force to replace"
        )
    atomic_write_json(config_path, config)
    atomic_write_jsonl(plan_path, rows)
    summary = {
        "pairs": len(rows),
        "frames": sum(int(row["num_frames"]) for row in rows),
        "source_videos": len({row["source_video_id"] for row in rows}),
        "frame_counts": sorted({int(row["num_frames"]) for row in rows}),
        "config_fingerprint": config["fingerprint"],
    }
    atomic_write_json(args.pair_root / "plan_summary.json", summary)
    print(json.dumps(summary, indent=2))


def configure_offline(args: argparse.Namespace) -> None:
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.model_base)
    os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "True")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONNOUSERSITE", "1")


def validate_model_files(args: argparse.Namespace) -> None:
    model = args.model_base / args.model_id
    required = [
        model / "Wan2.1_VAE.pth",
        model / "models_t5_umt5-xxl-enc-bf16.pth",
        model / "high_noise_model/diffusion_pytorch_model.safetensors.index.json",
        model / "low_noise_model/diffusion_pytorch_model.safetensors.index.json",
        args.tokenizer / "tokenizer.json",
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "missing Wan model files: " + ", ".join(map(str, missing))
        )


def load_pipeline(args: argparse.Namespace):
    import torch
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline

    configure_offline(args)
    validate_model_files(args)
    configs = [
        ModelConfig(
            model_id=args.model_id,
            origin_file_pattern="high_noise_model/diffusion_pytorch_model*.safetensors",
        ),
        ModelConfig(
            model_id=args.model_id,
            origin_file_pattern="low_noise_model/diffusion_pytorch_model*.safetensors",
        ),
        ModelConfig(
            model_id=args.model_id,
            origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
        ),
        ModelConfig(model_id=args.model_id, origin_file_pattern="Wan2.1_VAE.pth"),
    ]
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=args.device,
        model_configs=configs,
        tokenizer_config=ModelConfig(path=str(args.tokenizer)),
        redirect_common_files=False,
        vram_limit=args.vram_limit,
    )
    for model_name, paths in (
        ("dit", (args.preset_high_lora, args.current_rdpo_high_lora)),
        ("dit2", (args.preset_low_lora, args.current_rdpo_low_lora)),
    ):
        model = getattr(pipe, model_name)
        if model is None:
            raise RuntimeError(f"Wan pipeline is missing {model_name}")
        for path in paths:
            if path is not None:
                pipe.load_lora(model, str(path), alpha=args.lora_scale)
    return pipe


def make_video_operator(args: argparse.Namespace, num_frames: int):
    from diffsynth.core import UnifiedDataset

    return UnifiedDataset.default_video_operator(
        base_path="",
        height=args.height,
        width=args.width,
        max_pixels=args.width * args.height,
        height_division_factor=16,
        width_division_factor=16,
        num_frames=num_frames,
        time_division_factor=4,
        time_division_remainder=1,
    )


def prepare_pipeline_inputs(
    pipe,
    row: dict[str, Any],
    video,
    image,
    args: argparse.Namespace,
    model_seed: int,
):
    pipe.scheduler.set_timesteps(
        args.total_steps,
        shift=args.sigma_shift,
        training=True,
    )
    inputs_posi = {
        "prompt": row["prompt"],
        "vap_prompt": " ",
        "tea_cache_l1_thresh": None,
        "tea_cache_model_id": "",
        "num_inference_steps": args.total_steps,
    }
    inputs_nega = {
        "negative_prompt": args.negative_prompt,
        "negative_vap_prompt": " ",
        "tea_cache_l1_thresh": None,
        "tea_cache_model_id": "",
        "num_inference_steps": args.total_steps,
    }
    inputs_shared = {
        "input_image": image,
        "end_image": None,
        "input_video": video,
        "denoising_strength": 1.0,
        "control_video": None,
        "reference_image": None,
        "camera_control_direction": None,
        "camera_control_speed": 1 / 54,
        "camera_control_origin": (
            0,
            0.532139961,
            0.946026558,
            0.5,
            0.5,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            1,
            0,
        ),
        "vace_video": None,
        "vace_video_mask": None,
        "vace_reference_image": None,
        "vace_scale": 1.0,
        "seed": model_seed,
        "rand_device": args.rand_device,
        "height": args.height,
        "width": args.width,
        "num_frames": int(row["num_frames"]),
        "cfg_scale": args.cfg_scale,
        "cfg_merge": False,
        "sigma_shift": args.sigma_shift,
        "motion_bucket_id": None,
        "longcat_video": None,
        "tiled": True,
        "tile_size": args.tile_size,
        "tile_stride": args.tile_stride,
        "sliding_window_size": None,
        "sliding_window_stride": None,
        "input_audio": None,
        "audio_sample_rate": 16000,
        "s2v_pose_video": None,
        "audio_embeds": None,
        "s2v_pose_latents": None,
        "motion_video": None,
        "animate_pose_video": None,
        "animate_face_video": None,
        "animate_inpaint_video": None,
        "animate_mask_video": None,
        "vap_video": None,
        "wantodance_music_path": None,
        "wantodance_reference_image": None,
        "wantodance_fps": 30.0,
        "wantodance_keyframes": None,
        "wantodance_keyframes_mask": None,
        "framewise_decoding": False,
    }
    for unit in pipe.units:
        inputs_shared, inputs_posi, inputs_nega = pipe.unit_runner(
            unit, pipe, inputs_shared, inputs_posi, inputs_nega
        )
    if "input_latents" not in inputs_shared:
        raise RuntimeError("Wan pipeline did not encode the real video")
    return inputs_shared, inputs_posi, inputs_nega


def _select_models_for_timestep(
    pipe, models, timestep_value: float, boundary: float, using_low: bool
):
    should_use_low = pipe.dit2 is not None and timestep_value < boundary * 1000
    if should_use_low != using_low:
        names = (
            pipe.in_iteration_models_2 if should_use_low else pipe.in_iteration_models
        )
        pipe.load_models_to_device(names)
        models["dit"] = pipe.dit2 if should_use_low else pipe.dit
        if "vace" in models:
            models["vace"] = pipe.vace2 if should_use_low else pipe.vace
    return should_use_low


def denoise_from_index(
    pipe,
    initial_latents,
    inputs_shared,
    inputs_posi,
    inputs_nega,
    *,
    start_index: int,
    cfg_scale: float,
    switch_dit_boundary: float,
    capture_index: int | None = None,
):

    pipe.load_models_to_device(pipe.in_iteration_models)
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    latents = initial_latents.clone()
    captured = None
    using_low = False
    for progress_id in range(start_index, len(pipe.scheduler.timesteps)):
        if capture_index is not None and progress_id == capture_index:
            captured = latents.clone()
        scalar_timestep = pipe.scheduler.timesteps[progress_id]
        using_low = _select_models_for_timestep(
            pipe,
            models,
            float(scalar_timestep.item()),
            switch_dit_boundary,
            using_low,
        )
        timestep = scalar_timestep.unsqueeze(0).to(
            dtype=pipe.torch_dtype, device=pipe.device
        )
        shared = dict(inputs_shared)
        shared["latents"] = latents
        prediction_posi = pipe.model_fn(
            **models, **shared, **inputs_posi, timestep=timestep
        )
        if cfg_scale == 1.0:
            prediction = prediction_posi
        else:
            prediction_nega = pipe.model_fn(
                **models, **shared, **inputs_nega, timestep=timestep
            )
            prediction = prediction_nega + cfg_scale * (
                prediction_posi - prediction_nega
            )
        latents = pipe.scheduler.step(prediction, scalar_timestep, latents)
        if "first_frame_latents" in inputs_shared:
            latents[:, :, 0:1] = inputs_shared["first_frame_latents"]
    if capture_index is not None and captured is None:
        raise RuntimeError(f"trajectory never reached capture index {capture_index}")
    return latents, captured


def save_latents_atomic(
    path: Path, tensors: dict[str, Any], *, require_real: bool = True
) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp-{os.getpid()}.safetensors")
    payload = {
        key: value.detach().to(device="cpu").contiguous()
        for key, value in tensors.items()
    }
    validate_pair_latents(payload, require_real=require_real)
    save_file(payload, str(temporary))
    os.replace(temporary, path)


def decode_audit_video(
    pipe, latents, destination: Path, args: argparse.Namespace
) -> None:
    from diffsynth.utils.data import save_video

    pipe.load_models_to_device(["vae"])
    decoded = pipe.vae.decode(
        latents,
        device=pipe.device,
        tiled=True,
        tile_size=args.tile_size,
        tile_stride=args.tile_stride,
    )
    video = pipe.vae_output_to_video(decoded)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.tmp-{os.getpid()}.mp4")
    try:
        save_video(
            video,
            str(temporary),
            fps=args.fps,
            quality=args.audit_quality,
            ffmpeg_params=["-movflags", "+faststart"],
        )
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def pair_artifact_paths(pair_root: Path, pair_id: str) -> tuple[Path, Path]:
    safe_name = hashlib.sha256(pair_id.encode("utf-8")).hexdigest()[:16]
    return (
        pair_root / "records" / f"{safe_name}.json",
        pair_root / "latents" / f"{safe_name}.safetensors",
    )


def reusable_pair_record(
    row: dict[str, Any],
    args: argparse.Namespace,
    config: dict[str, Any],
) -> bool:
    if args.force:
        return False
    record_path, _ = pair_artifact_paths(args.pair_root, row["pair_id"])
    if not record_path.is_file():
        return False
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("pair_id") != row["pair_id"]:
        raise ValueError(f"record hash collision at {record_path}")
    if record.get("plan_fingerprint") != config["fingerprint"]:
        raise ValueError(
            f"stale record from another frozen plan at {record_path}; "
            "regenerate intentionally with --force"
        )
    verify_record_against_plan(record, row, config)
    validate_pair_record(record, require_files=True)
    return True


def generate_one(
    pipe, row: dict[str, Any], args: argparse.Namespace, config: dict[str, Any]
):
    import torch
    from PIL import Image

    pair_id = row["pair_id"]
    record_path, latent_path = pair_artifact_paths(args.pair_root, pair_id)
    safe_name = latent_path.stem
    if reusable_pair_record(row, args, config):
        print(f"[skip] {pair_id}", flush=True)
        return
    if latent_path.exists() and not args.force:
        # A process can die after the atomic latent rename but before its JSON
        # record commit. Deterministic frozen-plan seeds make regeneration and
        # atomic replacement the safe no-FORCE recovery operation.
        print(
            f"[recover] {pair_id}: deterministically replacing orphan latent "
            f"{latent_path}",
            flush=True,
        )

    verify_frozen_source(row)
    operator = make_video_operator(args, int(row["num_frames"]))
    video = operator(row["real_video"])
    if len(video) != int(row["num_frames"]):
        raise ValueError(
            f"{pair_id}: loaded {len(video)} frames, expected {row['num_frames']}"
        )
    with Image.open(row["input_image"]) as handle:
        image = handle.convert("RGB")
    if image.size != (args.width, args.height):
        raise ValueError(
            f"{pair_id}: input image is {image.size}, expected {(args.width, args.height)}"
        )

    model_seed = derived_seed(args.seed, pair_id, "model")
    shared, positive, negative = prepare_pipeline_inputs(
        pipe, row, video, image, args, model_seed
    )
    real_latents = shared["input_latents"].detach().clone()
    start_index = reverse_steps_to_start_index(args.total_steps, args.reverse_steps)
    model_final, model_at_t = denoise_from_index(
        pipe,
        shared["latents"],
        shared,
        positive,
        negative,
        start_index=0,
        cfg_scale=args.cfg_scale,
        switch_dit_boundary=args.switch_dit_boundary,
        capture_index=start_index,
    )

    candidate_distances: list[float] = []
    candidate_seeds: list[int] = []
    selected_latent = None
    selected_index = -1
    timestep = pipe.scheduler.timesteps[start_index]
    for candidate_id in range(args.candidate_count):
        candidate_seed = derived_seed(args.seed, pair_id, "candidate", candidate_id)
        candidate_seeds.append(candidate_seed)
        noise = pipe.generate_noise(
            tuple(real_latents.shape),
            seed=candidate_seed,
            rand_device=args.rand_device,
        ).to(dtype=pipe.torch_dtype, device=pipe.device)
        candidate = pipe.scheduler.add_noise(real_latents, noise, timestep=timestep)
        distance_candidate = candidate
        distance_model = model_at_t
        if "first_frame_latents" in shared:
            candidate[:, :, 0:1] = shared["first_frame_latents"]
            distance_candidate = candidate[:, :, 1:]
            distance_model = model_at_t[:, :, 1:]
        distance = torch.mean(
            (distance_candidate.float() - distance_model.float()).square()
        ).item()
        candidate_distances.append(float(distance))
        if selected_latent is None or distance < candidate_distances[selected_index]:
            selected_latent = candidate.clone()
            selected_index = candidate_id
    if selected_latent is None:
        raise RuntimeError("candidate selection produced no latent")

    preferred_final, _ = denoise_from_index(
        pipe,
        selected_latent,
        shared,
        positive,
        negative,
        start_index=start_index,
        cfg_scale=args.cfg_scale,
        switch_dit_boundary=args.switch_dit_boundary,
    )
    store_real_latent = bool(config["generation"].get("store_real_latent", True))
    latent_payload = {
        "preferred": preferred_final,
        "model": model_final,
    }
    if store_real_latent:
        latent_payload["real"] = real_latents
    real_latent_digest = tensor_sha256(real_latents)
    save_latents_atomic(latent_path, latent_payload, require_real=store_real_latent)

    audit: dict[str, Any] | None = None
    if args.decode_audit:
        preferred_video = args.pair_root / "audit_videos/preferred" / f"{safe_name}.mp4"
        model_video = args.pair_root / "audit_videos/model" / f"{safe_name}.mp4"
        decode_audit_video(pipe, preferred_final, preferred_video, args)
        decode_audit_video(pipe, model_final, model_video, args)
        audit = {
            "preferred_video": str(preferred_video.resolve()),
            "preferred_video_sha256": sha256_file(preferred_video),
            "model_video": str(model_video.resolve()),
            "model_video_sha256": sha256_file(model_video),
        }

    record = {
        "schema": PAIR_SCHEMA,
        "schema_version": PAIR_SCHEMA_VERSION,
        "pair_id": pair_id,
        "clip_id": row["clip_id"],
        "split": "train",
        "source_video_id": row["source_video_id"],
        "prompt": row["prompt"],
        "prompt_sha256": row["prompt_sha256"],
        "input_image": row["input_image"],
        "input_image_sha256": row["input_image_sha256"],
        "real_video": row["real_video"],
        "real_video_sha256": row["real_video_sha256"],
        "latents_path": str(latent_path.resolve()),
        "latents_sha256": sha256_file(latent_path),
        "latent_shape": list(real_latents.shape),
        "latent_dtype": str(real_latents.dtype).replace("torch.", ""),
        "latent_payload_keys": list(latent_payload),
        "real_latent_provenance": {
            "embedded": store_real_latent,
            "sha256": real_latent_digest,
            "shape": list(real_latents.shape),
            "dtype": str(real_latents.dtype).replace("torch.", ""),
            "real_video_sha256": row["real_video_sha256"],
        },
        "num_frames": int(row["num_frames"]),
        "width": args.width,
        "height": args.height,
        "fps": float(row["fps"]),
        "stage": args.stage,
        "plan_fingerprint": config["fingerprint"],
        "total_steps": args.total_steps,
        "reverse_steps": args.reverse_steps,
        "start_index": start_index,
        "start_timestep": float(timestep.item()),
        "start_sigma": float(pipe.scheduler.sigmas[start_index].item()),
        "sigma_shift": args.sigma_shift,
        "switch_dit_boundary": args.switch_dit_boundary,
        "cfg_scale": args.cfg_scale,
        "negative_prompt": args.negative_prompt,
        "rand_device": args.rand_device,
        "model_seed": model_seed,
        "candidate_count": args.candidate_count,
        "candidate_seeds": candidate_seeds,
        "candidate_distances": candidate_distances,
        "selected_candidate": selected_index,
        "selected_distance": candidate_distances[selected_index],
        "distance_reduction": "mean squared L2 over latent elements",
        "source_metadata": row["source_metadata"],
        "audit": audit,
    }
    validate_pair_record(record, require_files=True)
    atomic_write_json(record_path, record)
    print(
        f"[generated] {pair_id} {row['num_frames']}f start={start_index} "
        f"candidate={selected_index}/{args.candidate_count} "
        f"distance={candidate_distances[selected_index]:.8f}",
        flush=True,
    )
    del video, shared, positive, negative, real_latents, model_final, model_at_t
    del selected_latent, preferred_final
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def balanced_shards(rows: list[dict[str, Any]], world_size: int):
    shards: list[list[dict[str, Any]]] = [[] for _ in range(world_size)]
    loads = [0] * world_size
    for row in sorted(
        rows, key=lambda value: (-int(value["num_frames"]), value["pair_id"])
    ):
        rank = min(range(world_size), key=lambda value: (loads[value], value))
        shards[rank].append(row)
        loads[rank] += int(row["num_frames"])
    return shards, loads


def read_frozen_plan(args: argparse.Namespace):
    config_path = args.pair_root / "plan_config.json"
    plan_path = args.pair_root / "plan.jsonl"
    if not config_path.is_file() or not plan_path.is_file():
        raise FileNotFoundError(f"run --action plan first under {args.pair_root}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = plan_config(args)
    if config != expected:
        raise ValueError(
            "CLI/model/checkpoint configuration differs from the frozen plan; "
            "use the original arguments or intentionally replace it with plan --force"
        )
    rows = read_jsonl(plan_path)
    if not rows:
        raise ValueError("frozen plan is empty")
    return config, rows


def action_generate(args: argparse.Namespace) -> None:
    if not 0 <= args.rank < args.world_size:
        raise ValueError("rank must satisfy 0 <= rank < world_size")
    config, rows = read_frozen_plan(args)
    shards, loads = balanced_shards(rows, args.world_size)
    selected = shards[args.rank]
    print(
        f"rank {args.rank}/{args.world_size}: {len(selected)} pairs, "
        f"balanced frame loads={loads}",
        flush=True,
    )
    if not selected:
        print("deterministic shard is empty; skipping Wan expert loading", flush=True)
        return
    if not args.force:
        pending: list[dict[str, Any]] = []
        for row in selected:
            pair_id = row["pair_id"]
            if reusable_pair_record(row, args, config):
                print(f"[skip] {pair_id}", flush=True)
            else:
                pending.append(row)
        if not pending:
            print(
                f"rank {args.rank}: all {len(selected)} records validated; "
                "skipping Wan expert loading",
                flush=True,
            )
            return
        print(
            f"rank {args.rank}: {len(pending)}/{len(selected)} pairs require generation",
            flush=True,
        )
        selected = pending
    pipe = load_pipeline(args)
    import torch

    with torch.inference_mode():
        for row in selected:
            generate_one(pipe, row, args, config)


def action_verify(args: argparse.Namespace) -> None:
    from safetensors.torch import load_file

    config_path = args.pair_root / "plan_config.json"
    plan_path = args.pair_root / "plan.jsonl"
    if not config_path.is_file() or not plan_path.is_file():
        raise FileNotFoundError("pair root has no frozen plan")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        config.get("schema") != "biolab-wan22-rdpo-plan"
        or config.get("schema_version") != 1
    ):
        raise ValueError("pair root has an unsupported frozen-plan schema")
    stored_fingerprint = config.get("fingerprint")
    fingerprint_payload = dict(config)
    fingerprint_payload.pop("fingerprint", None)
    if stored_fingerprint != canonical_json_sha256(fingerprint_payload):
        raise ValueError("frozen-plan fingerprint mismatch")
    plan = read_jsonl(plan_path)
    if not plan:
        raise ValueError("frozen pair plan is empty")

    completion_path = args.pair_root / "PAIR_GENERATION_COMPLETE.json"
    atomic_write_json(
        completion_path,
        {
            "schema": "biolab-wan22-rdpo-verification",
            "schema_version": 1,
            "complete": False,
            "status": "verification_in_progress",
            "planned_pairs": len(plan),
            "plan_fingerprint": stored_fingerprint,
        },
    )
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_pairs: set[str] = set()
    for row in plan:
        safe_name = hashlib.sha256(row["pair_id"].encode("utf-8")).hexdigest()[:16]
        record_path = args.pair_root / "records" / f"{safe_name}.json"
        try:
            if not record_path.is_file():
                raise FileNotFoundError(record_path)
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if record["pair_id"] != row["pair_id"]:
                raise ValueError("record pair_id does not match plan")
            verify_record_against_plan(record, row, config)
            validate_pair_record(record, require_files=True)
            if record["pair_id"] in seen_pairs:
                raise ValueError("duplicate pair_id")
            tensors = load_file(record["latents_path"], device="cpu")
            embeds_real = pair_record_embeds_real(record)
            shape = validate_pair_latents(tensors, require_real=embeds_real)
            expected_keys = record.get(
                "latent_payload_keys", ["preferred", "model", "real"]
            )
            if set(tensors) != set(expected_keys):
                raise ValueError("stored latent keys do not match pair provenance")
            if list(shape) != record.get("latent_shape"):
                raise ValueError("stored latent shape does not match pair record")
            dtype = str(tensors["preferred"].dtype).replace("torch.", "")
            if dtype != record.get("latent_dtype"):
                raise ValueError("stored latent dtype does not match pair record")
            provenance = record.get("real_latent_provenance")
            if (
                embeds_real
                and provenance is not None
                and tensor_sha256(tensors["real"]) != provenance["sha256"]
            ):
                raise ValueError("stored real latent SHA-256 mismatch")
            expected_t = (int(record["num_frames"]) - 1) // 4 + 1
            if shape[2] != expected_t:
                raise ValueError(
                    f"latent temporal length {shape[2]} != expected {expected_t}"
                )
            seen_pairs.add(record["pair_id"])
            records.append(record)
        except Exception as error:  # collect a complete verification report
            errors.append(f"{row['pair_id']}: {type(error).__name__}: {error}")
    report = {
        "schema": "biolab-wan22-rdpo-verification",
        "schema_version": 1,
        "complete": not errors and len(records) == len(plan),
        "planned_pairs": len(plan),
        "verified_pairs": len(records),
        "source_videos": len({record["source_video_id"] for record in records}),
        "stages": sorted({record["stage"] for record in records}),
        "errors": errors,
        "plan_fingerprint": config.get("fingerprint"),
    }
    atomic_write_json(args.pair_root / "verification.json", report)
    if report["complete"]:
        records.sort(key=lambda row: row["pair_id"])
        atomic_write_jsonl(args.pair_root / "metadata.jsonl", records)
        atomic_write_json(
            completion_path,
            {
                **report,
                "metadata_sha256": sha256_file(args.pair_root / "metadata.jsonl"),
            },
        )
    else:
        atomic_write_json(completion_path, report)
    print(json.dumps(report, indent=2))
    if not report["complete"]:
        raise SystemExit(1)


def action_mix(args: argparse.Namespace) -> None:
    if len(args.source_pair_root) < 2:
        raise ValueError("mix requires at least two --source-pair-root values")
    source_rows: list[tuple[Path, list[dict[str, Any]]]] = []
    for root in args.source_pair_root:
        verification_path = root / "verification.json"
        completion_path = root / "PAIR_GENERATION_COMPLETE.json"
        metadata_path = root / "metadata.jsonl"
        if not all(
            path.is_file()
            for path in (verification_path, completion_path, metadata_path)
        ):
            raise FileNotFoundError(f"unverified pair root: {root}")
        verification = json.loads(verification_path.read_text(encoding="utf-8"))
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        if verification.get("complete") is not True:
            raise ValueError(f"incomplete pair-root verification: {root}")
        if completion.get("complete") is not True:
            raise ValueError(f"incomplete pair-root completion marker: {root}")
        metadata_sha256 = sha256_file(metadata_path)
        if completion.get("metadata_sha256") != metadata_sha256:
            raise ValueError(f"pair-root metadata SHA-256 mismatch: {root}")
        rows = read_jsonl(metadata_path)
        for row in rows:
            validate_pair_record(row, require_files=True)
        source_rows.append((root, rows))
    per_root = args.mix_per_root or min(len(rows) for _, rows in source_rows)
    if any(len(rows) < per_root for _, rows in source_rows):
        raise ValueError(f"a source has fewer than mix_per_root={per_root} rows")
    mixed: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for root, rows in source_rows:
        chosen = sorted(
            rows,
            key=lambda row: stable_order_key(args.selection_seed, row["pair_id"]),
        )[:per_root]
        mixed.extend(chosen)
        sources.append(
            {
                "root": str(root),
                "metadata_sha256": sha256_file(root / "metadata.jsonl"),
                "completion_sha256": sha256_file(
                    root / "PAIR_GENERATION_COMPLETE.json"
                ),
                "available": len(rows),
                "selected": len(chosen),
                "stages": sorted({row["stage"] for row in chosen}),
            }
        )
    if len({row["pair_id"] for row in mixed}) != len(mixed):
        raise ValueError("source pair roots contain duplicate pair IDs")
    mixed.sort(key=lambda row: row["pair_id"])
    config = {
        "schema": "biolab-wan22-rdpo-mixture",
        "schema_version": 1,
        "stage": args.stage,
        "selection_seed": args.selection_seed,
        "per_root": per_root,
        "sources": sources,
        "pairs": len(mixed),
    }
    config["fingerprint"] = canonical_json_sha256(config)
    report = {
        "complete": True,
        "verified_pairs": len(mixed),
        "stages": sorted({row["stage"] for row in mixed}),
        "mixture_fingerprint": config["fingerprint"],
    }

    args.pair_root.mkdir(parents=True, exist_ok=True)
    destination = args.pair_root / "metadata.jsonl"
    config_path = args.pair_root / "mixture_config.json"
    verification_path = args.pair_root / "verification.json"
    completion_path = args.pair_root / "PAIR_GENERATION_COMPLETE.json"
    if not args.force:
        if destination.is_file() and read_jsonl(destination) != mixed:
            raise ValueError(f"existing deterministic mixture differs: {destination}")
        if config_path.is_file():
            old_config = json.loads(config_path.read_text(encoding="utf-8"))
            if old_config != config:
                raise ValueError(f"existing mixture config differs: {config_path}")
        derived_exist = verification_path.exists() or completion_path.exists()
        if derived_exist and not (destination.is_file() or config_path.is_file()):
            raise ValueError(
                "mixture has derived markers without metadata/config; refusing recovery"
            )
        if destination.exists() or config_path.exists() or derived_exist:
            print(
                f"[recover] completing matching deterministic mixture at "
                f"{args.pair_root}",
                flush=True,
            )

    atomic_write_jsonl(destination, mixed)
    atomic_write_json(config_path, config)
    atomic_write_json(verification_path, report)
    atomic_write_json(
        completion_path,
        {**report, "metadata_sha256": sha256_file(destination)},
    )
    print(json.dumps({**config, **report}, indent=2))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Generate annotation-free RDPO latent preference pairs for Wan2.2.",
    )
    result.add_argument(
        "--action", choices=("plan", "generate", "verify", "mix"), required=True
    )
    result.add_argument("--pair-root", type=path_arg, default=DEFAULT_PAIR_ROOT)
    result.add_argument("--stage", default="iter1")
    result.add_argument("--dataset-root", type=path_arg, default=DEFAULT_DATASET)
    result.add_argument("--source-metadata", type=path_arg)
    result.add_argument(
        "--source-pair-root", type=path_arg, action="append", default=[]
    )
    result.add_argument("--mix-per-root", type=nonnegative_int, default=0)
    result.add_argument("--exact-num-frames", type=nonnegative_int, default=0)
    result.add_argument("--max-pairs", type=nonnegative_int, default=8000)
    result.add_argument("--selection-seed", type=nonnegative_int, default=17)
    result.add_argument("--model-base", type=path_arg, default=DEFAULT_MODEL_BASE)
    result.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    result.add_argument("--tokenizer", type=path_arg, default=DEFAULT_TOKENIZER)
    result.add_argument("--preset-high-lora", type=path_arg, default=DEFAULT_S3_HIGH)
    result.add_argument("--preset-low-lora", type=path_arg, default=DEFAULT_S3_LOW)
    result.add_argument("--current-rdpo-high-lora", type=path_arg)
    result.add_argument("--current-rdpo-low-lora", type=path_arg)
    result.add_argument("--lora-scale", type=float, default=1.0)
    result.add_argument("--total-steps", type=positive_int, default=50)
    result.add_argument("--reverse-steps", type=positive_int, default=42)
    result.add_argument("--candidate-count", type=positive_int, default=4)
    result.add_argument("--seed", type=nonnegative_int, default=17)
    result.add_argument("--cfg-scale", type=float, default=1.0)
    result.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    result.add_argument("--sigma-shift", type=float, default=5.0)
    result.add_argument("--switch-dit-boundary", type=float, default=0.9)
    result.add_argument("--width", type=positive_int, default=512)
    result.add_argument("--height", type=positive_int, default=384)
    result.add_argument("--fps", type=float, default=16.0)
    result.add_argument("--tile-size", type=tuple2, default=(30, 52))
    result.add_argument("--tile-stride", type=tuple2, default=(15, 26))
    result.add_argument("--decode-audit", action="store_true")
    result.add_argument("--audit-quality", type=int, default=9)
    result.add_argument("--vram-limit", type=float, default=80.0)
    result.add_argument("--device", default="cuda")
    result.add_argument("--rand-device", default="cpu")
    result.add_argument("--rank", type=nonnegative_int, default=0)
    result.add_argument("--world-size", type=positive_int, default=1)
    result.add_argument(
        "--omit-real-latent",
        action="store_true",
        help="Store preferred/model only; retain real latent provenance in JSON.",
    )
    result.add_argument("--force", action="store_true")
    return result


def validate_args(args: argparse.Namespace) -> None:
    if args.source_metadata is None:
        if args.dataset_root == DEFAULT_DATASET:
            args.source_metadata = DEFAULT_CURRICULUM_METADATA
        else:
            args.source_metadata = (
                args.dataset_root
                / "curriculum_length_121_161_337_v1"
                / "metadata_train_le337.csv"
            )
    if args.action != "mix" and args.reverse_steps > args.total_steps:
        raise ValueError("reverse_steps cannot exceed total_steps")
    if args.width % 16 or args.height % 16:
        raise ValueError("width and height must be divisible by 16")
    if args.exact_num_frames and (args.exact_num_frames - 1) % 4:
        raise ValueError("exact_num_frames must satisfy 4n+1")
    if args.cfg_scale <= 0:
        raise ValueError("cfg_scale must be positive")
    if not 0 < args.switch_dit_boundary < 1:
        raise ValueError("switch_dit_boundary must be in (0, 1)")
    if not args.fps > 0:
        raise ValueError("fps must be positive")
    if args.action in {"plan", "generate"}:
        if args.lora_scale <= 0:
            raise ValueError("lora_scale must be positive")
        if args.preset_high_lora is None or args.preset_low_lora is None:
            raise ValueError("both frozen SFT expert LoRAs must be explicit")
        if (args.current_rdpo_high_lora is None) != (
            args.current_rdpo_low_lora is None
        ):
            raise ValueError(
                "current RDPO high/low expert LoRAs must be provided together"
            )
        if args.vram_limit <= 0:
            raise ValueError("vram_limit must be positive")


def main() -> None:
    args = parser().parse_args()
    validate_args(args)
    actions = {
        "plan": action_plan,
        "generate": action_generate,
        "verify": action_verify,
        "mix": action_mix,
    }
    actions[args.action](args)


if __name__ == "__main__":
    main()
