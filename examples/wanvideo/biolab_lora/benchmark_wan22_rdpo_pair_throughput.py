#!/usr/bin/env python3
"""Isolated, correctness-gated throughput benchmark for Wan2.2 RDPO pairs.

The benchmark replays one already-validated pair entirely in memory.  It never
writes or mutates the pair root.  An eager replay must match the saved
preferred/model tensors and candidate decision bit-for-bit before optional
``torch.compile`` measurements are attempted.

Typical 81-frame compile probe:

  python benchmark_wan22_rdpo_pair_throughput.py \
    --record outputs/wan22_rdpo_pairs/canary_81f_v1/records/7a0cb0d6452e9b28.json \
    --plan-config outputs/wan22_rdpo_pairs/canary_81f_v1/plan_config.json \
    --output-json /dev/shm/rdpo_bench/81f-default.json \
    --compile-mode default --device cuda
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from wan22_rdpo_common import (
    atomic_write_json,
    canonical_json_sha256,
    pair_record_embeds_real,
    sha256_file,
    tensor_sha256,
    validate_pair_latents,
    validate_pair_record,
)


COMPILE_MODES = (
    "none",
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)
TRAJECTORY_MODES = ("serial", "co-suffix")
DIT_PRECISIONS = ("bf16", "fp8-linear")
SDPA_BACKENDS = ("auto", "flash", "cudnn", "efficient")


def path_arg(value: str) -> Path:
    return Path(value).expanduser().resolve()


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Replay one saved RDPO pair for isolated throughput testing.",
    )
    result.add_argument("--record", type=path_arg, required=True)
    result.add_argument("--plan-config", type=path_arg, required=True)
    result.add_argument("--output-json", type=path_arg, required=True)
    result.add_argument("--device", default="cuda")
    result.add_argument("--vram-limit", type=float, default=80.0)
    result.add_argument("--compile-mode", choices=COMPILE_MODES, default="none")
    result.add_argument(
        "--trajectory-mode", choices=TRAJECTORY_MODES, default="serial"
    )
    result.add_argument(
        "--dit-precision",
        choices=DIT_PRECISIONS,
        default="bf16",
        help=(
            "DiT inference precision. fp8-linear is an isolated H200 experiment: "
            "DiT storage and linear GEMMs use E4M3 while non-linear operations and "
            "LoRA residuals remain BF16."
        ),
    )
    result.add_argument(
        "--sdpa-backend",
        choices=SDPA_BACKENDS,
        default="auto",
        help="PyTorch SDPA dispatcher policy used by the Wan attention fallback.",
    )
    result.add_argument("--eager-repeats", type=nonnegative_int, default=1)
    result.add_argument("--compiled-warm-repeats", type=nonnegative_int, default=1)
    result.add_argument(
        "--use-saved-baseline",
        action="store_true",
        help="Allow zero eager repeats and compare compiled output to saved tensors.",
    )
    result.add_argument(
        "--allow-nonbitwise-variant",
        action="store_true",
        help="Measure a numerical variant, while still requiring the same winner.",
    )
    result.add_argument("--inductor-cache-dir", type=path_arg)
    result.add_argument("--run-label", default="")
    result.add_argument("--force", action="store_true")
    return result


def read_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def validate_plan_config(config: dict[str, Any]) -> None:
    if (
        config.get("schema") != "biolab-wan22-rdpo-plan"
        or config.get("schema_version") != 1
    ):
        raise ValueError("unsupported RDPO plan config")
    stored = config.get("fingerprint")
    payload = dict(config)
    payload.pop("fingerprint", None)
    if stored != canonical_json_sha256(payload):
        raise ValueError("plan-config fingerprint mismatch")


def optional_checkpoint(config: dict[str, Any], key: str) -> Path | None:
    provenance = config["model"]["checkpoints"].get(key)
    if provenance is None:
        return None
    path = Path(provenance["path"]).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def generation_args(
    config: dict[str, Any], cli: argparse.Namespace
) -> argparse.Namespace:
    generation = config["generation"]
    return argparse.Namespace(
        model_base=Path(config["model"]["model_base"]).resolve(),
        model_id=config["model"]["model_id"],
        tokenizer=Path(config["model"]["tokenizer"]).resolve(),
        preset_high_lora=optional_checkpoint(config, "preset_high"),
        preset_low_lora=optional_checkpoint(config, "preset_low"),
        current_rdpo_high_lora=optional_checkpoint(config, "current_rdpo_high"),
        current_rdpo_low_lora=optional_checkpoint(config, "current_rdpo_low"),
        lora_scale=float(config["model"]["lora_scale"]),
        total_steps=int(generation["total_steps"]),
        reverse_steps=int(generation["reverse_steps"]),
        candidate_count=int(generation["candidate_count"]),
        seed=int(generation["seed"]),
        cfg_scale=float(generation["cfg_scale"]),
        negative_prompt=generation["negative_prompt"],
        sigma_shift=float(generation["sigma_shift"]),
        switch_dit_boundary=float(generation["switch_dit_boundary"]),
        width=int(generation["width"]),
        height=int(generation["height"]),
        fps=float(generation["fps"]),
        tile_size=tuple(int(value) for value in generation["tile_size"]),
        tile_stride=tuple(int(value) for value in generation["tile_stride"]),
        vram_limit=float(cli.vram_limit),
        device=cli.device,
        rand_device=generation["rand_device"],
    )


def load_benchmark_pipeline(args: argparse.Namespace, dit_precision: str):
    """Load the frozen pipeline, optionally using an isolated FP8 DiT variant."""
    import torch
    import prepare_finebio_atomic_phase_wan22_rdpo_pairs as pair_preparer

    if dit_precision == "bf16":
        return pair_preparer.load_pipeline(args)
    if dit_precision != "fp8-linear":
        raise ValueError(f"unsupported DiT precision: {dit_precision}")
    if not torch.cuda.is_available():
        raise RuntimeError("fp8-linear requires CUDA")
    major, _ = torch.cuda.get_device_capability(args.device)
    if major < 9:
        raise RuntimeError("fp8-linear requires a Hopper-or-newer GPU")

    from diffsynth.core.vram.layers import AutoWrappedLinear
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline

    pair_preparer.configure_offline(args)
    pair_preparer.validate_model_files(args)
    storage_config = {
        "offload_device": args.device,
        "offload_dtype": torch.float8_e4m3fn,
        "onload_device": args.device,
        "onload_dtype": torch.float8_e4m3fn,
        "preparing_device": args.device,
        "preparing_dtype": torch.float8_e4m3fn,
        "computation_device": args.device,
        "computation_dtype": torch.bfloat16,
    }
    configs = [
        ModelConfig(
            model_id=args.model_id,
            origin_file_pattern="high_noise_model/diffusion_pytorch_model*.safetensors",
            **storage_config,
        ),
        ModelConfig(
            model_id=args.model_id,
            origin_file_pattern="low_noise_model/diffusion_pytorch_model*.safetensors",
            **storage_config,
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
                pipe.load_lora(model, str(path), alpha=args.lora_scale, hotload=True)

    fp8_linear_count = 0
    for model in (pipe.dit, pipe.dit2):
        for module in model.modules():
            if isinstance(module, AutoWrappedLinear):
                module.computation_dtype = torch.float8_e4m3fn
                module.enable_fp8 = True
                fp8_linear_count += 1
    if fp8_linear_count == 0:
        raise RuntimeError("fp8-linear did not find any wrapped DiT linear layers")
    pipe._benchmark_fp8_linear_count = fp8_linear_count
    return pipe


def configure_sdpa_backend(torch, backend: str) -> dict[str, bool]:
    flags = {
        "flash": backend in ("auto", "flash"),
        "efficient": backend in ("auto", "efficient"),
        "math": backend == "auto",
        "cudnn": backend in ("auto", "cudnn"),
    }
    torch.backends.cuda.enable_flash_sdp(flags["flash"])
    torch.backends.cuda.enable_mem_efficient_sdp(flags["efficient"])
    torch.backends.cuda.enable_math_sdp(flags["math"])
    torch.backends.cuda.enable_cudnn_sdp(flags["cudnn"])
    return flags


def cuda_sync(torch, device: str) -> None:
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def cuda_memory(torch, device: str) -> dict[str, int]:
    if not torch.cuda.is_available() or not str(device).startswith("cuda"):
        return {}
    return {
        "allocated": int(torch.cuda.memory_allocated(device)),
        "reserved": int(torch.cuda.memory_reserved(device)),
        "peak_allocated": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved": int(torch.cuda.max_memory_reserved(device)),
    }


def prepare_inputs(pipe, record: dict[str, Any], args: argparse.Namespace):
    from PIL import Image
    import prepare_finebio_atomic_phase_wan22_rdpo_pairs as pair_preparer

    started = time.perf_counter()
    operator = pair_preparer.make_video_operator(args, int(record["num_frames"]))
    video = operator(record["real_video"])
    if len(video) != int(record["num_frames"]):
        raise ValueError("benchmark source frame count mismatch")
    with Image.open(record["input_image"]) as handle:
        image = handle.convert("RGB")
    if image.size != (args.width, args.height):
        raise ValueError("benchmark input-image dimensions mismatch")
    source_seconds = time.perf_counter() - started

    model_seed = pair_preparer.derived_seed(args.seed, record["pair_id"], "model")
    started = time.perf_counter()
    shared, positive, negative = pair_preparer.prepare_pipeline_inputs(
        pipe, record, video, image, args, model_seed
    )
    cuda_sync(__import__("torch"), pipe.device)
    conditioning_seconds = time.perf_counter() - started
    return shared, positive, negative, {
        "source_decode_seconds": source_seconds,
        "conditioning_seconds": conditioning_seconds,
    }


def run_core(
    pipe,
    record: dict[str, Any],
    args: argparse.Namespace,
    shared: dict[str, Any],
    positive: dict[str, Any],
    negative: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch
    import prepare_finebio_atomic_phase_wan22_rdpo_pairs as pair_preparer
    from wan22_rdpo_common import reverse_steps_to_start_index

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(pipe.device)
    cuda_sync(torch, pipe.device)
    total_started = time.perf_counter()

    started = time.perf_counter()
    start_index = reverse_steps_to_start_index(args.total_steps, args.reverse_steps)
    model_final, model_at_t = pair_preparer.denoise_from_index(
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
    cuda_sync(torch, pipe.device)
    model_seconds = time.perf_counter() - started

    started = time.perf_counter()
    real_latents = shared["input_latents"]
    timestep = pipe.scheduler.timesteps[start_index]
    candidate_distances: list[float] = []
    candidate_seeds: list[int] = []
    selected_latent = None
    selected_index = -1
    for candidate_id in range(args.candidate_count):
        candidate_seed = pair_preparer.derived_seed(
            args.seed, record["pair_id"], "candidate", candidate_id
        )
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
        raise RuntimeError("benchmark candidate selection produced no latent")
    cuda_sync(torch, pipe.device)
    selection_seconds = time.perf_counter() - started

    started = time.perf_counter()
    preferred_final, _ = pair_preparer.denoise_from_index(
        pipe,
        selected_latent,
        shared,
        positive,
        negative,
        start_index=start_index,
        cfg_scale=args.cfg_scale,
        switch_dit_boundary=args.switch_dit_boundary,
    )
    cuda_sync(torch, pipe.device)
    preferred_seconds = time.perf_counter() - started
    core_seconds = time.perf_counter() - total_started
    memory = cuda_memory(torch, pipe.device)

    started = time.perf_counter()
    payload = {
        "preferred": preferred_final.detach().to(device="cpu").contiguous(),
        "model": model_final.detach().to(device="cpu").contiguous(),
    }
    cuda_sync(torch, pipe.device)
    materialize_seconds = time.perf_counter() - started
    metrics = {
        "core_seconds": core_seconds,
        "model_trajectory_seconds": model_seconds,
        "candidate_selection_seconds": selection_seconds,
        "preferred_suffix_seconds": preferred_seconds,
        "cpu_materialize_seconds": materialize_seconds,
        "candidate_seeds": candidate_seeds,
        "candidate_distances": candidate_distances,
        "selected_candidate": selected_index,
        "selected_distance": candidate_distances[selected_index],
        "memory_bytes": memory,
    }
    del preferred_final, model_final, model_at_t, selected_latent
    return payload, metrics


def run_core_inference(*args, **kwargs):
    import torch

    with torch.inference_mode():
        return run_core(*args, **kwargs)


def repeat_batch_tensors(values: dict[str, Any], batch: int) -> dict[str, Any]:
    import torch

    repeated: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == 1:
            repeated[key] = value.repeat(batch, *([1] * (value.ndim - 1)))
        else:
            repeated[key] = value
    return repeated


def denoise_range(
    pipe,
    initial_latents,
    inputs_shared: dict[str, Any],
    inputs_posi: dict[str, Any],
    inputs_nega: dict[str, Any],
    *,
    start_index: int,
    end_index: int,
    cfg_scale: float,
    switch_dit_boundary: float,
):
    import torch
    import prepare_finebio_atomic_phase_wan22_rdpo_pairs as pair_preparer

    pipe.load_models_to_device(pipe.in_iteration_models)
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    latents = initial_latents.clone()
    using_low = False
    for progress_id in range(start_index, end_index):
        scalar_timestep = pipe.scheduler.timesteps[progress_id]
        using_low = pair_preparer._select_models_for_timestep(
            pipe,
            models,
            float(scalar_timestep.item()),
            switch_dit_boundary,
            using_low,
        )
        timestep = scalar_timestep.repeat(latents.shape[0]).to(
            dtype=pipe.torch_dtype,
            device=pipe.device,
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
    return latents


def run_core_co_suffix(
    pipe,
    record: dict[str, Any],
    args: argparse.Namespace,
    shared: dict[str, Any],
    positive: dict[str, Any],
    negative: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch
    import prepare_finebio_atomic_phase_wan22_rdpo_pairs as pair_preparer
    from wan22_rdpo_common import reverse_steps_to_start_index

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(pipe.device)
    cuda_sync(torch, pipe.device)
    total_started = time.perf_counter()
    start_index = reverse_steps_to_start_index(args.total_steps, args.reverse_steps)

    started = time.perf_counter()
    model_at_t = denoise_range(
        pipe,
        shared["latents"],
        shared,
        positive,
        negative,
        start_index=0,
        end_index=start_index,
        cfg_scale=args.cfg_scale,
        switch_dit_boundary=args.switch_dit_boundary,
    )
    cuda_sync(torch, pipe.device)
    prefix_seconds = time.perf_counter() - started

    started = time.perf_counter()
    real_latents = shared["input_latents"]
    timestep = pipe.scheduler.timesteps[start_index]
    candidate_distances: list[float] = []
    candidate_seeds: list[int] = []
    selected_latent = None
    selected_index = -1
    for candidate_id in range(args.candidate_count):
        candidate_seed = pair_preparer.derived_seed(
            args.seed, record["pair_id"], "candidate", candidate_id
        )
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
        raise RuntimeError("co-suffix candidate selection produced no latent")
    cuda_sync(torch, pipe.device)
    selection_seconds = time.perf_counter() - started

    started = time.perf_counter()
    batch = 2
    batched_initial = torch.cat([model_at_t, selected_latent], dim=0)
    batched_shared = repeat_batch_tensors(shared, batch)
    batched_positive = repeat_batch_tensors(positive, batch)
    batched_negative = repeat_batch_tensors(negative, batch)
    batched_final = denoise_range(
        pipe,
        batched_initial,
        batched_shared,
        batched_positive,
        batched_negative,
        start_index=start_index,
        end_index=len(pipe.scheduler.timesteps),
        cfg_scale=args.cfg_scale,
        switch_dit_boundary=args.switch_dit_boundary,
    )
    cuda_sync(torch, pipe.device)
    co_suffix_seconds = time.perf_counter() - started
    core_seconds = time.perf_counter() - total_started
    memory = cuda_memory(torch, pipe.device)

    started = time.perf_counter()
    payload = {
        "model": batched_final[0:1].detach().to(device="cpu").contiguous(),
        "preferred": batched_final[1:2].detach().to(device="cpu").contiguous(),
    }
    cuda_sync(torch, pipe.device)
    materialize_seconds = time.perf_counter() - started
    metrics = {
        "trajectory_mode": "co-suffix",
        "core_seconds": core_seconds,
        "model_prefix_seconds": prefix_seconds,
        "candidate_selection_seconds": selection_seconds,
        "co_suffix_seconds": co_suffix_seconds,
        "cpu_materialize_seconds": materialize_seconds,
        "candidate_seeds": candidate_seeds,
        "candidate_distances": candidate_distances,
        "selected_candidate": selected_index,
        "selected_distance": candidate_distances[selected_index],
        "memory_bytes": memory,
    }
    del batched_final, batched_initial, model_at_t, selected_latent
    return payload, metrics


def run_core_co_suffix_inference(*args, **kwargs):
    import torch

    with torch.inference_mode():
        return run_core_co_suffix(*args, **kwargs)


def payload_facts(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: {
            "shape": list(value.shape),
            "dtype": str(value.dtype).replace("torch.", ""),
            "sha256": tensor_sha256(value),
        }
        for key, value in payload.items()
    }


def compare_payloads(
    actual: dict[str, Any], expected: dict[str, Any]
) -> dict[str, Any]:
    import torch

    result: dict[str, Any] = {}
    for key in ("preferred", "model"):
        left = actual[key]
        right = expected[key]
        if left.shape != right.shape or left.dtype != right.dtype:
            result[key] = {
                "bitwise_equal": False,
                "shape_or_dtype_mismatch": True,
            }
            continue
        difference = (left.float() - right.float()).abs()
        result[key] = {
            "bitwise_equal": bool(torch.equal(left, right)),
            "max_abs_error": float(difference.max().item()),
            "mean_abs_error": float(difference.mean().item()),
            "nonzero_elements": int(torch.count_nonzero(difference).item()),
            "elements": int(difference.numel()),
        }
    result["all_bitwise_equal"] = all(
        value.get("bitwise_equal", False)
        for key, value in result.items()
        if key in ("preferred", "model")
    )
    return result


def compare_decision(
    metrics: dict[str, Any], record: dict[str, Any]
) -> dict[str, Any]:
    actual = metrics["candidate_distances"]
    expected = [float(value) for value in record["candidate_distances"]]
    errors = [abs(left - right) for left, right in zip(actual, expected, strict=True)]
    return {
        "selected_candidate_equal": (
            int(metrics["selected_candidate"]) == int(record["selected_candidate"])
        ),
        "distances_exact": actual == expected,
        "max_distance_abs_error": max(errors, default=0.0),
    }


def decision_is_exact(comparison: dict[str, Any]) -> bool:
    return bool(
        comparison["selected_candidate_equal"]
        and comparison["distances_exact"]
        and comparison["max_distance_abs_error"] == 0.0
    )


def decision_passes(
    comparison: dict[str, Any], allow_nonbitwise_variant: bool
) -> bool:
    if allow_nonbitwise_variant:
        return bool(comparison["selected_candidate_equal"])
    return decision_is_exact(comparison)


def dynamo_counters() -> dict[str, dict[str, int]]:
    try:
        from torch._dynamo.utils import counters
    except Exception:
        return {}
    result: dict[str, dict[str, int]] = {}
    for group, values in counters.items():
        converted = {}
        for key, value in values.items():
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                converted[str(key)] = int(value)
        if converted:
            result[str(group)] = converted
    return result


def timed_empty_cache(torch, device: str) -> float:
    if not torch.cuda.is_available() or not str(device).startswith("cuda"):
        return 0.0
    cuda_sync(torch, device)
    started = time.perf_counter()
    torch.cuda.empty_cache()
    cuda_sync(torch, device)
    return time.perf_counter() - started


def main() -> None:
    cli = parser().parse_args()
    if cli.output_json.exists() and not cli.force:
        raise FileExistsError(f"benchmark output already exists: {cli.output_json}")
    if cli.eager_repeats < 1 and not cli.use_saved_baseline:
        raise ValueError(
            "zero eager repeats require explicit --use-saved-baseline"
        )
    if cli.eager_repeats < 1 and cli.compile_mode == "none":
        raise ValueError("saved-baseline mode requires a compiled benchmark")
    if cli.trajectory_mode != "serial" and cli.compile_mode != "none":
        raise ValueError("test trajectory batching and compilation separately")
    if cli.compile_mode != "none" and cli.compiled_warm_repeats < 1:
        raise ValueError("compiled modes require at least one warm repeat")
    if cli.inductor_cache_dir is not None:
        cli.inductor_cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cli.inductor_cache_dir)

    import torch
    from safetensors.torch import load_file
    import prepare_finebio_atomic_phase_wan22_rdpo_pairs as pair_preparer

    preparation_sdpa_flags = configure_sdpa_backend(torch, "auto")

    record = read_json_object(cli.record)
    validate_pair_record(record, require_files=True)
    config = read_json_object(cli.plan_config)
    validate_plan_config(config)
    if record["plan_fingerprint"] != config["fingerprint"]:
        raise ValueError("record does not belong to --plan-config")
    args = generation_args(config, cli)
    expected = load_file(record["latents_path"], device="cpu")
    validate_pair_latents(expected, require_real=pair_record_embeds_real(record))
    expected_pair = {key: expected[key] for key in ("preferred", "model")}

    report: dict[str, Any] = {
        "schema": "biolab-wan22-rdpo-throughput-benchmark",
        "schema_version": 1,
        "status": "initializing",
        "run_label": cli.run_label,
        "record": str(cli.record),
        "plan_config": str(cli.plan_config),
        "pair_id": record["pair_id"],
        "num_frames": int(record["num_frames"]),
        "compile_mode": cli.compile_mode,
        "trajectory_mode": cli.trajectory_mode,
        "dit_precision": cli.dit_precision,
        "sdpa_backend": cli.sdpa_backend,
        "baseline_source": (
            "saved_validated_pair" if cli.eager_repeats == 0 else "fresh_eager_replay"
        ),
        "device": cli.device,
        "argv": sys.argv,
        "runtime": {
            "python": sys.version,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cudnn": int(torch.backends.cudnn.version() or 0),
            "cuda_device_name": (
                torch.cuda.get_device_name(cli.device)
                if torch.cuda.is_available()
                else None
            ),
            "inference_mode": True,
            "sdpa_flags": None,
            "preparation_sdpa_flags": preparation_sdpa_flags,
        },
        "inputs": {
            "benchmark_sha256": sha256_file(Path(__file__).resolve()),
            "generator_sha256": sha256_file(pair_preparer.SCRIPT),
            "common_sha256": sha256_file(
                Path(__file__).with_name("wan22_rdpo_common.py")
            ),
            "record_sha256": sha256_file(cli.record),
            "plan_config_sha256": sha256_file(cli.plan_config),
        },
        "expected_payload": payload_facts(expected_pair),
        "expected_selected_candidate": int(record["selected_candidate"]),
        "expected_candidate_distances": record["candidate_distances"],
        "eager": [],
        "compiled": [],
    }
    cli.output_json.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(cli.output_json, report)

    try:
        started = time.perf_counter()
        pipe = load_benchmark_pipeline(args, cli.dit_precision)
        cuda_sync(torch, pipe.device)
        report["model_load_seconds"] = time.perf_counter() - started
        report["fp8_linear_count"] = int(
            getattr(pipe, "_benchmark_fp8_linear_count", 0)
        )
        report["vram_management_enabled"] = bool(
            pipe.check_vram_management_state()
        )
        with torch.inference_mode():
            shared, positive, negative, prepare_metrics = prepare_inputs(
                pipe, record, args
            )
        report["runtime"]["sdpa_flags"] = configure_sdpa_backend(
            torch, cli.sdpa_backend
        )
        report["preparation"] = prepare_metrics
        report["status"] = "eager_running"
        atomic_write_json(cli.output_json, report)

        eager_reference = expected_pair if cli.eager_repeats == 0 else None
        for repeat in range(cli.eager_repeats):
            core_runner = (
                run_core_inference
                if cli.trajectory_mode == "serial"
                else run_core_co_suffix_inference
            )
            payload, metrics = core_runner(
                pipe, record, args, shared, positive, negative
            )
            comparison = compare_payloads(payload, expected_pair)
            decision = compare_decision(metrics, record)
            metrics["payload"] = payload_facts(payload)
            metrics["saved_pair_comparison"] = comparison
            metrics["saved_decision_comparison"] = decision
            metrics["empty_cache_seconds"] = timed_empty_cache(torch, pipe.device)
            report["eager"].append(metrics)
            if eager_reference is None:
                eager_reference = payload
            if not decision_passes(decision, cli.allow_nonbitwise_variant):
                report["status"] = "eager_correctness_failed"
                atomic_write_json(cli.output_json, report)
                raise RuntimeError("variant failed the saved candidate-decision gate")
            if (
                not comparison["all_bitwise_equal"]
                and not cli.allow_nonbitwise_variant
            ):
                report["status"] = "eager_correctness_failed"
                atomic_write_json(cli.output_json, report)
                raise RuntimeError("eager replay did not exactly match the saved pair")
            if repeat:
                repeat_comparison = compare_payloads(payload, eager_reference)
                if not repeat_comparison["all_bitwise_equal"]:
                    raise RuntimeError("eager repeats were not bitwise deterministic")
            del payload
            gc.collect()
            atomic_write_json(cli.output_json, report)

        report["status"] = "eager_passed"
        if cli.compile_mode != "none":
            if report["vram_management_enabled"]:
                raise RuntimeError(
                    "regional compile benchmark requires non-offloaded fused experts"
                )
            started = time.perf_counter()
            pipe.compile_pipeline(
                mode=cli.compile_mode,
                dynamic=True,
                fullgraph=False,
                compile_models=["dit", "dit2"],
                backend="inductor",
            )
            report["compile_wrap_seconds"] = time.perf_counter() - started
            report["status"] = "compiled_cold_running"
            atomic_write_json(cli.output_json, report)

            total_compiled_runs = 1 + cli.compiled_warm_repeats
            for repeat in range(total_compiled_runs):
                payload, metrics = run_core_inference(
                    pipe, record, args, shared, positive, negative
                )
                comparison = compare_payloads(payload, eager_reference)
                decision = compare_decision(metrics, record)
                metrics["phase"] = "cold" if repeat == 0 else "warm"
                metrics["payload"] = payload_facts(payload)
                metrics["eager_comparison"] = comparison
                metrics["saved_decision_comparison"] = decision
                metrics["empty_cache_seconds"] = timed_empty_cache(
                    torch, pipe.device
                )
                metrics["dynamo_counters"] = dynamo_counters()
                report["compiled"].append(metrics)
                if not decision_passes(decision, cli.allow_nonbitwise_variant):
                    report["status"] = "compiled_correctness_failed"
                    atomic_write_json(cli.output_json, report)
                    raise RuntimeError(
                        "compiled variant failed the saved candidate-decision gate"
                    )
                if (
                    not comparison["all_bitwise_equal"]
                    and not cli.allow_nonbitwise_variant
                ):
                    report["status"] = "compiled_correctness_failed"
                    atomic_write_json(cli.output_json, report)
                    raise RuntimeError(
                        "compiled replay did not exactly match its eager baseline"
                    )
                del payload
                gc.collect()
                atomic_write_json(cli.output_json, report)

        report["status"] = "complete"
        report["completed_at_unix"] = time.time()
        report["dynamo_counters"] = dynamo_counters()
        atomic_write_json(cli.output_json, report)
        print(json.dumps(report, indent=2), flush=True)
    except BaseException as error:
        report["status"] = "failed"
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
        atomic_write_json(cli.output_json, report)
        raise


if __name__ == "__main__":
    main()
