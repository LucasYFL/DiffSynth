#!/usr/bin/env python3
"""Shared, additive utilities for Wan2.2 Real Data Preference Optimization.

The implementation follows RDPO (arXiv:2506.18655) and the practical
Flow-DPO velocity-error surrogate.  It deliberately lives in the BioLab
example directory so the existing DiffSynth SFT/direct-distillation paths do
not change.

RDPO-specific invariants enforced here:

* winner and loser use one shared flow timestep and Gaussian noise tensor;
* the reference is fixed and evaluated with only the incremental RDPO adapter
  disabled;
* the preference objective is a current-vs-reference MSE-gap log-sigmoid, not
  signed reward times ordinary flow-matching MSE;
* a reverse-step count is converted to a descending-scheduler start index as
  ``total_steps - reverse_steps``.

The RDPO paper does not disclose beta or the rejection-candidate count K.
Those values therefore remain explicit configuration rather than hidden
"paper defaults".
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn.functional as F


PAIR_SCHEMA = "biolab-wan22-rdpo-pair"
PAIR_SCHEMA_VERSION = 1
PAIR_LATENT_KEYS = ("preferred", "model", "real")


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 1024 * 1024) -> str:
    """Return a streaming SHA-256 digest without loading a checkpoint at once."""

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_write_json(path: str | os.PathLike[str], value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(
                value,
                handle,
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
            handle.write("\n")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_jsonl(
    path: str | os.PathLike[str], rows: list[dict[str, Any]]
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        sort_keys=True,
                        allow_nan=False,
                    )
                )
                handle.write("\n")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_jsonl(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(value)
    return rows


def reverse_steps_to_start_index(total_steps: int, reverse_steps: int) -> int:
    """Map paper step ``t`` to an index in a descending denoising schedule."""

    if isinstance(total_steps, bool) or total_steps < 2:
        raise ValueError("total_steps must be an integer of at least 2")
    if isinstance(reverse_steps, bool) or not 1 <= reverse_steps <= total_steps:
        raise ValueError("reverse_steps must satisfy 1 <= value <= total_steps")
    return int(total_steps - reverse_steps)


def validate_wan_shape(tensor: torch.Tensor, *, name: str = "latent") -> None:
    if tensor.ndim != 5 or tensor.shape[0] != 1:
        raise ValueError(
            f"{name} must have shape [1,C,T,H,W], got {tuple(tensor.shape)}"
        )
    if not tensor.is_floating_point():
        raise ValueError(f"{name} must be floating point, got {tensor.dtype}")
    if min(tensor.shape[1:]) <= 0:
        raise ValueError(f"{name} contains an empty dimension: {tuple(tensor.shape)}")
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} contains NaN or infinite values")


def validate_pair_latents(
    latents: dict[str, torch.Tensor], *, require_real: bool = True
) -> tuple[int, ...]:
    """Validate a full legacy or compact RDPO preference payload.

    Compact payloads omit ``real`` because training re-encodes the frozen real
    video for its SFT branch and can validate the two preference tensors
    directly against that fresh encoding. ``require_real=True`` preserves the
    original strict three-tensor contract for every existing caller.
    """

    required_keys = PAIR_LATENT_KEYS if require_real else PAIR_LATENT_KEYS[:2]
    missing = [key for key in required_keys if key not in latents]
    extras = sorted(set(latents) - set(PAIR_LATENT_KEYS))
    if missing or extras:
        raise ValueError(
            f"pair latent keys mismatch; missing={missing}, extras={extras}"
        )
    shapes = {}
    dtypes = {}
    for key in latents:
        validate_wan_shape(latents[key], name=key)
        shapes[key] = tuple(latents[key].shape)
        dtypes[key] = latents[key].dtype
    if len(set(shapes.values())) != 1:
        raise ValueError(f"pair latent shapes differ: {shapes}")
    if len(set(dtypes.values())) != 1:
        raise ValueError(f"pair latent dtypes differ: {dtypes}")
    return shapes[PAIR_LATENT_KEYS[0]]


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Hash contiguous tensor bytes for pair provenance records.

    Shape and dtype are recorded alongside this digest. Viewing as bytes
    avoids NumPy's lack of native bfloat16 support.
    """

    value = tensor.detach().to(device="cpu").contiguous().view(torch.uint8)
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def pair_record_embeds_real(record: dict[str, Any]) -> bool:
    provenance = record.get("real_latent_provenance")
    if provenance is None:
        return True
    embedded = provenance.get("embedded")
    if not isinstance(embedded, bool):
        raise ValueError("real_latent_provenance.embedded must be boolean")
    return embedded


def _validate_real_latent_provenance(record: dict[str, Any]) -> None:
    payload_keys = record.get("latent_payload_keys")
    provenance = record.get("real_latent_provenance")
    if (payload_keys is None) != (provenance is None):
        raise ValueError("latent payload keys and real provenance must appear together")
    if provenance is None:
        return
    embedded = pair_record_embeds_real(record)
    expected_keys = ["preferred", "model"] + (["real"] if embedded else [])
    if payload_keys != expected_keys:
        raise ValueError("latent_payload_keys does not match real embedding mode")
    required = {"sha256", "shape", "dtype", "real_video_sha256"}
    missing = sorted(required - set(provenance))
    if missing:
        raise ValueError(f"real_latent_provenance is missing fields: {missing}")
    digest = provenance["sha256"]
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("real latent SHA-256 must be a 64-character digest")
    try:
        int(digest, 16)
    except ValueError as error:
        raise ValueError("real latent SHA-256 is not hexadecimal") from error
    if provenance["shape"] != record.get("latent_shape"):
        raise ValueError("real latent provenance shape mismatch")
    if provenance["dtype"] != record.get("latent_dtype"):
        raise ValueError("real latent provenance dtype mismatch")
    if provenance["real_video_sha256"] != record["real_video_sha256"]:
        raise ValueError("real latent provenance source-video mismatch")


def per_sample_velocity_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Reduce velocity squared error over all non-batch dimensions."""

    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction/target shape mismatch: {prediction.shape} vs {target.shape}"
        )
    if prediction.ndim < 2:
        raise ValueError("velocity tensors must include batch and feature dimensions")
    return (prediction.float() - target.float()).square().flatten(1).mean(1)


def flow_dpo_from_errors(
    policy_preferred: torch.Tensor,
    policy_model: torch.Tensor,
    reference_preferred: torch.Tensor,
    reference_model: torch.Tensor,
    *,
    beta: float,
    likelihood_scale: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the constant-beta Flow-DPO loss from per-sample MSEs.

    ``model`` is the paper's ordinary model sample (the rejected/loser branch).
    The logit is

        -scale * beta * ((policy_w - ref_w) - (policy_l - ref_l)).

    This is exactly positive when the policy improves the preferred branch
    relative to the rejected branch more than the fixed reference does.
    """

    if not beta > 0:
        raise ValueError("beta must be positive")
    if not likelihood_scale > 0:
        raise ValueError("likelihood_scale must be positive")
    values = (
        policy_preferred,
        policy_model,
        reference_preferred,
        reference_model,
    )
    if any(value.ndim != 1 for value in values):
        raise ValueError("Flow-DPO errors must be one-dimensional per-sample tensors")
    if len({tuple(value.shape) for value in values}) != 1:
        raise ValueError("Flow-DPO error tensors must have identical shapes")

    policy_gap = policy_preferred - policy_model
    reference_gap = reference_preferred - reference_model
    logit = -float(likelihood_scale) * float(beta) * (policy_gap - reference_gap)
    loss = -F.logsigmoid(logit).mean()
    metrics = {
        "rdpo/loss": loss.detach(),
        "rdpo/logit": logit.detach().mean(),
        "rdpo/preference_accuracy": (logit.detach() > 0).float().mean(),
        "rdpo/policy_preferred_mse": policy_preferred.detach().mean(),
        "rdpo/policy_model_mse": policy_model.detach().mean(),
        "rdpo/reference_preferred_mse": reference_preferred.detach().mean(),
        "rdpo/reference_model_mse": reference_model.detach().mean(),
        "rdpo/policy_gap": policy_gap.detach().mean(),
        "rdpo/reference_gap": reference_gap.detach().mean(),
    }
    return loss, metrics


def flow_dpo_from_predictions(
    policy_preferred_prediction: torch.Tensor,
    policy_model_prediction: torch.Tensor,
    reference_preferred_prediction: torch.Tensor,
    reference_model_prediction: torch.Tensor,
    preferred_target: torch.Tensor,
    model_target: torch.Tensor,
    *,
    beta: float,
    likelihood_scale: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return flow_dpo_from_errors(
        per_sample_velocity_mse(policy_preferred_prediction, preferred_target),
        per_sample_velocity_mse(policy_model_prediction, model_target),
        per_sample_velocity_mse(reference_preferred_prediction, preferred_target),
        per_sample_velocity_mse(reference_model_prediction, model_target),
        beta=beta,
        likelihood_scale=likelihood_scale,
    )


def iter_adapter_layers(module: torch.nn.Module) -> Iterator[torch.nn.Module]:
    """Yield PEFT tuner layers without requiring PEFT at module import time."""

    try:
        from peft.tuners.tuners_utils import BaseTunerLayer
    except ImportError as error:  # pragma: no cover - exercised in real env only
        raise RuntimeError("PEFT is required for RDPO adapter toggling") from error
    for child in module.modules():
        if isinstance(child, BaseTunerLayer):
            yield child


def set_adapters_enabled(module: torch.nn.Module, enabled: bool) -> int:
    count = 0
    for layer in iter_adapter_layers(module):
        layer.enable_adapters(bool(enabled))
        count += 1
    if count == 0:
        raise RuntimeError("No injected PEFT adapter layers were found")
    return count


@contextlib.contextmanager
def adapters_disabled(module: torch.nn.Module) -> Iterator[None]:
    """Temporarily expose the fixed fused reference, then restore the policy."""

    set_adapters_enabled(module, False)
    try:
        yield
    finally:
        # Keep the adapter enabled through policy backward.  Gradient
        # checkpointing may recompute the policy forward during backward.
        set_adapters_enabled(module, True)


def assert_fresh_lora_is_identity(module: torch.nn.Module) -> None:
    """Fail if a supposedly fresh incremental LoRA has a nonzero B matrix."""

    b_parameters = [
        parameter
        for name, parameter in module.named_parameters()
        if parameter.requires_grad and "lora_B" in name
    ]
    if not b_parameters:
        raise RuntimeError("No trainable LoRA B parameters were found")
    nonzero = [
        int(torch.count_nonzero(parameter.detach()).item())
        for parameter in b_parameters
    ]
    if any(nonzero):
        raise ValueError(
            "Fresh RDPO LoRA is not an identity update; pass the prior stage via "
            "--lora_checkpoint only when intentionally continuing progressive RDPO"
        )


def validate_pair_record(record: dict[str, Any], *, require_files: bool = True) -> None:
    required = {
        "schema",
        "schema_version",
        "pair_id",
        "clip_id",
        "split",
        "source_video_id",
        "prompt",
        "prompt_sha256",
        "input_image",
        "input_image_sha256",
        "real_video",
        "real_video_sha256",
        "latents_path",
        "latents_sha256",
        "num_frames",
        "width",
        "height",
        "fps",
        "total_steps",
        "reverse_steps",
        "start_index",
        "start_timestep",
        "start_sigma",
        "candidate_count",
        "candidate_seeds",
        "candidate_distances",
        "selected_candidate",
        "selected_distance",
        "stage",
        "plan_fingerprint",
        "negative_prompt",
        "rand_device",
        "model_seed",
        "source_metadata",
    }
    missing = sorted(required - set(record))
    if missing:
        raise ValueError(f"pair record is missing fields: {missing}")
    if (
        record["schema"] != PAIR_SCHEMA
        or record["schema_version"] != PAIR_SCHEMA_VERSION
    ):
        raise ValueError(
            f"unsupported pair schema {record['schema']!r} v{record['schema_version']!r}"
        )
    if record["split"] != "train":
        raise ValueError("RDPO optimization pairs must come only from the train split")
    if not isinstance(record["prompt"], str):
        raise ValueError("prompt must be a string")
    for field in (
        "prompt_sha256",
        "input_image_sha256",
        "real_video_sha256",
        "latents_sha256",
        "plan_fingerprint",
    ):
        value = record[field]
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError(f"{field} must be a 64-character hexadecimal digest")
        try:
            int(value, 16)
        except ValueError as error:
            raise ValueError(f"{field} is not hexadecimal") from error
    prompt_sha256 = hashlib.sha256(record["prompt"].encode("utf-8")).hexdigest()
    if prompt_sha256 != record["prompt_sha256"]:
        raise ValueError("prompt SHA-256 mismatch")
    if int(record["num_frames"]) < 1 or (int(record["num_frames"]) - 1) % 4:
        raise ValueError("num_frames must be a positive Wan-valid 4n+1 value")
    if int(record["width"]) <= 0 or int(record["height"]) <= 0:
        raise ValueError("width and height must be positive")
    for field in ("fps", "start_timestep", "start_sigma"):
        if not math.isfinite(float(record[field])):
            raise ValueError(f"{field} must be finite")
    if float(record["fps"]) <= 0:
        raise ValueError("fps must be positive")
    expected_index = reverse_steps_to_start_index(
        int(record["total_steps"]), int(record["reverse_steps"])
    )
    if int(record["start_index"]) != expected_index:
        raise ValueError(
            f"start_index={record['start_index']} does not match total/reverse steps"
        )
    candidate_count = int(record["candidate_count"])
    if candidate_count <= 0:
        raise ValueError("candidate_count must be positive")
    seeds = record["candidate_seeds"]
    distances = record["candidate_distances"]
    if not isinstance(seeds, list) or len(seeds) != candidate_count:
        raise ValueError("candidate seed count does not match candidate_count")
    if not isinstance(distances, list) or len(distances) != candidate_count:
        raise ValueError("candidate distance count does not match candidate_count")
    finite_distances = [float(distance) for distance in distances]
    if any(not math.isfinite(distance) for distance in finite_distances):
        raise ValueError("candidate_distances contains NaN or infinite values")
    selected = int(record["selected_candidate"])
    if not 0 <= selected < len(distances):
        raise ValueError("selected_candidate is outside candidate_distances")
    if finite_distances[selected] != min(finite_distances):
        raise ValueError("selected_candidate is not the minimum-distance candidate")
    selected_distance = float(record["selected_distance"])
    if not math.isfinite(selected_distance):
        raise ValueError("selected_distance must be finite")
    if selected_distance != finite_distances[selected]:
        raise ValueError("selected_distance does not match selected_candidate")
    _validate_real_latent_provenance(record)
    if require_files:
        latent_path = Path(record["latents_path"])
        input_path = Path(record["input_image"])
        real_video_path = Path(record["real_video"])
        if (
            not latent_path.is_file()
            or not input_path.is_file()
            or not real_video_path.is_file()
        ):
            raise FileNotFoundError(
                "missing pair artifact(s): "
                f"latents={latent_path}, input={input_path}, real={real_video_path}"
            )
        if sha256_file(latent_path) != record["latents_sha256"]:
            raise ValueError(f"latent SHA-256 mismatch: {latent_path}")
        if sha256_file(input_path) != record["input_image_sha256"]:
            raise ValueError(f"input-image SHA-256 mismatch: {input_path}")
        if sha256_file(real_video_path) != record["real_video_sha256"]:
            raise ValueError(f"real-video SHA-256 mismatch: {real_video_path}")


__all__ = [
    "PAIR_LATENT_KEYS",
    "PAIR_SCHEMA",
    "PAIR_SCHEMA_VERSION",
    "adapters_disabled",
    "assert_fresh_lora_is_identity",
    "atomic_write_json",
    "atomic_write_jsonl",
    "canonical_json_sha256",
    "flow_dpo_from_errors",
    "flow_dpo_from_predictions",
    "pair_record_embeds_real",
    "per_sample_velocity_mse",
    "read_jsonl",
    "reverse_steps_to_start_index",
    "set_adapters_enabled",
    "sha256_file",
    "tensor_sha256",
    "validate_pair_latents",
    "validate_pair_record",
    "validate_wan_shape",
]
