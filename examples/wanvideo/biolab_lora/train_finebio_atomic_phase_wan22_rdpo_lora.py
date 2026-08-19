#!/usr/bin/env python3
"""LoRA-only progressive RDPO training for FineBio Wan2.2 I2V-A14B.

This is intentionally a standalone example.  It does not alter DiffSynth's
existing SFT or direct-distillation launchers.

Each training cycle contains two optimizer updates in the order used by RDPO:

  odd update:  ordinary real-video flow-matching SFT;
  even update: Flow-DPO on an RDPO preferred/model latent pair.

The frozen reference is the base expert plus ``--preset_lora_path`` fused into
its weights.  A fresh incremental LoRA is then injected.  Reference forwards
temporarily disable that one adapter; policy forwards and both backwards keep
it enabled.  Thus only LoRA tensors are optimized and exported.

The RDPO paper does not disclose beta.  ``--rdpo_beta`` is consequently
required and recorded rather than represented as a paper default.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any, Iterator

import accelerate
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


SCRIPT = Path(__file__).resolve()
REPO_ROOT = SCRIPT.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffsynth.core import UnifiedDataset  # noqa: E402
from diffsynth.diffusion import FlowMatchSFTLoss, ModelLogger  # noqa: E402
from diffsynth.diffusion.runner import (  # noqa: E402
    EpochRandomSampler,
    OnlineFrameBucketSampler,
    dataset_metadata_fingerprint,
    sampler_state_for_manifest,
    validate_activation_checkpoint_offload_config,
)
from examples.wanvideo.model_training.train import (  # noqa: E402
    WanTrainingModule,
    wan_parser,
)
from wan22_rdpo_common import (  # noqa: E402
    adapters_disabled,
    assert_fresh_lora_is_identity,
    atomic_write_json,
    flow_dpo_from_predictions,
    pair_record_embeds_real,
    read_jsonl,
    sha256_file,
    validate_pair_latents,
    validate_pair_record,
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


def validate_unit_scale_lora(lora_rank: int, lora_alpha: int) -> None:
    """Keep exported adapters equivalent when pair generation fuses at scale 1."""
    if int(lora_alpha) != int(lora_rank):
        raise ValueError(
            "RDPO requires --lora_alpha == --lora_rank: DiffSynth exports only "
            "adapter tensors, and pair generation fuses them with scale 1"
        )


def reject_nonfinite_grad_norm(grad_norm: Any, *, objective: str) -> None:
    """Fail before optimizer.step when clipping observes invalid gradients."""
    value = torch.as_tensor(grad_norm).detach().float()
    if not bool(torch.isfinite(value).all().item()):
        raise FloatingPointError(
            f"non-finite {objective} gradient norm before optimizer step: {value}"
        )


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


RDPO_STATE_SCHEMA = "biolab-wan22-rdpo-exact-training-state"
RDPO_STATE_FORMAT_VERSION = 1
RDPO_RUN_CONTRACT_VERSION = 2
RDPO_STATE_COMPLETE = "COMPLETE.json"

# These options can change when extending or observing the same run without
# changing its optimization trajectory. Everything else is immutable across an
# exact resume and remains in the canonical run contract.
RUN_CONTRACT_EXCLUDED_ARGS = frozenset(
    {
        "dry_run",
        "enable_csv_log",
        "enable_swanlab_log",
        "enable_tensorboard_log",
        "enable_wandb_log",
        "expected_initial_rdpo_lora",
        "lora_checkpoint",
        "log_steps",
        "max_training_states",
        "num_epochs",
        "output_path",
        "resume_training_state",
        "save_epoch_checkpoints",
        "save_steps",
        "save_training_state",
        "save_training_state_steps",
        "swanlab_project",
        "verify_pair_hashes",
        "wandb_project",
    }
)


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        jsonable(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_sha256_digest(value: str, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in value)
    ):
        raise ValueError(f"{name} must be exactly 64 hexadecimal characters")
    return value.lower()


def validate_model_provenance_manifest(
    manifest_path: Path, expected_sha256: str
) -> dict[str, str]:
    """Validate the small manifest; artifact bytes are hashed by the orchestrator."""
    manifest_path = Path(manifest_path).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    expected_digest = validate_sha256_digest(
        expected_sha256,
        name="--model_provenance_sha256",
    )
    actual_digest = sha256_file(manifest_path)
    if actual_digest != expected_digest:
        raise ValueError(
            "model provenance manifest SHA-256 mismatch: "
            f"expected {expected_digest}, found {actual_digest}"
        )

    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"invalid model provenance manifest: {manifest_path}"
        ) from error
    if not isinstance(payload, dict):
        raise ValueError("model provenance manifest must contain one JSON object")
    if payload.get("schema") != "biolab-wan22-rdpo-model-provenance":
        raise ValueError("unsupported model provenance schema")
    if type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
        raise ValueError("unsupported model provenance schema_version")
    if payload.get("complete") is not True:
        raise ValueError("model provenance manifest is not complete")

    model_id = payload.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model provenance model_id must be a nonempty string")
    model_root_value = payload.get("model_root")
    if not isinstance(model_root_value, str) or not model_root_value:
        raise ValueError("model provenance model_root must be a nonempty string")
    model_root = Path(model_root_value)
    if not model_root.is_absolute():
        raise ValueError("model provenance model_root must be absolute")
    if not model_root.is_dir():
        raise FileNotFoundError(model_root)

    fingerprint = validate_sha256_digest(
        payload.get("content_fingerprint"),
        name="model provenance content_fingerprint",
    )
    fingerprint_payload = dict(payload)
    fingerprint_payload.pop("content_fingerprint")
    actual_fingerprint = canonical_json_sha256(fingerprint_payload)
    if actual_fingerprint != fingerprint:
        raise ValueError(
            "model provenance content_fingerprint mismatch: "
            f"expected {fingerprint}, found {actual_fingerprint}"
        )

    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("model provenance artifacts must be a nonempty list")
    expected_fields = {"role", "path", "size_bytes", "sha256"}
    seen_paths: set[str] = set()
    ordering: list[tuple[str, str]] = []
    for index, artifact in enumerate(artifacts):
        if not isinstance(artifact, dict) or set(artifact) != expected_fields:
            raise ValueError(
                f"model provenance artifact {index} must contain exactly "
                f"{sorted(expected_fields)}"
            )
        role = artifact["role"]
        raw_path = artifact["path"]
        if not isinstance(role, str) or not role:
            raise ValueError(f"model provenance artifact {index} has invalid role")
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError(f"model provenance artifact {index} has invalid path")
        artifact_path = Path(raw_path)
        if not artifact_path.is_absolute():
            raise ValueError(f"model provenance artifact {index} path is not absolute")
        if raw_path in seen_paths:
            raise ValueError(f"duplicate model provenance artifact path: {raw_path}")
        seen_paths.add(raw_path)
        size_bytes = artifact["size_bytes"]
        if type(size_bytes) is not int or size_bytes < 0:
            raise ValueError(
                f"model provenance artifact {index} has invalid size_bytes"
            )
        validate_sha256_digest(
            artifact["sha256"],
            name=f"model provenance artifact {index} sha256",
        )
        if not artifact_path.is_file():
            raise FileNotFoundError(artifact_path)
        actual_size = artifact_path.stat().st_size
        if actual_size != size_bytes:
            raise ValueError(
                f"model provenance artifact size mismatch for {artifact_path}: "
                f"expected {size_bytes}, found {actual_size}"
            )
        ordering.append((role, raw_path))

    if ordering != sorted(ordering):
        raise ValueError("model provenance artifacts must be sorted by (role, path)")
    return {
        "path": str(manifest_path),
        "sha256": actual_digest,
        "content_fingerprint": fingerprint,
    }


def canonical_run_arguments(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: jsonable(value)
        for key, value in vars(args).items()
        if key not in RUN_CONTRACT_EXCLUDED_ARGS
    }


def atomic_torch_save(value: Any, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    torch.save(value, temporary)
    os.replace(temporary, path)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    try:
        import numpy

        state["numpy"] = numpy.random.get_state()
    except ImportError:
        pass
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "numpy" in state:
        import numpy

        numpy.random.set_state(state["numpy"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])


def training_position(
    *,
    epoch: int,
    cycle: int,
    next_objective: str,
    microsteps: int,
) -> dict[str, Any]:
    """Return the two exact loader cursors at an alternating update boundary."""

    if epoch < 0 or cycle < 0 or microsteps < 1:
        raise ValueError("epoch/cycle must be nonnegative and microsteps positive")
    if next_objective not in {"sft", "rdpo"}:
        raise ValueError(f"invalid next objective: {next_objective}")
    completed_sft_groups = cycle + int(next_objective == "rdpo")
    return {
        "epoch": int(epoch),
        "cycle": int(cycle),
        "next_objective": next_objective,
        "real_microbatch_cursor": completed_sft_groups * int(microsteps),
        "pair_microbatch_cursor": int(cycle) * int(microsteps),
    }


def advance_training_position(
    position: dict[str, Any], *, microsteps: int
) -> dict[str, Any]:
    if position["next_objective"] == "sft":
        return training_position(
            epoch=int(position["epoch"]),
            cycle=int(position["cycle"]),
            next_objective="rdpo",
            microsteps=microsteps,
        )
    if position["next_objective"] == "rdpo":
        return training_position(
            epoch=int(position["epoch"]),
            cycle=int(position["cycle"]) + 1,
            next_objective="sft",
            microsteps=microsteps,
        )
    raise ValueError(f"invalid next objective: {position.get('next_objective')}")


def validate_training_position(
    position: dict[str, Any],
    *,
    microsteps: int,
    steps_per_epoch: int,
    global_step: int,
) -> dict[str, Any]:
    required = {
        "epoch",
        "cycle",
        "next_objective",
        "real_microbatch_cursor",
        "pair_microbatch_cursor",
    }
    if set(position) != required:
        raise ValueError(
            f"training position fields differ: expected {sorted(required)}, "
            f"found {sorted(position)}"
        )
    epoch = int(position["epoch"])
    cycle = int(position["cycle"])
    objective = str(position["next_objective"])
    if cycle > steps_per_epoch:
        raise ValueError("saved cycle exceeds cycles_per_epoch")
    if cycle == steps_per_epoch and objective != "sft":
        raise ValueError("an epoch-end cursor must name SFT as the next objective")
    expected = training_position(
        epoch=epoch,
        cycle=cycle,
        next_objective=objective,
        microsteps=microsteps,
    )
    if expected != position:
        raise ValueError(
            f"inconsistent alternating loader cursors: saved={position}, "
            f"expected={expected}"
        )
    expected_step = epoch * steps_per_epoch * 2 + cycle * 2
    if objective == "rdpo":
        expected_step += 1
    if int(global_step) != expected_step:
        raise ValueError(
            f"global step {global_step} disagrees with alternating position; "
            f"expected {expected_step}"
        )
    return expected


def sampler_fingerprint(
    sampler: EpochRandomSampler | OnlineFrameBucketSampler,
    *,
    prepared_batches: int,
) -> dict[str, Any]:
    record = sampler_state_for_manifest(sampler)
    return {
        **record,
        "epoch": int(sampler.epoch),
        "seed": int(sampler.seed),
        "sampler_items": len(sampler),
        "prepared_dataloader_batches": int(prepared_batches),
        "metadata_fingerprint": dataset_metadata_fingerprint(sampler.dataset),
    }


def artifact_record(path: Path) -> dict[str, Any]:
    return {
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def read_exact_state_bundle(
    state_path: Path, *, verify_artifacts: bool
) -> dict[str, Any]:
    state_path = state_path.expanduser().resolve()
    manifest_path = state_path / "manifest.json"
    complete_path = state_path / RDPO_STATE_COMPLETE
    if not state_path.is_dir():
        raise FileNotFoundError(f"missing RDPO training-state directory: {state_path}")
    if not manifest_path.is_file() or not complete_path.is_file():
        raise FileNotFoundError(
            f"incomplete RDPO state (manifest/complete marker missing): {state_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    if complete.get("complete") is not True:
        raise ValueError(f"RDPO state complete marker is false: {complete_path}")
    if complete.get("schema") != RDPO_STATE_SCHEMA:
        raise ValueError(f"unexpected RDPO state marker schema: {complete_path}")
    if complete.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError(f"RDPO state manifest hash mismatch: {manifest_path}")
    if manifest.get("schema") != RDPO_STATE_SCHEMA:
        raise ValueError(f"unexpected RDPO state manifest schema: {manifest_path}")
    if manifest.get("format_version") != RDPO_STATE_FORMAT_VERSION:
        raise ValueError(f"unsupported exact RDPO state version: {manifest_path}")
    if manifest.get("run_contract_sha256") != canonical_json_sha256(
        manifest.get("run_contract")
    ):
        raise ValueError(f"invalid saved run-contract hash: {manifest_path}")

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError(f"missing artifact manifest: {manifest_path}")
    expected_names = {"lora.safetensors", "optimizer_scheduler.pt"}
    expected_names.update(
        f"rank_state_{rank}.pt" for rank in range(int(manifest.get("num_processes", 0)))
    )
    if set(artifacts) != expected_names:
        raise ValueError(
            f"RDPO state artifact set differs: expected {sorted(expected_names)}, "
            f"found {sorted(artifacts)}"
        )
    for relative_name, expected in artifacts.items():
        if Path(relative_name).name != relative_name:
            raise ValueError(f"unsafe RDPO state artifact path: {relative_name}")
        artifact_path = state_path / relative_name
        if not artifact_path.is_file():
            raise FileNotFoundError(f"missing RDPO state artifact: {artifact_path}")
        if verify_artifacts:
            actual = artifact_record(artifact_path)
            if actual != expected:
                raise ValueError(
                    f"RDPO state artifact mismatch for {artifact_path}: "
                    f"saved={expected}, actual={actual}"
                )
    return manifest


def validate_exact_state_manifest(
    manifest: dict[str, Any],
    *,
    run_contract: dict[str, Any],
    num_processes: int,
    microsteps: int,
    steps_per_epoch: int,
    local_real_batches: int,
    local_pair_batches: int,
    train_seed: int,
    real_data_seed: int,
    pair_data_seed: int,
    samplers: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    expected = {
        "run_contract": run_contract,
        "run_contract_sha256": canonical_json_sha256(run_contract),
        "num_processes": int(num_processes),
        "batch_size": 1,
        "gradient_accumulation_steps": int(microsteps),
        "cycles_per_epoch": int(steps_per_epoch),
        "prepared_dataloader_batches": {
            "real_sft": int(local_real_batches),
            "rdpo_pair": int(local_pair_batches),
        },
        "seeds": {
            "train": int(train_seed),
            "real_data": int(real_data_seed),
            "pair_data": int(pair_data_seed),
        },
        "samplers": samplers,
    }
    mismatches = [
        f"{key}: saved={manifest.get(key)!r}, current={value!r}"
        for key, value in expected.items()
        if manifest.get(key) != value
    ]
    if mismatches:
        raise ValueError(
            "Exact RDPO resume compatibility check failed:\n- "
            + "\n- ".join(mismatches)
        )
    positions = manifest.get("rank_positions")
    if not isinstance(positions, list) or len(positions) != num_processes:
        raise ValueError("RDPO state rank-position count differs from world size")
    if not positions or any(position != positions[0] for position in positions[1:]):
        raise ValueError(f"RDPO state rank positions disagree: {positions!r}")
    position = validate_training_position(
        positions[0],
        microsteps=microsteps,
        steps_per_epoch=steps_per_epoch,
        global_step=int(manifest.get("global_step", -1)),
    )
    if position["pair_microbatch_cursor"] > local_pair_batches:
        raise ValueError("saved pair cursor exceeds the local pair loader")
    return position


def validate_expected_initial_lineage(
    saved_record: dict[str, Any] | None,
    expected_path: Path | None,
) -> None:
    """Bind an automatic retry to the same fresh-run lineage adapter."""

    if expected_path is None:
        return
    expected = {
        "path": str(expected_path.expanduser().resolve()),
        "sha256": sha256_file(expected_path),
    }
    if saved_record is None:
        raise ValueError(
            "resume expected an initial RDPO LoRA, but the saved run began fresh"
        )
    saved = {
        "path": saved_record.get("path"),
        "sha256": saved_record.get("sha256"),
    }
    if saved != expected:
        raise ValueError(
            "automatic-resume initial RDPO LoRA lineage mismatch: "
            f"saved={saved}, expected={expected}"
        )


class RDPOPairDataset(Dataset):
    """Load verified preference latents and their original conditioning clip."""

    def __init__(
        self,
        metadata_path: Path,
        *,
        height: int,
        width: int,
        max_pixels: int,
        max_items: int = 0,
        verify_hashes: bool = False,
    ) -> None:
        self.metadata_path = metadata_path
        self.root = metadata_path.parent
        completion_path = self.root / "PAIR_GENERATION_COMPLETE.json"
        verification_path = self.root / "verification.json"
        if not completion_path.is_file() or not verification_path.is_file():
            raise FileNotFoundError(
                f"{self.root} is not a verified pair root; run pair preparation "
                "with --action verify first"
            )
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        verification = json.loads(verification_path.read_text(encoding="utf-8"))
        if (
            completion.get("complete") is not True
            or verification.get("complete") is not True
        ):
            raise ValueError(f"pair verification is incomplete under {self.root}")
        expected_metadata_hash = completion.get("metadata_sha256")
        actual_metadata_hash = sha256_file(metadata_path)
        if expected_metadata_hash != actual_metadata_hash:
            raise ValueError(
                f"pair metadata SHA-256 mismatch: expected {expected_metadata_hash}, "
                f"found {actual_metadata_hash}"
            )

        rows = read_jsonl(metadata_path)
        if max_items:
            rows = rows[:max_items]
        if not rows:
            raise ValueError("pair metadata contains no rows")
        seen: set[str] = set()
        for row in rows:
            validate_pair_record(row, require_files=verify_hashes)
            pair_id = str(row["pair_id"])
            if pair_id in seen:
                raise ValueError(f"duplicate pair_id in training metadata: {pair_id}")
            seen.add(pair_id)
            for field in ("latents_path", "real_video", "input_image"):
                path = Path(row.get(field, ""))
                if not path.is_file():
                    raise FileNotFoundError(f"{pair_id}: missing {field}: {path}")
            if int(row["height"]) != height or int(row["width"]) != width:
                raise ValueError(
                    f"{pair_id}: pair resolution {row['width']}x{row['height']} does "
                    f"not match training resolution {width}x{height}"
                )
        self.rows = rows
        # OnlineFrameBucketSampler requires non-cached metadata with a unique
        # ``clip_id``. Mixed RDPO stages may contain the same source clip more
        # than once, whereas pair_id remains the authoritative unique identity.
        # Keep self.rows untouched for loading and expose a sampler-only view.
        self.data = [{**row, "clip_id": str(row["pair_id"])} for row in rows]
        self.load_from_cache = False
        self.repeat = 1
        self.height = height
        self.width = width
        self.max_pixels = max_pixels
        self._video_operators: dict[int, Any] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def video_operator(self, num_frames: int):
        if num_frames not in self._video_operators:
            self._video_operators[num_frames] = UnifiedDataset.default_video_operator(
                base_path="",
                max_pixels=self.max_pixels,
                height=self.height,
                width=self.width,
                height_division_factor=16,
                width_division_factor=16,
                num_frames=num_frames,
                time_division_factor=4,
                time_division_remainder=1,
            )
        return self._video_operators[num_frames]

    def __getitem__(self, index: int) -> dict[str, Any]:
        from PIL import Image
        from safetensors.torch import load_file

        row = self.rows[index]
        num_frames = int(row["num_frames"])
        video = self.video_operator(num_frames)(row["real_video"])
        if len(video) != num_frames:
            raise ValueError(
                f"{row['pair_id']}: decoded {len(video)} frames, expected {num_frames}"
            )
        with Image.open(row["input_image"]) as handle:
            input_image = handle.convert("RGB")
        if input_image.size != (self.width, self.height):
            raise ValueError(
                f"{row['pair_id']}: conditioning image is {input_image.size}, "
                f"expected {(self.width, self.height)}"
            )
        tensors = load_file(row["latents_path"], device="cpu")
        embeds_real = pair_record_embeds_real(row)
        expected_payload_keys = set(
            row.get("latent_payload_keys", ["preferred", "model", "real"])
        )
        if set(tensors) != expected_payload_keys:
            raise ValueError(
                f"{row['pair_id']}: latent payload keys differ from metadata; "
                f"expected={sorted(expected_payload_keys)}, found={sorted(tensors)}"
            )
        pair_shape = validate_pair_latents(tensors, require_real=embeds_real)
        loaded_dtype = str(tensors["preferred"].dtype).removeprefix("torch.")
        if row.get("latent_shape") is not None and list(pair_shape) != list(
            row["latent_shape"]
        ):
            raise ValueError(
                f"{row['pair_id']}: latent payload shape differs from metadata"
            )
        if row.get("latent_dtype") is not None and loaded_dtype != row["latent_dtype"]:
            raise ValueError(
                f"{row['pair_id']}: latent payload dtype differs from metadata"
            )
        expected_latent_frames = (num_frames - 1) // 4 + 1
        if pair_shape[2] != expected_latent_frames:
            raise ValueError(
                f"{row['pair_id']}: latent temporal length does not match num_frames"
            )
        item = {
            "video": video,
            # Pair generation used this exact artifact, not the decoded MP4's
            # first frame. Preserve that conditioning during optimization.
            "input_image": input_image,
            "prompt": row["prompt"],
            "preferred_latents": tensors["preferred"],
            "model_latents": tensors["model"],
            "pair_id": row["pair_id"],
            "pair_stage": row.get("stage", "unknown"),
        }
        # Legacy payloads remain readable, but compact pair files do not waste
        # storage on a real latent that this trainer freshly encodes anyway.
        if embeds_real:
            item["real_pair_latents"] = tensors["real"]
        return item


class WanRDPOTrainingModule(WanTrainingModule):
    """Wan training module with a fixed-reference Flow-DPO branch."""

    def __init__(self, *args, rdpo_beta: float, rdpo_likelihood_scale: float, **kwargs):
        super().__init__(*args, task="sft", **kwargs)
        self.rdpo_beta = float(rdpo_beta)
        self.rdpo_likelihood_scale = float(rdpo_likelihood_scale)

    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        inputs_shared = super().parse_extra_inputs(data, extra_inputs, inputs_shared)
        if "input_image" in extra_inputs and "preferred_latents" in data:
            # Preference pairs must retain the exact standalone PNG used by
            # pair generation. UnifiedDataset leaves the real-SFT metadata's
            # input_image path as a string, so those batches intentionally keep
            # WanTrainingModule's decoded video[0] fallback from Step-2.
            pair_image = data.get("input_image")
            if pair_image is None or not callable(getattr(pair_image, "resize", None)):
                raise TypeError(
                    "RDPO preference batches require a loaded image-like input_image"
                )
            inputs_shared["input_image"] = pair_image
        return inputs_shared

    def prepared_pipeline_inputs(self, data: dict[str, Any]):
        inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(
            inputs, self.pipe.device, self.pipe.torch_dtype
        )
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        return inputs

    def predict_velocity(
        self,
        models: dict[str, torch.nn.Module],
        inputs_shared: dict[str, Any],
        inputs_posi: dict[str, Any],
        latents: torch.Tensor,
        timestep: torch.Tensor,
        *,
        gradient_checkpointing: bool,
        gradient_checkpointing_offload: bool,
    ) -> torch.Tensor:
        shared = dict(inputs_shared)
        shared["latents"] = latents
        shared["use_gradient_checkpointing"] = gradient_checkpointing
        shared["use_gradient_checkpointing_offload"] = (
            gradient_checkpointing_offload if gradient_checkpointing else False
        )
        return self.pipe.model_fn(
            **models,
            **shared,
            **inputs_posi,
            timestep=timestep,
        )

    def rdpo_loss(self, data: dict[str, Any]):
        inputs_shared, inputs_posi, _ = self.prepared_pipeline_inputs(data)
        preferred = data["preferred_latents"].to(
            device=self.pipe.device, dtype=self.pipe.torch_dtype
        )
        model_sample = data["model_latents"].to(
            device=self.pipe.device, dtype=self.pipe.torch_dtype
        )
        pair_shape = validate_pair_latents(
            {"preferred": preferred, "model": model_sample},
            require_real=False,
        )
        encoded_shape = tuple(inputs_shared["input_latents"].shape)
        if pair_shape != encoded_shape:
            raise ValueError(
                f"saved pair latent shape {pair_shape} does not match conditioning "
                f"clip latent shape {encoded_shape}"
            )

        total_timesteps = len(self.pipe.scheduler.timesteps)
        min_index = int(self.min_timestep_boundary * total_timesteps)
        max_index = int(self.max_timestep_boundary * total_timesteps)
        if not 0 <= min_index < max_index <= total_timesteps:
            raise ValueError(
                f"empty/invalid RDPO timestep interval [{min_index}, {max_index})"
            )
        timestep_id = torch.randint(min_index, max_index, (1,))
        timestep = self.pipe.scheduler.timesteps[timestep_id].to(
            dtype=self.pipe.torch_dtype, device=self.pipe.device
        )

        # Flow-DPO requires a single shared epsilon and timestep for both sides.
        noise = torch.randn_like(preferred)
        preferred_noisy = self.pipe.scheduler.add_noise(preferred, noise, timestep)
        model_noisy = self.pipe.scheduler.add_noise(model_sample, noise, timestep)
        preferred_target = self.pipe.scheduler.training_target(
            preferred, noise, timestep
        )
        model_target = self.pipe.scheduler.training_target(
            model_sample, noise, timestep
        )

        has_first_frame = "first_frame_latents" in inputs_shared
        if has_first_frame:
            first_frame = inputs_shared["first_frame_latents"]
            preferred_noisy[:, :, 0:1] = first_frame
            model_noisy[:, :, 0:1] = first_frame

        models = {
            name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models
        }
        policy_gc = bool(inputs_shared.get("use_gradient_checkpointing", False))
        policy_offload = bool(
            inputs_shared.get("use_gradient_checkpointing_offload", False)
        )
        with adapters_disabled(self.pipe.dit), torch.no_grad():
            reference_preferred = self.predict_velocity(
                models,
                inputs_shared,
                inputs_posi,
                preferred_noisy,
                timestep,
                gradient_checkpointing=False,
                gradient_checkpointing_offload=False,
            ).detach()
            reference_model = self.predict_velocity(
                models,
                inputs_shared,
                inputs_posi,
                model_noisy,
                timestep,
                gradient_checkpointing=False,
                gradient_checkpointing_offload=False,
            ).detach()

        policy_preferred = self.predict_velocity(
            models,
            inputs_shared,
            inputs_posi,
            preferred_noisy,
            timestep,
            gradient_checkpointing=policy_gc,
            gradient_checkpointing_offload=policy_offload,
        )
        policy_model = self.predict_velocity(
            models,
            inputs_shared,
            inputs_posi,
            model_noisy,
            timestep,
            gradient_checkpointing=policy_gc,
            gradient_checkpointing_offload=policy_offload,
        )

        if has_first_frame:
            policy_preferred = policy_preferred[:, :, 1:]
            policy_model = policy_model[:, :, 1:]
            reference_preferred = reference_preferred[:, :, 1:]
            reference_model = reference_model[:, :, 1:]
            preferred_target = preferred_target[:, :, 1:]
            model_target = model_target[:, :, 1:]

        loss, metrics = flow_dpo_from_predictions(
            policy_preferred,
            policy_model,
            reference_preferred,
            reference_model,
            preferred_target,
            model_target,
            beta=self.rdpo_beta,
            likelihood_scale=self.rdpo_likelihood_scale,
        )
        metrics["rdpo/timestep"] = timestep.detach().float().mean()
        metrics["rdpo/sigma"] = (
            self.pipe.scheduler.sigmas[timestep_id].detach().float().mean()
        )
        return loss, metrics

    def forward(self, data: dict[str, Any], objective: str):
        if objective == "sft":
            inputs_shared, inputs_posi, _ = self.prepared_pipeline_inputs(data)
            loss = FlowMatchSFTLoss(self.pipe, **inputs_shared, **inputs_posi)
            return loss, {"sft/loss": loss.detach()}
        if objective == "rdpo":
            return self.rdpo_loss(data)
        raise ValueError(f"unknown objective: {objective}")


def build_real_dataset(args: argparse.Namespace) -> UnifiedDataset:
    operator = UnifiedDataset.default_video_operator(
        base_path=args.dataset_base_path,
        max_pixels=args.max_pixels,
        height=args.height,
        width=args.width,
        height_division_factor=16,
        width_division_factor=16,
        num_frames=args.num_frames,
        time_division_factor=4,
        time_division_remainder=1,
    )
    return UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=["video"],
        main_data_operator=operator,
    )


def collate_one(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) != 1:
        raise ValueError(f"RDPO online loading requires batch size 1, got {len(rows)}")
    return rows[0]


def endless_batches(
    loader: DataLoader,
    *,
    epoch: int,
) -> Iterator[dict[str, Any]]:
    while True:
        # Accelerate increments DataLoaderShard.iteration after exhaustion.
        # Reset it so a repeated real-SFT pass remains on the same recorded
        # logical-epoch plan instead of silently advancing the sampler epoch.
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch)
        yielded = False
        for batch in loader:
            yielded = True
            yield batch
        if not yielded:
            raise RuntimeError("real-video dataloader is empty")


def epoch_loader_seed(seed: int, epoch: int) -> int:
    """Match the shared runner's deterministic per-epoch seed derivation."""

    return (int(seed) + 1_000_003 * int(epoch)) % (2**63 - 1)


def write_role_sampler_ledger(
    sampler: OnlineFrameBucketSampler,
    output_path: Path,
    role: str,
) -> Path:
    """Atomically bind one online sampler plan to a collision-free role file."""

    if role not in {"real_sft", "rdpo_pair"}:
        raise ValueError(f"unsupported sampler-ledger role: {role}")
    ledger = {"loader_role": role, **sampler.ledger()}
    ledger_path = (
        output_path / f"{role}_epoch_sample_ledger_epoch_{sampler.epoch:04d}.json"
    )
    if ledger_path.is_file():
        existing = json.loads(ledger_path.read_text(encoding="utf-8"))
        if existing != ledger:
            raise ValueError(f"existing epoch sample ledger drift: {ledger_path}")
    else:
        atomic_write_json(ledger_path, ledger)
    return ledger_path


def batches_from_cursor(
    accelerator: accelerate.Accelerator,
    loader: DataLoader,
    *,
    epoch: int,
    cursor: int,
    repeat: bool,
) -> Iterator[dict[str, Any]]:
    """Create an iterator without decoding skipped samples or consuming train RNG."""

    loader_length = len(loader)
    if loader_length < 1:
        raise RuntimeError("cannot resume an empty dataloader")
    if cursor < 0 or (not repeat and cursor > loader_length):
        raise ValueError(
            f"loader cursor {cursor} is outside the resumable range for "
            f"length {loader_length}"
        )
    remainder = cursor % loader_length if repeat else cursor
    if hasattr(loader, "set_epoch"):
        loader.set_epoch(epoch)
    selected_loader = (
        loader if remainder == 0 else accelerator.skip_first_batches(loader, remainder)
    )
    if selected_loader is not loader and hasattr(selected_loader, "set_epoch"):
        # Accelerate constructs a fresh DataLoaderShard with iteration=0.
        # Reapply the logical epoch or its sampler silently produces epoch 0.
        selected_loader.set_epoch(epoch)
    first_iterator = iter(selected_loader)

    def generate() -> Iterator[dict[str, Any]]:
        current_iterator = first_iterator
        while True:
            yielded = False
            for batch in current_iterator:
                yielded = True
                yield batch
            if not repeat:
                return
            if not yielded and remainder == 0:
                raise RuntimeError("real-video dataloader is empty")
            if hasattr(loader, "set_epoch"):
                # Keep every repeated real pass on the recorded logical epoch.
                loader.set_epoch(epoch)
            current_iterator = iter(loader)

    return generate()


def verify_state_artifacts_distributed(
    accelerator: accelerate.Accelerator, state_path: Path
) -> dict[str, Any]:
    status: list[Any] = [None]
    if accelerator.is_main_process:
        try:
            status[0] = {
                "manifest": read_exact_state_bundle(state_path, verify_artifacts=True)
            }
        except Exception as error:  # propagate before any rank enters model init
            status[0] = {"error": f"{type(error).__name__}: {error}"}
    accelerate.utils.broadcast_object_list(status, from_process=0)
    if not isinstance(status[0], dict) or "error" in status[0]:
        detail = status[0].get("error", "unknown validation error")
        raise ValueError(f"RDPO resume artifact validation failed: {detail}")
    return status[0]["manifest"]


def prune_exact_training_states(
    output_path: Path, *, keep: int, protected: tuple[Path, ...] = ()
) -> list[Path]:
    """Remove only older, transactionally complete generated RDPO states."""

    if keep < 0:
        raise ValueError("max_training_states must be nonnegative")
    if keep == 0:
        return []
    candidates: list[tuple[int, Path]] = []
    for path in output_path.glob("training_state-step-*"):
        suffix = path.name.removeprefix("training_state-step-")
        if not path.is_dir() or not suffix.isdigit():
            continue
        try:
            read_exact_state_bundle(path, verify_artifacts=False)
        except (FileNotFoundError, ValueError, json.JSONDecodeError):
            # Never delete incomplete, malformed, or non-generated directories.
            continue
        candidates.append((int(suffix), path))
    candidates.sort()
    protected_resolved = {path.resolve() for path in protected}
    excess = max(0, len(candidates) - keep)
    removed: list[Path] = []
    for _, path in candidates:
        if excess == 0:
            break
        if path.resolve() in protected_resolved:
            continue
        shutil.rmtree(path)
        removed.append(path)
        excess -= 1
    return removed


def save_exact_training_state(
    *,
    accelerator: accelerate.Accelerator,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    model_logger: ModelLogger,
    position: dict[str, Any],
    run_contract: dict[str, Any],
    steps_per_epoch: int,
    microsteps: int,
    real_sampler: EpochRandomSampler | OnlineFrameBucketSampler,
    pair_sampler: EpochRandomSampler | OnlineFrameBucketSampler,
    real_loader: DataLoader,
    pair_loader: DataLoader,
    real_generator: torch.Generator,
    pair_generator: torch.Generator,
    train_seed: int,
    real_data_seed: int,
    pair_data_seed: int,
    max_training_states: int,
) -> Path:
    """Transactionally save adapter-only exact state at an update boundary."""

    validate_training_position(
        position,
        microsteps=microsteps,
        steps_per_epoch=steps_per_epoch,
        global_step=model_logger.num_steps,
    )
    objective_code = 0 if position["next_objective"] == "sft" else 1
    cursor_tensor = torch.tensor(
        [
            position["epoch"],
            position["cycle"],
            objective_code,
            position["real_microbatch_cursor"],
            position["pair_microbatch_cursor"],
        ],
        device=accelerator.device,
        dtype=torch.int64,
    )
    gathered = accelerator.gather(cursor_tensor).detach().cpu().reshape(-1, 5)
    rank_positions = []
    for values in gathered.tolist():
        rank_positions.append(
            training_position(
                epoch=int(values[0]),
                cycle=int(values[1]),
                next_objective="sft" if int(values[2]) == 0 else "rdpo",
                microsteps=microsteps,
            )
        )
        if rank_positions[-1]["real_microbatch_cursor"] != int(values[3]):
            raise ValueError("real cursor disagreement during RDPO state save")
        if rank_positions[-1]["pair_microbatch_cursor"] != int(values[4]):
            raise ValueError("pair cursor disagreement during RDPO state save")
    if len(rank_positions) != accelerator.num_processes or any(
        item != rank_positions[0] for item in rank_positions[1:]
    ):
        raise ValueError(f"rank training positions disagree: {rank_positions!r}")

    state_name = f"training_state-step-{model_logger.num_steps}"
    state_path = Path(model_logger.output_path) / state_name
    token: list[Any] = [uuid.uuid4().hex if accelerator.is_main_process else None]
    accelerate.utils.broadcast_object_list(token, from_process=0)
    staging_name = f".{state_name}.incomplete-{token[0]}"
    staging_path = Path(model_logger.output_path) / staging_name
    if accelerator.is_main_process:
        if state_path.exists():
            raise FileExistsError(f"exact RDPO state already exists: {state_path}")
        staging_path.mkdir(parents=False, exist_ok=False)
    accelerator.wait_for_everyone()

    model_logger.save_model(
        accelerator, model, str(Path(staging_name) / "lora.safetensors")
    )
    # Capture after adapter export so resumed RNG matches uninterrupted
    # save-enabled training even if a backend's state-dict path uses RNG.
    local_state = {
        "position": position,
        "rng": capture_rng_state(),
        "real_loader_generator": real_generator.get_state(),
        "pair_loader_generator": pair_generator.get_state(),
    }
    atomic_torch_save(
        local_state,
        staging_path / f"rank_state_{accelerator.process_index}.pt",
    )
    if accelerator.is_main_process:
        atomic_torch_save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": (
                    accelerator.scaler.state_dict()
                    if accelerator.scaler is not None
                    else None
                ),
            },
            staging_path / "optimizer_scheduler.pt",
        )
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        artifact_names = ["lora.safetensors", "optimizer_scheduler.pt"] + [
            f"rank_state_{rank}.pt" for rank in range(accelerator.num_processes)
        ]
        manifest = {
            "schema": RDPO_STATE_SCHEMA,
            "format_version": RDPO_STATE_FORMAT_VERSION,
            "global_step": int(model_logger.num_steps),
            "rank_positions": rank_positions,
            "num_processes": int(accelerator.num_processes),
            "batch_size": 1,
            "gradient_accumulation_steps": int(microsteps),
            "cycles_per_epoch": int(steps_per_epoch),
            "prepared_dataloader_batches": {
                "real_sft": len(real_loader),
                "rdpo_pair": len(pair_loader),
            },
            "seeds": {
                "train": int(train_seed),
                "real_data": int(real_data_seed),
                "pair_data": int(pair_data_seed),
            },
            "samplers": {
                "real_sft": sampler_fingerprint(
                    real_sampler, prepared_batches=len(real_loader)
                ),
                "rdpo_pair": sampler_fingerprint(
                    pair_sampler, prepared_batches=len(pair_loader)
                ),
            },
            "run_contract": run_contract,
            "run_contract_sha256": canonical_json_sha256(run_contract),
            "state_scope": "incremental LoRA, optimizer/scheduler/scaler, RNG, cursors; no frozen model weights",
            "artifacts": {
                name: artifact_record(staging_path / name) for name in artifact_names
            },
        }
        atomic_write_json(staging_path / "manifest.json", manifest)
        atomic_write_json(
            staging_path / RDPO_STATE_COMPLETE,
            {
                "schema": RDPO_STATE_SCHEMA,
                "complete": True,
                "global_step": int(model_logger.num_steps),
                "manifest": "manifest.json",
                "manifest_sha256": sha256_file(staging_path / "manifest.json"),
            },
        )
        os.replace(staging_path, state_path)
        removed = prune_exact_training_states(
            Path(model_logger.output_path),
            keep=max_training_states,
            # The successor is complete before pruning begins, so a state used
            # to enter this process no longer needs protection here.
            protected=(state_path,),
        )
        print(f"Exact RDPO training state saved to `{state_path}`.", flush=True)
        if removed:
            print(
                "Pruned older exact RDPO states: "
                + ", ".join(path.name for path in removed),
                flush=True,
            )
    accelerator.wait_for_everyone()
    return state_path


def load_exact_training_state(
    *,
    accelerator: accelerate.Accelerator,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    model_logger: ModelLogger,
    state_path: Path,
    manifest: dict[str, Any],
    position: dict[str, Any],
) -> dict[str, Any]:
    payload = torch.load(
        state_path / "optimizer_scheduler.pt",
        map_location="cpu",
        weights_only=False,
    )
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    saved_scaler = payload.get("scaler")
    if saved_scaler is not None:
        if accelerator.scaler is None:
            raise ValueError(
                "RDPO state contains a mixed-precision scaler but this run does not"
            )
        accelerator.scaler.load_state_dict(saved_scaler)
    elif accelerator.scaler is not None:
        raise ValueError(
            "this run has a mixed-precision scaler but the RDPO state does not"
        )
    rank_state = torch.load(
        state_path / f"rank_state_{accelerator.process_index}.pt",
        map_location="cpu",
        weights_only=False,
    )
    if rank_state.get("position") != position:
        raise ValueError("per-rank RDPO cursor differs from the manifest")
    model_logger.num_steps = int(manifest["global_step"])
    optimizer.zero_grad(set_to_none=True)
    if accelerator.is_main_process:
        print(
            f"Loaded exact RDPO state `{state_path}` at step "
            f"{model_logger.num_steps}: epoch={position['epoch']} "
            f"cycle={position['cycle']} next={position['next_objective']}.",
            flush=True,
        )
    accelerator.wait_for_everyone()
    return rank_state


def mean_metrics_across_processes(
    accelerator: accelerate.Accelerator,
    metrics: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    for key, value in metrics.items():
        # scheduler.sigmas is CPU-resident. NCCL cannot gather a CPU scalar,
        # so normalize every metric onto the collective's device here.
        tensor = value.detach().float().reshape(1).to(accelerator.device)
        result[key] = accelerator.gather_for_metrics(tensor).mean()
    return result


def optimizer_update(
    *,
    objective: str,
    batches: Iterator[dict[str, Any]],
    microsteps: int,
    accelerator: accelerate.Accelerator,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    max_grad_norm: float,
) -> dict[str, torch.Tensor]:
    optimizer.zero_grad(set_to_none=True)
    accumulated: dict[str, list[torch.Tensor]] = {}
    for microstep in range(microsteps):
        batch = next(batches)
        sync_context = (
            contextlib.nullcontext()
            if microstep + 1 == microsteps
            else accelerator.no_sync(model)
        )
        with sync_context:
            loss, metrics = model(batch, objective=objective)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite {objective} loss at microstep {microstep}: {loss}"
                )
            accelerator.backward(loss / microsteps)
        accumulated.setdefault(f"{objective}/optimizer_loss", []).append(
            loss.detach().float()
        )
        for key, value in metrics.items():
            accumulated.setdefault(key, []).append(value.detach().float())

    grad_norm = accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
    reject_nonfinite_grad_norm(grad_norm, objective=objective)
    optimizer.step()
    scheduler.step()
    averaged = {key: torch.stack(values).mean() for key, values in accumulated.items()}
    averaged[f"{objective}/grad_norm"] = (
        torch.as_tensor(grad_norm, device=accelerator.device).detach().float()
    )
    averaged["train/learning_rate"] = torch.tensor(
        optimizer.param_groups[0]["lr"], device=accelerator.device
    )
    return mean_metrics_across_processes(accelerator, averaged)


def assert_lora_only(model: WanRDPOTrainingModule, continuing: bool) -> None:
    trainable = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if not trainable:
        raise RuntimeError("model has no trainable parameters")
    invalid = [name for name in trainable if "lora_" not in name]
    outside_dit = [name for name in trainable if not name.startswith("pipe.dit.")]
    if invalid or outside_dit:
        raise ValueError(
            "RDPO is LoRA-only, but unexpected trainable parameters were found: "
            f"non_lora={invalid[:8]}, outside_dit={outside_dit[:8]}"
        )
    if not continuing:
        assert_fresh_lora_is_identity(model.pipe.dit)
    print(
        f"LoRA-only invariant: {len(trainable)} trainable tensors; "
        f"fresh_identity={not continuing}",
        flush=True,
    )


def set_rdpo_training_mode(model: WanRDPOTrainingModule) -> None:
    """Train only the DiT/adapter while frozen conditioning models stay in eval."""

    # Keep the top-level module in training mode so get_pipeline_inputs performs
    # its distributed frame synchronization. WanModel also must be training
    # for its gradient-checkpointing branch to run.
    model.train()
    model.pipe.eval()
    model.pipe.dit.train()
    if not model.training or not model.pipe.dit.training:
        raise RuntimeError("failed to put the RDPO DiT into training mode")
    frozen_preprocessors = (
        "text_encoder",
        "image_encoder",
        "vae",
        "audio_encoder",
    )
    accidentally_training = [
        name
        for name in frozen_preprocessors
        if getattr(model.pipe, name, None) is not None
        and getattr(model.pipe, name).training
    ]
    if accidentally_training:
        raise RuntimeError(
            "frozen preprocessing modules unexpectedly entered training mode: "
            f"{accidentally_training}"
        )


def initial_lora_record_for_contract(
    *,
    resume_training_state: str | Path | None,
    saved_initial_record: dict[str, Any] | None,
    lora_checkpoint: str | Path | None,
) -> dict[str, Any] | None:
    """Separate inter-iteration initialization from an exact-state adapter."""
    if resume_training_state is not None:
        return None if saved_initial_record is None else jsonable(saved_initial_record)
    if saved_initial_record is not None:
        return jsonable(saved_initial_record)
    if lora_checkpoint is None:
        return None
    path = Path(lora_checkpoint).expanduser().resolve()
    return {"path": str(path), "sha256": sha256_file(path)}


def build_run_contract(
    args: argparse.Namespace,
    pair_dataset: RDPOPairDataset,
    real_dataset: UnifiedDataset,
    accelerator: accelerate.Accelerator | None = None,
    real_sampler: EpochRandomSampler | OnlineFrameBucketSampler | None = None,
    pair_sampler: EpochRandomSampler | OnlineFrameBucketSampler | None = None,
    initial_rdpo_lora_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    curriculum_manifest_path = (
        Path(args.dataset_base_path)
        / "curriculum_length_121_161_337_v1"
        / "CURRICULUM_MANIFEST.json"
    ).resolve()
    files = {
        "model_provenance_manifest": validate_model_provenance_manifest(
            args.model_provenance_manifest,
            args.model_provenance_sha256,
        ),
        "pair_metadata": {
            "path": str(args.pair_metadata_path),
            "sha256": sha256_file(args.pair_metadata_path),
        },
        "real_metadata": {
            "path": str(Path(args.dataset_metadata_path).resolve()),
            "sha256": sha256_file(args.dataset_metadata_path),
        },
        "fused_sft_reference_lora": {
            "path": str(Path(args.preset_lora_path).resolve()),
            "sha256": sha256_file(args.preset_lora_path),
        },
        "initial_rdpo_lora": None,
        "curriculum_manifest": None,
        "pair_generation_complete": None,
        "pair_verification": None,
    }
    files["initial_rdpo_lora"] = initial_lora_record_for_contract(
        resume_training_state=args.resume_training_state,
        saved_initial_record=initial_rdpo_lora_record,
        lora_checkpoint=args.lora_checkpoint,
    )
    for key, path in (
        (
            "pair_generation_complete",
            args.pair_metadata_path.parent / "PAIR_GENERATION_COMPLETE.json",
        ),
        ("pair_verification", args.pair_metadata_path.parent / "verification.json"),
    ):
        if path.is_file():
            files[key] = {"path": str(path.resolve()), "sha256": sha256_file(path)}
    if curriculum_manifest_path.is_file():
        files["curriculum_manifest"] = {
            "path": str(curriculum_manifest_path),
            "sha256": sha256_file(curriculum_manifest_path),
        }

    sampler_class = (
        OnlineFrameBucketSampler if args.frame_bucketed_sampling else EpochRandomSampler
    )

    def sampler_record(
        role: str,
        seed: int,
        sampler: EpochRandomSampler | OnlineFrameBucketSampler | None,
    ) -> dict[str, Any]:
        selected = sampler if sampler is not None else sampler_class
        return {
            "role": role,
            "class": (
                type(selected).__name__ if sampler is not None else selected.__name__
            ),
            "policy": selected.policy_name,
            "version": selected.policy_version,
            "data_seed": seed,
            "ledger_pattern": (
                f"{role}_epoch_sample_ledger_epoch_{{epoch:04d}}.json"
                if args.frame_bucketed_sampling
                else None
            ),
        }

    effective_gradient_checkpointing = bool(
        args.use_gradient_checkpointing or not args.allow_disable_gradient_checkpointing
    )
    runtime = {
        "sampling": {
            "frame_bucketed_sampling": bool(args.frame_bucketed_sampling),
            "accelerate_even_batches": bool(
                getattr(
                    accelerator,
                    "even_batches",
                    not args.frame_bucketed_sampling,
                )
            ),
            "world_size": (
                accelerator.num_processes if accelerator is not None else None
            ),
            "real_sft": sampler_record("real_sft", args.data_seed, real_sampler),
            "rdpo_pair": sampler_record("rdpo_pair", args.data_seed + 1, pair_sampler),
        },
        "activation_checkpointing": {
            "gradient_checkpointing": effective_gradient_checkpointing,
            "cpu_offload": bool(args.use_gradient_checkpointing_offload),
            "cpu_offload_min_frames": (args.gradient_checkpointing_offload_min_frames),
        },
    }
    return {
        "schema": "biolab-wan22-rdpo-lora-run",
        "schema_version": RDPO_RUN_CONTRACT_VERSION,
        "paper": "https://arxiv.org/abs/2506.18655",
        "initialization": {
            "recipe": "FineBio Step-2 v5 512x384 length curriculum",
            "chain": [
                "base Wan2.2",
                "cumulative <=121 frames",
                "weights-only warm start cumulative <=161 frames",
                "weights-only warm start cumulative <=337 frames",
            ],
            "reference_checkpoint": (
                "stage3_le337f/step-816.safetensors immutable pin"
            ),
            "reference_lora": files["fused_sft_reference_lora"],
            "source_lora": {
                "rank": 128,
                "alpha": 128,
                "target_modules": "q,k,v,o,ffn.0,ffn.2",
                "learning_rate": 1e-4,
            },
            "incremental_rdpo_lora": {
                "rank": args.lora_rank,
                "alpha": args.lora_alpha,
                "target_modules": args.lora_target_modules,
                "learning_rate": args.learning_rate,
            },
            "expert_chains": "high and low noise experts trained independently",
        },
        "objective": {
            "schedule": "strict alternating optimizer updates: real SFT then RDPO",
            "rdpo": "fixed-reference constant-beta Flow-DPO velocity-MSE surrogate",
            "winner_loser_noise": "one shared Gaussian tensor and timestep",
            "reference": "base expert + fused SFT LoRA; incremental adapter disabled",
            "policy": "reference + trainable incremental LoRA",
            "beta": args.rdpo_beta,
            "beta_source": "user configured; not disclosed by RDPO paper",
            "likelihood_scale": args.rdpo_likelihood_scale,
        },
        "runtime": runtime,
        "files": files,
        "pairs": len(pair_dataset),
        "pair_stages": sorted(
            {row.get("stage", "unknown") for row in pair_dataset.rows}
        ),
        "real_examples_with_repeat": len(real_dataset),
        "arguments": canonical_run_arguments(args),
        "distributed": None
        if accelerator is None
        else {
            "num_processes": accelerator.num_processes,
            "mixed_precision": accelerator.mixed_precision,
        },
    }


def validate_args(args: argparse.Namespace) -> None:
    if args.data_seed is None:
        args.data_seed = args.seed
    if args.lora_alpha is None:
        args.lora_alpha = args.lora_rank
    validate_unit_scale_lora(args.lora_rank, args.lora_alpha)
    validate_activation_checkpoint_offload_config(
        args.use_gradient_checkpointing,
        args.use_gradient_checkpointing_offload,
        args.gradient_checkpointing_offload_min_frames,
    )
    if args.dataset_metadata_path is None:
        raise ValueError("--dataset_metadata_path is required for real-video SFT")
    for path in (
        Path(args.dataset_metadata_path),
        args.pair_metadata_path,
        Path(args.preset_lora_path) if args.preset_lora_path else None,
        Path(args.lora_checkpoint) if args.lora_checkpoint else None,
        args.model_provenance_manifest,
        args.expected_initial_rdpo_lora,
    ):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    validate_model_provenance_manifest(
        args.model_provenance_manifest,
        args.model_provenance_sha256,
    )
    if args.height is None or args.width is None:
        raise ValueError("--height and --width must be explicit")
    if args.height % 16 or args.width % 16:
        raise ValueError("height and width must be divisible by 16")
    if args.num_frames < 1 or (args.num_frames - 1) % 4:
        raise ValueError("--num_frames must satisfy 4n+1")
    if args.batch_size != 1:
        raise ValueError("online RDPO training currently requires --batch_size 1")
    if args.dataset_num_workers != 0:
        raise ValueError("use --dataset_num_workers 0 for deterministic paired loading")
    if args.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    if args.num_epochs < 1:
        raise ValueError("num_epochs must be positive")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        raise ValueError("learning_rate must be positive and weight_decay nonnegative")
    if args.max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive")
    if args.save_steps is not None and args.save_steps <= 0:
        raise ValueError("save_steps must be positive when provided")
    if (
        args.save_training_state_steps is not None
        and args.save_training_state_steps <= 0
    ):
        raise ValueError("save_training_state_steps must be positive when provided")
    if args.rdpo_beta <= 0 or args.rdpo_likelihood_scale <= 0:
        raise ValueError("RDPO beta and likelihood scale must be positive")
    if not 0 <= args.min_timestep_boundary < args.max_timestep_boundary <= 1:
        raise ValueError("timestep boundaries must satisfy 0 <= min < max <= 1")
    if args.lora_base_model != "dit":
        raise ValueError("LoRA-only RDPO requires --lora_base_model dit")
    if args.lora_dropout != 0:
        raise ValueError(
            "Flow-DPO requires --lora_dropout 0 so preferred and rejected "
            "policy likelihoods are deterministic"
        )
    if args.preset_lora_model != "dit" or args.preset_lora_path is None:
        raise ValueError(
            "the fixed SFT reference requires --preset_lora_path and "
            "--preset_lora_model dit"
        )
    if args.trainable_models is not None:
        raise ValueError(
            "do not pass --trainable_models; RDPO trains only injected LoRA"
        )
    extra_inputs = (
        []
        if args.extra_inputs is None
        else [item.strip() for item in args.extra_inputs.split(",") if item.strip()]
    )
    if len(extra_inputs) != 1 or set(extra_inputs) != {"input_image"}:
        raise ValueError("Wan2.2 I2V RDPO requires exactly --extra_inputs input_image")
    if args.data_file_keys != "video":
        raise ValueError("use --data_file_keys video")
    unsupported = {
        "enable_model_cpu_offload": (args.enable_model_cpu_offload, False),
        "enable_optimizer_cpu_offload": (args.enable_optimizer_cpu_offload, False),
        "validation_dataset_metadata_path": (
            args.validation_dataset_metadata_path,
            None,
        ),
        "validation_steps": (args.validation_steps, None),
        "validation_num_batches": (args.validation_num_batches, 0),
        "customized_optimizer": (args.customized_optimizer, None),
        "initialize_model_on_cpu": (args.initialize_model_on_cpu, False),
        "framewise_decoding": (args.framewise_decoding, False),
        "template_model_id_or_path": (args.template_model_id_or_path, None),
        "enable_lora_hot_loading": (args.enable_lora_hot_loading, False),
        "cpu_offload_split_threshold": (args.cpu_offload_split_threshold, None),
        "resume_from_checkpoint": (args.resume_from_checkpoint, None),
        "audio_processor_path": (args.audio_processor_path, None),
        "offload_models": (args.offload_models, None),
    }
    enabled = {
        key: value for key, (value, default) in unsupported.items() if value != default
    }
    if enabled:
        raise ValueError(f"unsupported standalone RDPO options: {enabled}")
    if args.task != "sft":
        raise ValueError("leave --task at sft; alternation is controlled internally")


def parser() -> argparse.ArgumentParser:
    result = wan_parser()
    result.description = "LoRA-only alternating SFT/RDPO training for FineBio Wan2.2."
    result.set_defaults(
        lora_rank=128,
        lora_target_modules="q,k,v,o,ffn.0,ffn.2",
        learning_rate=1e-4,
    )
    result.add_argument("--pair_metadata_path", type=path_arg, required=True)
    result.add_argument("--model_provenance_manifest", type=path_arg, required=True)
    result.add_argument("--model_provenance_sha256", required=True)
    result.add_argument(
        "--expected_initial_rdpo_lora",
        type=path_arg,
        default=None,
        help=(
            "On exact resume, require the fresh-run initial adapter path/hash "
            "to match this file; this file is not loaded as current weights."
        ),
    )
    result.add_argument("--max_pair_items", type=nonnegative_int, default=0)
    result.add_argument(
        "--rdpo_beta",
        type=float,
        required=True,
        help="Constant Flow-DPO beta; RDPO does not disclose this hyperparameter.",
    )
    result.add_argument("--rdpo_likelihood_scale", type=float, default=0.5)
    result.add_argument("--optimizer_steps_per_epoch", type=nonnegative_int, default=0)
    result.add_argument("--max_grad_norm", type=float, default=1.0)
    result.add_argument("--log_steps", type=positive_int, default=10)
    result.add_argument(
        "--max_training_states",
        type=nonnegative_int,
        default=2,
        help="Keep the newest N exact states; 0 keeps every complete state.",
    )
    result.add_argument(
        "--save_epoch_checkpoints",
        action="store_true",
        help="Also export an adapter-only LoRA at every epoch boundary.",
    )
    result.add_argument("--verify_pair_hashes", action="store_true")
    result.add_argument("--dry_run", action="store_true")
    return result


def main() -> None:
    args = parser().parse_args()
    requested_initial_lora = args.lora_checkpoint
    resume_path: Path | None = None
    resume_manifest: dict[str, Any] | None = None
    initial_rdpo_lora_record: dict[str, Any] | None = None
    if args.resume_training_state is not None:
        if requested_initial_lora is not None:
            raise ValueError(
                "--lora_checkpoint conflicts with --resume_training_state; "
                "the former is only for a fresh inter-iteration start"
            )
        resume_path = Path(args.resume_training_state).expanduser().resolve()
        # Fail before model construction unless the state was transactionally
        # completed. Full artifact hashing is coordinated after Accelerator init.
        resume_manifest = read_exact_state_bundle(resume_path, verify_artifacts=False)
        saved_contract = resume_manifest.get("run_contract", {})
        initial_rdpo_lora_record = saved_contract.get("files", {}).get(
            "initial_rdpo_lora"
        )
        validate_expected_initial_lineage(
            initial_rdpo_lora_record,
            args.expected_initial_rdpo_lora,
        )
        args.resume_training_state = str(resume_path)
        args.lora_checkpoint = str(resume_path / "lora.safetensors")

    if resume_path is None and args.expected_initial_rdpo_lora is not None:
        raise ValueError(
            "--expected_initial_rdpo_lora is valid only with exact state resume"
        )
    validate_args(args)
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    accelerate.utils.set_seed(args.seed, device_specific=False)

    pair_dataset = RDPOPairDataset(
        args.pair_metadata_path,
        height=args.height,
        width=args.width,
        max_pixels=args.max_pixels,
        max_items=args.max_pair_items,
        verify_hashes=args.verify_pair_hashes,
    )
    real_dataset = build_real_dataset(args)
    if not real_dataset:
        raise ValueError("real-video SFT dataset is empty")
    preliminary_contract = build_run_contract(
        args,
        pair_dataset,
        real_dataset,
        initial_rdpo_lora_record=initial_rdpo_lora_record,
    )
    if args.dry_run:
        summary = {
            "dry_run": True,
            "pairs": len(pair_dataset),
            "pair_stages": preliminary_contract["pair_stages"],
            "real_examples_with_repeat": len(real_dataset),
            "strict_update_order": ["sft", "rdpo"],
            "trainable": "incremental LoRA only",
            "beta": args.rdpo_beta,
            "sampling": preliminary_contract["runtime"]["sampling"],
            "activation_checkpointing": preliminary_contract["runtime"][
                "activation_checkpointing"
            ],
            "curriculum_manifest": preliminary_contract["files"]["curriculum_manifest"],
            "exact_resume": {
                "requested": resume_path is not None,
                "periodic_steps": args.save_training_state_steps,
                "epoch_boundary": bool(args.save_training_state),
            },
        }
        print(json.dumps(summary, indent=2))
        return

    output_path = Path(args.output_path).expanduser().resolve()
    output_nonempty = output_path.exists() and any(output_path.iterdir())
    if resume_path is None and output_nonempty:
        raise FileExistsError(
            f"refusing non-empty output directory without exact state resume: {output_path}"
        )
    if resume_path is not None:
        if resume_path.parent != output_path:
            raise ValueError(
                "exact RDPO resume state must be a direct child of --output_path: "
                f"state={resume_path}, output={output_path}"
            )
        if not output_nonempty:
            raise ValueError("exact RDPO resume requires the original non-empty output")
        if (output_path / "COMPLETED.json").is_file():
            raise FileExistsError(f"RDPO output is already complete: {output_path}")
        if not (output_path / "RDPO_RUN_CONTRACT.json").is_file():
            raise FileNotFoundError(
                f"resume output lacks RDPO_RUN_CONTRACT.json: {output_path}"
            )

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=1,
        dataloader_config=accelerate.DataLoaderConfiguration(
            even_batches=not args.frame_bucketed_sampling
        ),
        kwargs_handlers=[
            accelerate.DistributedDataParallelKwargs(
                find_unused_parameters=args.find_unused_parameters
            )
        ],
    )
    if accelerator.num_processes > 1 and args.enable_model_cpu_offload:
        raise ValueError("model CPU offload is not supported with DDP")
    if resume_path is not None:
        resume_manifest = verify_state_artifacts_distributed(accelerator, resume_path)
    if accelerator.is_main_process:
        output_path.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    model = WanRDPOTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        audio_processor_path=None,
        trainable_models=None,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        gradient_checkpointing_offload_min_frames=(
            args.gradient_checkpointing_offload_min_frames
        ),
        allow_disable_gradient_checkpointing=args.allow_disable_gradient_checkpointing,
        redirect_common_files=args.redirect_common_files,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=None,
        resume_from_checkpoint=None,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        device=accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        rdpo_beta=args.rdpo_beta,
        rdpo_likelihood_scale=args.rdpo_likelihood_scale,
    )
    assert_lora_only(model, continuing=args.lora_checkpoint is not None)
    if resume_path is None:
        accelerate.utils.set_seed(args.seed, device_specific=True)

    sampler_class = (
        OnlineFrameBucketSampler if args.frame_bucketed_sampling else EpochRandomSampler
    )
    if args.frame_bucketed_sampling:
        real_sampler = sampler_class(
            real_dataset,
            world_size=accelerator.num_processes,
            seed=args.data_seed,
        )
        pair_sampler = sampler_class(
            pair_dataset,
            world_size=accelerator.num_processes,
            seed=args.data_seed + 1,
        )
    else:
        real_sampler = sampler_class(real_dataset, seed=args.data_seed)
        pair_sampler = sampler_class(pair_dataset, seed=args.data_seed + 1)
    real_generator = torch.Generator().manual_seed(args.data_seed)
    pair_generator = torch.Generator().manual_seed(args.data_seed + 1)
    real_loader = DataLoader(
        real_dataset,
        batch_size=1,
        sampler=real_sampler,
        num_workers=0,
        collate_fn=collate_one,
        generator=real_generator,
    )
    pair_loader = DataLoader(
        pair_dataset,
        batch_size=1,
        sampler=pair_sampler,
        num_workers=0,
        collate_fn=collate_one,
        generator=pair_generator,
    )
    optimizer = torch.optim.AdamW(
        model.trainable_modules(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    model, optimizer, real_loader, pair_loader, scheduler = accelerator.prepare(
        model, optimizer, real_loader, pair_loader, scheduler
    )

    model_logger = ModelLogger(
        str(output_path),
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        enable_csv_log=args.enable_csv_log,
        enable_tensorboard_log=args.enable_tensorboard_log,
        enable_swanlab_log=args.enable_swanlab_log,
        swanlab_project=args.swanlab_project,
        enable_wandb_log=args.enable_wandb_log,
        wandb_project=args.wandb_project,
    )
    microsteps = args.gradient_accumulation_steps
    if len(pair_loader) % microsteps:
        raise ValueError(
            f"pair loader has {len(pair_loader)} local batches, which is not "
            f"divisible by gradient_accumulation_steps={microsteps}; adjust "
            "the accumulation factor or pair count so no pair batch is dropped"
        )
    available_groups = len(pair_loader) // microsteps
    steps_per_epoch = args.optimizer_steps_per_epoch or available_groups
    if steps_per_epoch < 1:
        raise ValueError(
            f"pair loader has {len(pair_loader)} local batches, fewer than one "
            f"gradient group of {microsteps}"
        )
    if steps_per_epoch > available_groups:
        raise ValueError(
            f"optimizer_steps_per_epoch={steps_per_epoch} exceeds the "
            f"non-repeating pair capacity {available_groups}"
        )

    contract = build_run_contract(
        args,
        pair_dataset,
        real_dataset,
        accelerator,
        real_sampler,
        pair_sampler,
        initial_rdpo_lora_record=initial_rdpo_lora_record,
    )
    contract["distributed"]["local_pair_batches"] = len(pair_loader)
    contract["distributed"]["local_real_batches"] = len(real_loader)
    contract["distributed"]["gradient_microsteps"] = microsteps
    contract["distributed"]["cycles_per_epoch"] = steps_per_epoch
    contract["distributed"]["optimizer_updates_per_epoch"] = steps_per_epoch * 2
    contract_path = output_path / "RDPO_RUN_CONTRACT.json"
    if resume_path is None:
        if accelerator.is_main_process:
            atomic_write_json(contract_path, contract)
    else:
        existing_contract = json.loads(contract_path.read_text(encoding="utf-8"))
        if existing_contract != contract:
            raise ValueError(
                "current exact RDPO run contract differs from the original output"
            )
    accelerator.wait_for_everyone()

    position = training_position(
        epoch=0, cycle=0, next_objective="sft", microsteps=microsteps
    )
    resume_rank_state: dict[str, Any] | None = None
    if resume_path is not None:
        assert resume_manifest is not None
        saved_positions = resume_manifest.get("rank_positions", [])
        if not saved_positions:
            raise ValueError("exact RDPO state has no saved rank position")
        saved_epoch = int(saved_positions[0]["epoch"])
        real_sampler.set_epoch(saved_epoch)
        pair_sampler.set_epoch(saved_epoch)
        real_sampler.plan()
        pair_sampler.plan()
        expected_samplers = {
            "real_sft": sampler_fingerprint(
                real_sampler, prepared_batches=len(real_loader)
            ),
            "rdpo_pair": sampler_fingerprint(
                pair_sampler, prepared_batches=len(pair_loader)
            ),
        }
        position = validate_exact_state_manifest(
            resume_manifest,
            run_contract=contract,
            num_processes=accelerator.num_processes,
            microsteps=microsteps,
            steps_per_epoch=steps_per_epoch,
            local_real_batches=len(real_loader),
            local_pair_batches=len(pair_loader),
            train_seed=args.seed,
            real_data_seed=args.data_seed,
            pair_data_seed=args.data_seed + 1,
            samplers=expected_samplers,
        )
        resume_rank_state = load_exact_training_state(
            accelerator=accelerator,
            optimizer=optimizer,
            scheduler=scheduler,
            model_logger=model_logger,
            state_path=resume_path,
            manifest=resume_manifest,
            position=position,
        )

    total_updates = args.num_epochs * steps_per_epoch * 2
    if model_logger.num_steps > total_updates:
        raise ValueError(
            f"saved global step {model_logger.num_steps} exceeds requested total "
            f"updates {total_updates}"
        )
    progress = tqdm(
        total=total_updates,
        initial=model_logger.num_steps,
        disable=not accelerator.is_main_process,
        desc="SFT/RDPO updates",
    )
    set_rdpo_training_mode(accelerator.unwrap_model(model))
    if position["cycle"] == steps_per_epoch:
        # No next-epoch loader iterator existed at the saved boundary. Restore
        # only model/noise RNG; the new epoch gets its normal derived loader seeds.
        if resume_rank_state is not None:
            restore_rng_state(resume_rank_state["rng"])
            resume_rank_state = None
        position = training_position(
            epoch=position["epoch"] + 1,
            cycle=0,
            next_objective="sft",
            microsteps=microsteps,
        )

    last_training_state_step: int | None = (
        model_logger.num_steps if resume_path is not None else None
    )
    for epoch in range(int(position["epoch"]), args.num_epochs):
        if int(position["epoch"]) != epoch:
            position = training_position(
                epoch=epoch,
                cycle=0,
                next_objective="sft",
                microsteps=microsteps,
            )
        real_sampler.set_epoch(epoch)
        pair_sampler.set_epoch(epoch)
        real_generator.manual_seed(epoch_loader_seed(args.data_seed, epoch))
        pair_generator.manual_seed(epoch_loader_seed(args.data_seed + 1, epoch))
        if hasattr(real_loader, "set_epoch"):
            real_loader.set_epoch(epoch)
        if hasattr(pair_loader, "set_epoch"):
            pair_loader.set_epoch(epoch)
        if args.frame_bucketed_sampling:
            real_sampler.plan()
            pair_sampler.plan()
            if accelerator.is_main_process:
                for role, sampler in (
                    ("real_sft", real_sampler),
                    ("rdpo_pair", pair_sampler),
                ):
                    ledger_path = write_role_sampler_ledger(sampler, output_path, role)
                    print(
                        f"{role} epoch sample ledger saved to `{ledger_path}`.",
                        flush=True,
                    )
            accelerator.wait_for_everyone()

        real_cursor = int(position["real_microbatch_cursor"])
        pair_cursor = int(position["pair_microbatch_cursor"])
        real_at_pass_boundary = real_cursor > 0 and real_cursor % len(real_loader) == 0
        pair_at_pass_boundary = pair_cursor > 0 and pair_cursor % len(pair_loader) == 0
        if resume_rank_state is not None and real_at_pass_boundary:
            # At an exact pass boundary the uninterrupted generator has not yet
            # constructed the next iterator. Restore first, then construct it.
            real_generator.set_state(resume_rank_state["real_loader_generator"])
        if resume_rank_state is not None and pair_at_pass_boundary:
            pair_generator.set_state(resume_rank_state["pair_loader_generator"])
        real_batches = batches_from_cursor(
            accelerator,
            real_loader,
            epoch=epoch,
            cursor=real_cursor,
            repeat=True,
        )
        pair_batches = batches_from_cursor(
            accelerator,
            pair_loader,
            epoch=epoch,
            cursor=pair_cursor,
            repeat=False,
        )
        if resume_rank_state is not None:
            # Away from a pass boundary, rebuild the active iterator first and
            # then restore its saved dedicated-generator state for future wraps.
            if not real_at_pass_boundary:
                real_generator.set_state(resume_rank_state["real_loader_generator"])
            if not pair_at_pass_boundary:
                pair_generator.set_state(resume_rank_state["pair_loader_generator"])
            restore_rng_state(resume_rank_state["rng"])
            resume_rank_state = None

        while int(position["cycle"]) < steps_per_epoch:
            objectives = (
                ("sft", "rdpo") if position["next_objective"] == "sft" else ("rdpo",)
            )
            for objective in objectives:
                batches = real_batches if objective == "sft" else pair_batches
                metrics = optimizer_update(
                    objective=objective,
                    batches=batches,
                    microsteps=microsteps,
                    accelerator=accelerator,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    max_grad_norm=args.max_grad_norm,
                )
                primary_loss = metrics[f"{objective}/optimizer_loss"]
                model_logger.on_step_end(
                    accelerator,
                    model,
                    save_steps=args.save_steps,
                    train_loss=primary_loss,
                )
                should_print = model_logger.num_steps % args.log_steps == 0
                model_logger.log_metrics(
                    accelerator,
                    metrics,
                    step=model_logger.num_steps,
                    print_metrics=should_print,
                )
                position = advance_training_position(position, microsteps=microsteps)
                progress.update(1)
                if (
                    args.save_training_state_steps is not None
                    and model_logger.num_steps % args.save_training_state_steps == 0
                ):
                    save_exact_training_state(
                        accelerator=accelerator,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        model_logger=model_logger,
                        position=position,
                        run_contract=contract,
                        steps_per_epoch=steps_per_epoch,
                        microsteps=microsteps,
                        real_sampler=real_sampler,
                        pair_sampler=pair_sampler,
                        real_loader=real_loader,
                        pair_loader=pair_loader,
                        real_generator=real_generator,
                        pair_generator=pair_generator,
                        train_seed=args.seed,
                        real_data_seed=args.data_seed,
                        pair_data_seed=args.data_seed + 1,
                        max_training_states=args.max_training_states,
                    )
                    last_training_state_step = model_logger.num_steps

        if args.save_epoch_checkpoints:
            model_logger.on_epoch_end(accelerator, model, epoch + 1)
        if (
            args.save_training_state
            and last_training_state_step != model_logger.num_steps
        ):
            save_exact_training_state(
                accelerator=accelerator,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                model_logger=model_logger,
                position=position,
                run_contract=contract,
                steps_per_epoch=steps_per_epoch,
                microsteps=microsteps,
                real_sampler=real_sampler,
                pair_sampler=pair_sampler,
                real_loader=real_loader,
                pair_loader=pair_loader,
                real_generator=real_generator,
                pair_generator=pair_generator,
                train_seed=args.seed,
                real_data_seed=args.data_seed,
                pair_data_seed=args.data_seed + 1,
                max_training_states=args.max_training_states,
            )
            last_training_state_step = model_logger.num_steps
        position = training_position(
            epoch=epoch + 1,
            cycle=0,
            next_objective="sft",
            microsteps=microsteps,
        )

    model_logger.save_model(accelerator, model, "final.safetensors")
    model_logger.on_training_end(accelerator, model, save_steps=args.save_steps)
    progress.close()
    if accelerator.is_main_process:
        atomic_write_json(
            output_path / "COMPLETED.json",
            {
                "complete": True,
                "optimizer_updates": model_logger.num_steps,
                "alternating_cycles": model_logger.num_steps // 2,
                "final_checkpoint": "final.safetensors",
                "final_checkpoint_sha256": sha256_file(
                    output_path / "final.safetensors"
                ),
                "run_contract": "RDPO_RUN_CONTRACT.json",
                "run_contract_sha256": sha256_file(contract_path),
                "last_exact_training_state_step": last_training_state_step,
            },
        )
        print(f"RDPO LoRA training complete: {output_path}", flush=True)


if __name__ == "__main__":
    main()
