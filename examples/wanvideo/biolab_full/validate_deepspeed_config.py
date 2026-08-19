#!/usr/bin/env python3
"""Validate the BioLab six-GPU DeepSpeed profiles without importing DeepSpeed."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ModuleNotFoundError as error:  # pragma: no cover - environment guard
    raise SystemExit(
        "PyYAML is required to validate Accelerate configuration files."
    ) from error


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[3]
ZERO2_PROFILES = {"zero2", "zero2_cpu_offload"}
ZERO3_PROFILES = {"zero3", "zero3_cpu_offload"}
CPU_OFFLOAD_PROFILES = {"zero2_cpu_offload", "zero3_cpu_offload"}


def existing_path(path: Path, bases: tuple[Path, ...]) -> Path:
    """Resolve an absolute or base-relative path and require a regular file."""

    candidates = [path] if path.is_absolute() else [base / path for base in bases]
    checked: list[Path] = []
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved not in checked:
            checked.append(resolved)
        if resolved.is_file():
            return resolved
    rendered = "\n  - ".join(str(candidate) for candidate in checked)
    raise FileNotFoundError(f"Configuration file was not found; checked:\n  - {rendered}")


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a YAML mapping at the document root")
    return value


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object at the document root")
    return value


def require_equal(
    errors: list[str], actual: Any, expected: Any, location: str
) -> None:
    if actual != expected or type(actual) is not type(expected):
        errors.append(f"{location}: expected {expected!r}, found {actual!r}")


def require_mapping(
    errors: list[str], parent: dict[str, Any], key: str, location: str
) -> dict[str, Any]:
    value = parent.get(key)
    if not isinstance(value, dict):
        errors.append(f"{location}.{key}: expected a mapping/object")
        return {}
    return value


def validate_accelerate(
    config: dict[str, Any],
    profile: str,
    errors: list[str],
    expected_processes: int,
) -> str | None:
    expected = {
        "compute_environment": "LOCAL_MACHINE",
        "distributed_type": "DEEPSPEED",
        "machine_rank": 0,
        "num_machines": 1,
        "num_processes": expected_processes,
        "use_cpu": False,
    }
    for key, value in expected.items():
        require_equal(errors, config.get(key), value, f"accelerate.{key}")
    if "mixed_precision" in config:
        errors.append(
            "accelerate.mixed_precision: expected to be absent when using "
            "deepspeed_config_file; BF16 is controlled by the DeepSpeed JSON"
        )

    deepspeed = require_mapping(errors, config, "deepspeed_config", "accelerate")
    require_equal(
        errors,
        deepspeed.get("zero3_init_flag"),
        profile in ZERO3_PROFILES,
        "accelerate.deepspeed_config.zero3_init_flag",
    )
    path = deepspeed.get("deepspeed_config_file")
    if not isinstance(path, str) or not path.strip():
        errors.append(
            "accelerate.deepspeed_config.deepspeed_config_file: "
            "expected a non-empty path"
        )
        return None
    return path


def validate_deepspeed(
    config: dict[str, Any], profile: str, errors: list[str]
) -> None:
    expected_stage = 2 if profile in ZERO2_PROFILES else 3
    cpu_offload = profile in CPU_OFFLOAD_PROFILES

    if cpu_offload:
        require_equal(
            errors,
            config.get("zero_force_ds_cpu_optimizer"),
            False,
            "deepspeed.zero_force_ds_cpu_optimizer",
        )
    elif "zero_force_ds_cpu_optimizer" in config:
        errors.append(
            "deepspeed.zero_force_ds_cpu_optimizer: expected to be absent"
        )

    bf16 = require_mapping(errors, config, "bf16", "deepspeed")
    require_equal(errors, bf16.get("enabled"), True, "deepspeed.bf16.enabled")

    fp16 = require_mapping(errors, config, "fp16", "deepspeed")
    require_equal(errors, fp16.get("enabled"), False, "deepspeed.fp16.enabled")

    zero = require_mapping(errors, config, "zero_optimization", "deepspeed")
    require_equal(
        errors,
        zero.get("stage"),
        expected_stage,
        "deepspeed.zero_optimization.stage",
    )

    activation = require_mapping(
        errors, config, "activation_checkpointing", "deepspeed"
    )
    for key in (
        "partition_activations",
        "cpu_checkpointing",
        "contiguous_memory_optimization",
    ):
        if type(activation.get(key)) is not bool:
            errors.append(
                f"deepspeed.activation_checkpointing.{key}: expected a boolean"
            )

    optimizer_offload = require_mapping(
        errors, zero, "offload_optimizer", "deepspeed.zero_optimization"
    )
    require_equal(
        errors,
        optimizer_offload.get("device"),
        "cpu" if cpu_offload else "none",
        "deepspeed.zero_optimization.offload_optimizer.device",
    )
    require_equal(
        errors,
        optimizer_offload.get("pin_memory"),
        cpu_offload,
        "deepspeed.zero_optimization.offload_optimizer.pin_memory",
    )

    if expected_stage == 2:
        stage3_only_keys = (
            "offload_param",
            "sub_group_size",
            "stage3_prefetch_bucket_size",
            "stage3_param_persistence_threshold",
            "stage3_max_live_parameters",
            "stage3_max_reuse_distance",
            "stage3_gather_16bit_weights_on_model_save",
        )
        for key in stage3_only_keys:
            if key in zero:
                errors.append(
                    f"deepspeed.zero_optimization.{key}: expected to be absent "
                    "for ZeRO-2"
                )
        require_equal(
            errors,
            zero.get("round_robin_gradients"),
            cpu_offload,
            "deepspeed.zero_optimization.round_robin_gradients",
        )
        require_equal(
            errors,
            activation.get("partition_activations"),
            False,
            "deepspeed.activation_checkpointing.partition_activations",
        )
        require_equal(
            errors,
            activation.get("cpu_checkpointing"),
            False,
            "deepspeed.activation_checkpointing.cpu_checkpointing",
        )
    else:
        require_equal(
            errors,
            zero.get("stage3_gather_16bit_weights_on_model_save"),
            True,
            "deepspeed.zero_optimization."
            "stage3_gather_16bit_weights_on_model_save",
        )
        parameter_offload = require_mapping(
            errors, zero, "offload_param", "deepspeed.zero_optimization"
        )
        require_equal(
            errors,
            parameter_offload.get("device"),
            "cpu" if cpu_offload else "none",
            "deepspeed.zero_optimization.offload_param.device",
        )
        require_equal(
            errors,
            parameter_offload.get("pin_memory"),
            cpu_offload,
            "deepspeed.zero_optimization.offload_param.pin_memory",
        )
        require_equal(
            errors,
            activation.get("partition_activations"),
            cpu_offload,
            "deepspeed.activation_checkpointing.partition_activations",
        )
        require_equal(
            errors,
            activation.get("cpu_checkpointing"),
            cpu_offload,
            "deepspeed.activation_checkpointing.cpu_checkpointing",
        )


def positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Validate a six-GPU BF16 BioLab DeepSpeed profile."
    )
    result.add_argument(
        "--profile",
        required=True,
        choices=("zero2", "zero2_cpu_offload", "zero3", "zero3_cpu_offload"),
        help="Expected profile contract.",
    )
    result.add_argument(
        "--accelerate-config",
        required=True,
        type=Path,
        help="Accelerate YAML path, absolute or relative to cwd/repository/script.",
    )
    result.add_argument(
        "--expected-processes",
        type=positive_integer,
        default=6,
        help="Required Accelerate process count (default: 6).",
    )
    return result


def main() -> int:
    args = parser().parse_args()
    try:
        accelerate_path = existing_path(
            args.accelerate_config,
            (Path.cwd(), REPO_ROOT, SCRIPT_DIR),
        )
        accelerate_config = load_yaml(accelerate_path)
        errors: list[str] = []
        deepspeed_reference = validate_accelerate(
            accelerate_config, args.profile, errors, args.expected_processes
        )
        if deepspeed_reference is None:
            deepspeed_path = None
        else:
            deepspeed_path = existing_path(
                Path(deepspeed_reference),
                (REPO_ROOT, accelerate_path.parent, Path.cwd()),
            )
            validate_deepspeed(load_json(deepspeed_path), args.profile, errors)
    except (FileNotFoundError, json.JSONDecodeError, yaml.YAMLError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    if errors:
        print("DeepSpeed configuration validation failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 2

    print(
        f"Validated profile={args.profile} accelerate={accelerate_path} "
        f"deepspeed={deepspeed_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
