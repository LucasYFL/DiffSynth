#!/usr/bin/env python3
"""Validate a gathered Wan2.2 I2V-A14B full-weight checkpoint and its values."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open


EXPECTED_TENSORS = 1_095
EXPECTED_NUMEL = 14_288_901_184
EXPECTED_DTYPE = "BF16"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--checkpoint", required=True, type=Path)
    result.add_argument(
        "--base-index",
        required=True,
        type=Path,
        help="The selected expert's diffusion_pytorch_model.safetensors.index.json.",
    )
    return result


def main() -> int:
    args = parser().parse_args()
    errors: list[str] = []

    if not args.checkpoint.is_file():
        errors.append(f"missing checkpoint: {args.checkpoint}")
    if not args.base_index.is_file():
        errors.append(f"missing base index: {args.base_index}")
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 2

    try:
        with args.base_index.open("r", encoding="utf-8") as handle:
            index = json.load(handle)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError("base index has no weight_map object")
        expected_keys = set(weight_map)

        with safe_open(
            args.checkpoint, framework="pt", device="cpu",
        ) as checkpoint:
            checkpoint_keys = set(checkpoint.keys())
            missing = sorted(expected_keys - checkpoint_keys)
            unexpected = sorted(checkpoint_keys - expected_keys)
            dtypes: set[str] = set()
            numel = 0
            for key in checkpoint_keys:
                tensor_slice = checkpoint.get_slice(key)
                dtypes.add(tensor_slice.get_dtype())
                numel += math.prod(tensor_slice.get_shape())
    except (OSError, ValueError, json.JSONDecodeError, SafetensorError) as error:
        print(f"ERROR: cannot read checkpoint contract: {error}", file=sys.stderr)
        return 2

    if len(expected_keys) != EXPECTED_TENSORS:
        errors.append(
            f"base index expected {EXPECTED_TENSORS} tensors, "
            f"found {len(expected_keys)}"
        )
    if missing:
        errors.append(f"checkpoint is missing {len(missing)} base-index keys")
    if unexpected:
        errors.append(f"checkpoint has {len(unexpected)} unexpected keys")
    if any("lora_" in key.lower() for key in checkpoint_keys):
        errors.append("checkpoint contains LoRA keys")
    if len(checkpoint_keys) != EXPECTED_TENSORS:
        errors.append(
            f"checkpoint expected {EXPECTED_TENSORS} tensors, "
            f"found {len(checkpoint_keys)}"
        )
    if numel != EXPECTED_NUMEL:
        errors.append(
            f"checkpoint expected {EXPECTED_NUMEL} elements, found {numel}"
        )
    if dtypes != {EXPECTED_DTYPE}:
        errors.append(
            f"checkpoint expected only {EXPECTED_DTYPE}, found {sorted(dtypes)}"
        )

    if errors:
        print("Full-checkpoint validation failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 2

    scanned_numel = 0
    try:
        with safe_open(
            args.checkpoint, framework="pt", device="cpu",
        ) as checkpoint:
            for key in sorted(checkpoint_keys):
                tensor = checkpoint.get_tensor(key)
                scanned_numel += tensor.numel()
                if not bool(torch.isfinite(tensor).all().item()):
                    errors.append(
                        f"checkpoint tensor contains non-finite values: {key}"
                    )
                    break
    except (OSError, RuntimeError, SafetensorError) as error:
        errors.append(f"cannot scan checkpoint tensor values: {error}")

    if scanned_numel != EXPECTED_NUMEL and not errors:
        errors.append(
            f"finite-value scan expected {EXPECTED_NUMEL} elements, "
            f"scanned {scanned_numel}"
        )
    if errors:
        print("Full-checkpoint value validation failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 2

    size_gib = args.checkpoint.stat().st_size / 2**30
    print(
        f"validated_full_checkpoint={args.checkpoint} "
        f"tensors={len(checkpoint_keys)} numel={numel} "
        f"dtype={EXPECTED_DTYPE} finite_numel={scanned_numel} "
        f"size_gib={size_gib:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
