#!/usr/bin/env python3
"""Validate a FineBio six-rank frame-bucket epoch ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


STAGE_CONTRACTS = {
    121: (259, 5),
    161: (637, 4),
    337: (816, 1),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--ledger", required=True, type=Path)
    result.add_argument(
        "--frame-limit", required=True, type=int, choices=tuple(STAGE_CONTRACTS),
    )
    result.add_argument("--metadata", required=True, type=Path)
    result.add_argument("--data-seed", type=int, default=17)
    result.add_argument("--world-size", type=int, default=6)
    return result


def main() -> int:
    args = parser().parse_args()
    optimizer_steps, expected_padding = STAGE_CONTRACTS[args.frame_limit]
    expected_global_samples = optimizer_steps * args.world_size
    expected_rows = expected_global_samples - expected_padding

    try:
        with args.ledger.open("r", encoding="utf-8") as handle:
            ledger = json.load(handle)
        metadata_sha256 = sha256_file(args.metadata)
    except (OSError, json.JSONDecodeError) as error:
        print(f"ERROR: cannot read ledger contract: {error}", file=sys.stderr)
        return 2

    expected_scalars = {
        "sampler_policy": "online_frame_bucket_global_groups",
        "sampler_version": 1,
        "data_seed": args.data_seed,
        "epoch": 0,
        "world_size": args.world_size,
        "num_metadata_samples": expected_rows,
        "num_global_samples": expected_global_samples,
    }
    errors: list[str] = []
    for key, expected in expected_scalars.items():
        if ledger.get(key) != expected:
            errors.append(
                f"{key}: expected {expected!r}, found {ledger.get(key)!r}"
            )

    fingerprint = ledger.get("metadata_fingerprint", {})
    if not isinstance(fingerprint, dict):
        errors.append("metadata_fingerprint must be an object")
    else:
        if fingerprint.get("kind") != "metadata_file_sha256":
            errors.append("metadata_fingerprint.kind is not metadata_file_sha256")
        if fingerprint.get("sha256") != metadata_sha256:
            errors.append("training metadata fingerprint drift")

    expected_per_rank = {
        str(rank): optimizer_steps for rank in range(args.world_size)
    }
    if ledger.get("per_rank_counts") != expected_per_rank:
        errors.append("per_rank_counts drift")

    padding = ledger.get("padding_duplicates")
    if not isinstance(padding, list) or len(padding) != expected_padding:
        errors.append(
            f"expected {expected_padding} padding duplicates, "
            f"found {0 if not isinstance(padding, list) else len(padding)}"
        )

    duplicated_ids = ledger.get("duplicated_clip_ids")
    if not isinstance(duplicated_ids, list) or len(duplicated_ids) != expected_padding:
        errors.append("duplicated_clip_ids count drift")

    samples = ledger.get("samples")
    if not isinstance(samples, list) or len(samples) != expected_global_samples:
        errors.append("global sample ledger length drift")
    else:
        invalid_frames = [
            sample.get("num_frames")
            for sample in samples
            if not isinstance(sample.get("num_frames"), int)
            or sample["num_frames"] > args.frame_limit
            or (sample["num_frames"] - 1) % 4
        ]
        if invalid_frames:
            errors.append(
                f"{len(invalid_frames)} samples violate the <= "
                f"{args.frame_limit}, 4n+1 frame contract"
            )

    if errors:
        print("FineBio epoch-ledger validation failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 2

    print(
        f"validated_ledger={args.ledger} optimizer_steps={optimizer_steps} "
        f"padding_duplicates={expected_padding}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
