#!/usr/bin/env python3
import argparse
from collections import defaultdict
from pathlib import Path

from safetensors.torch import safe_open


def group_name(key: str) -> str:
    if ".ffn.0." in key:
        return "ffn.0"
    if ".ffn.2." in key:
        return "ffn.2"
    prefix = key.split(".lora_", 1)[0]
    return prefix.rsplit(".", 1)[-1]


def tensor_numel(shape) -> int:
    n = 1
    for dim in shape:
        n *= dim
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a DiffSynth/PEFT LoRA safetensors checkpoint.")
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()

    total = 0
    key_count = 0
    by_group = defaultdict(int)
    ranks = defaultdict(list)

    with safe_open(args.checkpoint, framework="pt", device="cpu") as f:
        for key in f.keys():
            shape = tuple(f.get_tensor(key).shape)
            numel = tensor_numel(shape)
            total += numel
            key_count += 1
            by_group[group_name(key)] += numel
            if ".lora_A." in key and shape:
                ranks[group_name(key)].append(shape[0])
            elif ".lora_B." in key and len(shape) > 1:
                ranks[group_name(key)].append(shape[1])

    print(f"checkpoint={args.checkpoint}")
    print(f"keys={key_count}")
    print(f"trainable_params={total}")
    print(f"approx_bf16_size_mib={total * 2 / 1024 / 1024:.1f}")
    for group, count in sorted(by_group.items()):
        unique_ranks = sorted(set(ranks[group]))
        rank_label = ",".join(str(rank) for rank in unique_ranks) if unique_ranks else "?"
        print(f"group={group} params={count} ranks={rank_label}")


if __name__ == "__main__":
    main()
