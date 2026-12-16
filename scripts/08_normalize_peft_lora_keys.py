#!/usr/bin/env python3
"""
08_normalize_peft_lora_keys.py

Normalize recovered PEFT LoRA tensor names for llama.cpp convert_lora_to_gguf.py.

Input names produced by the recovery tool:
  base_model.model.model....lora_A.default.weight
  base_model.model.model....lora_B.default.weight

llama.cpp expects:
  base_model.model.model....lora_A.weight
  base_model.model.model....lora_B.weight

Only tensor KEYS are changed. Tensor values are copied bit-for-bit.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from collections import defaultdict

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def normalize_key(k: str) -> str:
    k2 = k.replace(".lora_A.default.weight", ".lora_A.weight")
    k2 = k2.replace(".lora_B.default.weight", ".lora_B.weight")
    return k2


def module_side(k: str):
    if ".lora_A.weight" in k:
        return k.split(".lora_A.weight")[0], "A"
    if ".lora_B.weight" in k:
        return k.split(".lora_B.weight")[0], "B"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, type=Path,
                    help="Source recovered adapter directory")
    ap.add_argument("--out", required=True, type=Path,
                    help="Output normalized adapter directory")
    args = ap.parse_args()

    src = args.adapter / "adapter_model.safetensors"
    cfg = args.adapter / "adapter_config.json"

    if not src.exists():
        raise FileNotFoundError(src)
    if not cfg.exists():
        raise FileNotFoundError(cfg)

    args.out.mkdir(parents=True, exist_ok=True)

    tensors = {}
    renamed = 0
    untouched = 0
    seen_old = set()

    print("Reading:", src)

    with safe_open(str(src), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        keys = list(f.keys())

        for i, old in enumerate(keys, 1):
            if old in seen_old:
                raise RuntimeError(f"Duplicate input key: {old}")
            seen_old.add(old)

            new = normalize_key(old)
            if new in tensors:
                raise RuntimeError(f"Key collision after normalization: {new}")

            t = f.get_tensor(old)
            tensors[new] = t

            if new != old:
                renamed += 1
            else:
                untouched += 1

            if i <= 4 or i == len(keys):
                print(f"[{i}/{len(keys)}] {old}")
                if new != old:
                    print(f"           -> {new}")

    # Structural validation: every normalized module must have both A and B.
    pairs = defaultdict(dict)
    unexpected = []

    for k, t in tensors.items():
        ms = module_side(k)
        if ms is None:
            unexpected.append(k)
            continue
        module, side = ms
        pairs[module][side] = t

    incomplete = [
        (m, sorted(ab.keys()))
        for m, ab in pairs.items()
        if set(ab.keys()) != {"A", "B"}
    ]

    if unexpected:
        raise RuntimeError(
            "Unexpected non-LoRA tensors remain after normalization:\n"
            + "\n".join(unexpected[:20])
        )

    if incomplete:
        raise RuntimeError(
            "Incomplete A/B pairs:\n"
            + "\n".join(f"{m}: {sides}" for m, sides in incomplete[:20])
        )

    # Shape validation for ordinary Linear LoRA:
    # A: [r, in], B: [out, r]
    bad_shapes = []
    ranks = set()
    for m, ab in pairs.items():
        A = ab["A"]
        B = ab["B"]
        if A.ndim != 2 or B.ndim != 2:
            bad_shapes.append((m, tuple(A.shape), tuple(B.shape), "ndim"))
            continue
        if A.shape[0] != B.shape[1]:
            bad_shapes.append((m, tuple(A.shape), tuple(B.shape), "rank mismatch"))
            continue
        ranks.add(int(A.shape[0]))

    if bad_shapes:
        raise RuntimeError(
            "Invalid LoRA shapes:\n"
            + "\n".join(map(str, bad_shapes[:20]))
        )

    out_model = args.out / "adapter_model.safetensors"

    out_meta = dict(metadata)
    out_meta["normalized_for_llamacpp"] = "true"
    out_meta["key_transform"] = (
        ".lora_A.default.weight->.lora_A.weight;"
        ".lora_B.default.weight->.lora_B.weight"
    )

    print()
    print("Writing:", out_model)
    save_file(
        {k: v.contiguous() for k, v in tensors.items()},
        str(out_model),
        metadata=out_meta,
    )

    shutil.copy2(cfg, args.out / "adapter_config.json")

    report = {
        "source": str(args.adapter.resolve()),
        "output": str(args.out.resolve()),
        "input_tensor_count": len(keys),
        "output_tensor_count": len(tensors),
        "renamed_tensor_count": renamed,
        "untouched_tensor_count": untouched,
        "module_count": len(pairs),
        "ranks_found": sorted(ranks),
        "all_pairs_complete": True,
        "key_transform": {
            ".lora_A.default.weight": ".lora_A.weight",
            ".lora_B.default.weight": ".lora_B.weight",
        },
    }
    with (args.out / "normalization_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print()
    print("=== DONE ===")
    print(f"LoRA tensors : {len(tensors)}")
    print(f"Modules      : {len(pairs)}")
    print(f"Renamed      : {renamed}")
    print(f"Ranks        : {sorted(ranks)}")
    print(f"Adapter      : {out_model}")
    print(f"Config       : {args.out / 'adapter_config.json'}")
    print(f"Report       : {args.out / 'normalization_report.json'}")


if __name__ == "__main__":
    main()