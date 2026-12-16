#!/usr/bin/env python3
"""
03_roundtrip_verify.py

Independent verification of a recovered adapter.

For each LoRA tensor pair:
    reconstructed = BASE + scale * B @ A
using the same dtype-cast pattern as the documented manual merge.

Then compare reconstructed weights against the official MERGED checkpoint.

No transformers / PEFT model loading is required.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

import torch
from safetensors import safe_open


def read_weight_map(model_dir: Path) -> Dict[str, str]:
    idx = model_dir / "model.safetensors.index.json"
    if idx.exists():
        with idx.open("r", encoding="utf-8") as f:
            return json.load(f)["weight_map"]

    idxs = sorted(model_dir.glob("*.safetensors.index.json"))
    if idxs:
        with idxs[0].open("r", encoding="utf-8") as f:
            return json.load(f)["weight_map"]

    out = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = sf.name
    if not out:
        raise FileNotFoundError(f"No safetensors in {model_dir}")
    return out


def weight_key_from_adapter_key(k: str):
    prefix = "base_model.model."
    if not k.startswith(prefix):
        return None
    if ".lora_A." in k:
        module = k.split(".lora_A.")[0][len(prefix):]
        return module + ".weight", "A"
    if ".lora_B." in k:
        module = k.split(".lora_B.")[0][len(prefix):]
        return module + ".weight", "B"
    return None


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--merged", required=True, type=Path)
    ap.add_argument("--adapter", required=True, type=Path, help="Recovered LoRA directory")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=Path("roundtrip_report.json"))
    args = ap.parse_args()

    with (args.adapter / "adapter_config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    rank = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / rank

    pairs = defaultdict(dict)
    with safe_open(str(args.adapter / "adapter_model.safetensors"), framework="pt", device="cpu") as af:
        for k in af.keys():
            parsed = weight_key_from_adapter_key(k)
            if parsed:
                wk, side = parsed
                pairs[wk][side] = af.get_tensor(k)

    base_map = read_weight_map(args.base)
    merged_map = read_weight_map(args.merged)

    groups = defaultdict(list)
    for wk, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            continue
        if wk not in base_map or wk not in merged_map:
            continue
        groups[(base_map[wk], merged_map[wk])].append(wk)

    items = []
    total_numel = 0
    total_exact = 0
    total_sq = 0.0
    total_target_sq = 0.0
    max_abs_global = 0.0

    dev = args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"

    for (bfname, mfname), keys in sorted(groups.items()):
        with safe_open(str(args.base / bfname), framework="pt", device="cpu") as bf, \
             safe_open(str(args.merged / mfname), framework="pt", device="cpu") as mf:

            for i, wk in enumerate(keys, 1):
                base = bf.get_tensor(wk)
                target = mf.get_tensor(wk)
                A = pairs[wk]["A"].float()
                B = pairs[wk]["B"].float()

                bd = base.to(dev)
                td = target.to(dev)
                ad = A.to(dev)
                bfac = B.to(dev)

                delta = scale * (bfac @ ad)
                recon = (bd + delta.to(bd.dtype)).to(bd.dtype)

                diff = recon.float() - td.float()
                n = diff.numel()
                exact = int(torch.count_nonzero(recon == td).item())
                sq = float((diff.double() * diff.double()).sum().item())
                tsq = float((td.double() * td.double()).sum().item())
                ma = float(diff.abs().max().item()) if n else 0.0

                item = {
                    "weight_key": wk,
                    "shape": list(base.shape),
                    "exact_ratio": exact / max(1, n),
                    "max_abs_error": ma,
                    "mean_abs_error": float(diff.abs().double().mean().item()) if n else 0.0,
                    "relative_fro_error": math.sqrt(sq) / math.sqrt(tsq) if tsq > 0 else 0.0,
                }
                items.append(item)

                total_numel += n
                total_exact += exact
                total_sq += sq
                total_target_sq += tsq
                max_abs_global = max(max_abs_global, ma)

                print(
                    f"{wk}: exact={item['exact_ratio']:.6f} "
                    f"relF={item['relative_fro_error']:.3e} "
                    f"max={item['max_abs_error']:.3e}"
                )

                del base, target, A, B, bd, td, ad, bfac, delta, recon, diff
                gc.collect()
                if dev.startswith("cuda"):
                    torch.cuda.empty_cache()

    summary = {
        "rank": rank,
        "alpha": alpha,
        "scale": scale,
        "module_count": len(items),
        "element_exact_ratio": total_exact / max(1, total_numel),
        "global_relative_fro_error": (
            math.sqrt(total_sq) / math.sqrt(total_target_sq)
            if total_target_sq > 0 else 0.0
        ),
        "global_max_abs_error": max_abs_global,
    }

    payload = {"summary": summary, "items": items}
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print()
    print("=== GLOBAL ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"report: {args.out}")


if __name__ == "__main__":
    main()