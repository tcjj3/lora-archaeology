#!/usr/bin/env python3
"""
04_interval_refine.py

BF16-interval-aware refinement for a recovered LoRA adapter.

Why this exists:
  A merged BF16 checkpoint does not reveal the exact pre-quantization delta.
  For each target BF16 weight T, there is an interval of real-valued sums that
  all round to T. Ordinary MSE incorrectly treats only T itself as correct.

This refiner optimizes rank-r LoRA factors so that, after:
    delta_fp32 = scale * (B @ A)
    delta_bf16 = BF16(delta_fp32)
    merged_bf16 = BF16(base_bf16 + delta_bf16)
the result lands in the SAME BF16 quantization bin as the official merged
checkpoint.

The forward path uses exact BF16 quantization; the optimization loss uses the
target BF16 rounding interval with a straight-through estimator (STE) for the
inner delta quantization.

This is designed to run one module at a time, so 31B checkpoints never need to
be loaded as full models.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from safetensors_stream import SafeTensorStream, read_weight_map


def adapter_key_to_weight_key(key: str):
    prefix = "base_model.model."
    if not key.startswith(prefix):
        return None
    if ".lora_A." in key:
        module = key.split(".lora_A.")[0][len(prefix):]
        return module + ".weight", "A"
    if ".lora_B." in key:
        module = key.split(".lora_B.")[0][len(prefix):]
        return module + ".weight", "B"
    return None


@torch.inference_mode()
def actual_merge(base: torch.Tensor, A: torch.Tensor, B: torch.Tensor, scale: float):
    """Exact forward used for verification."""
    delta = scale * (B.float() @ A.float())
    return (base + delta.to(base.dtype)).to(base.dtype)


@torch.inference_mode()
def metrics(recon: torch.Tensor, target: torch.Tensor):
    rf = recon.float()
    tf = target.float()
    d = rf - tf
    n = d.numel()
    exact = int(torch.count_nonzero(recon == target).item())
    sq = float((d.double() * d.double()).sum().item())
    tsq = float((tf.double() * tf.double()).sum().item())
    return {
        "exact_ratio": exact / max(1, n),
        "mae": float(d.abs().double().mean().item()) if n else 0.0,
        "max_abs_error": float(d.abs().max().item()) if n else 0.0,
        "relative_fro_error": math.sqrt(sq) / math.sqrt(tsq) if tsq > 0 else 0.0,
    }


def bf16_rounding_interval(target_bf16: torch.Tensor):
    """
    Return FP32 [lo, hi] midpoints of the BF16 rounding cell for target.
    For ordinary finite weights this is the Voronoi cell between neighboring
    representable BF16 numbers. Tie-to-even boundary details are measure-zero
    for optimization and do not affect the exact post-check.
    """
    if target_bf16.dtype != torch.bfloat16:
        raise TypeError("target must be torch.bfloat16")

    neg_inf = torch.full_like(target_bf16, -float("inf"))
    pos_inf = torch.full_like(target_bf16,  float("inf"))
    prev_b = torch.nextafter(target_bf16, neg_inf)
    next_b = torch.nextafter(target_bf16, pos_inf)

    t = target_bf16.float()
    lo = (prev_b.float() + t) * 0.5
    hi = (t + next_b.float()) * 0.5
    return lo, hi


def refine_one(
    base_cpu: torch.Tensor,
    target_cpu: torch.Tensor,
    A_cpu: torch.Tensor,
    B_cpu: torch.Tensor,
    scale: float,
    device: str,
    steps: int,
    lr: float,
    anchor_lambda: float,
    log_every: int,
    patience: int,
):
    if not torch.cuda.is_available() and device.startswith("cuda"):
        raise RuntimeError("CUDA requested but unavailable")

    dev = torch.device(device)
    base = base_cpu.to(dev)
    target = target_cpu.to(dev)
    if base.dtype != torch.bfloat16 or target.dtype != torch.bfloat16:
        raise TypeError("Interval refiner currently expects BF16 base + merged tensors")

    A0 = A_cpu.float().to(dev)
    B0 = B_cpu.float().to(dev)
    A = torch.nn.Parameter(A0.clone())
    B = torch.nn.Parameter(B0.clone())

    # Target output bin is constant for all optimization steps.
    with torch.no_grad():
        lo, hi = bf16_rounding_interval(target)

    opt = torch.optim.Adam([A, B], lr=lr)

    history = []
    best_exact = -1.0
    best_A = A.detach().clone()
    best_B = B.detach().clone()
    stale = 0

    def evaluate(step, loss_value=None, violation_value=None):
        nonlocal best_exact, best_A, best_B, stale
        with torch.no_grad():
            recon = actual_merge(base, A, B, scale)
            m = metrics(recon, target)
            row = {
                "step": step,
                **m,
            }
            if loss_value is not None:
                row["loss"] = float(loss_value)
            if violation_value is not None:
                row["violating_ratio"] = float(violation_value)
            history.append(row)

            if m["exact_ratio"] > best_exact:
                best_exact = m["exact_ratio"]
                best_A.copy_(A.detach())
                best_B.copy_(B.detach())
                stale = 0
            else:
                stale += log_every

            print(
                f"      interval step {step:4d}/{steps}: "
                f"exact={m['exact_ratio']:.6f} "
                f"relF={m['relative_fro_error']:.3e} "
                f"mae={m['mae']:.3e}"
                + (f" violate={violation_value:.6f}" if violation_value is not None else "")
                + (f" loss={loss_value:.3e}" if loss_value is not None else "")
            )
            del recon

    # Baseline.
    evaluate(0)

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)

        # Rank-r delta in FP32.
        delta = scale * (B @ A)

        # Exact BF16 forward value, but identity gradient through the cast:
        #   q_ste(x) = x + stopgrad(q(x) - x)
        delta_q_float = delta.to(torch.bfloat16).float()
        delta_q_ste = delta + (delta_q_float - delta).detach()

        # Pre-final-round sum. If this lies inside [lo, hi], the final BF16
        # rounding should hit target exactly.
        s = base.float() + delta_q_ste

        below = torch.relu(lo - s)
        above = torch.relu(s - hi)

        # Only penalize values outside the correct BF16 cell.
        interval_loss = (below.square() + above.square()).mean()

        # Small factor-space anchor: prefer the nearest solution to the SVD
        # initialization instead of drifting among many equivalent factors.
        if anchor_lambda > 0:
            anchor = (
                (A - A0).square().mean()
                + (B - B0).square().mean()
            )
            loss = interval_loss + anchor_lambda * anchor
        else:
            anchor = None
            loss = interval_loss

        loss.backward()
        opt.step()

        if step == 1 or step % log_every == 0 or step == steps:
            with torch.no_grad():
                violating = ((s < lo) | (s > hi)).float().mean().item()
                loss_val = loss.item()
            evaluate(step, loss_val, violating)

            if patience > 0 and stale >= patience:
                print(f"      early stop: no exact-ratio improvement for {stale} steps")
                break

        del delta, delta_q_float, delta_q_ste, s, below, above, interval_loss, loss
        if anchor is not None:
            del anchor

    # Restore the checkpoint with highest actual BF16 exact ratio.
    A_out = best_A.cpu()
    B_out = best_B.cpu()

    del base, target, A0, B0, A, B, best_A, best_B, lo, hi, opt
    torch.cuda.empty_cache()
    gc.collect()
    return A_out, B_out, history


def main():
    ap = argparse.ArgumentParser(
        description="Refine recovered LoRA factors against BF16 output intervals."
    )
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--merged", required=True, type=Path)
    ap.add_argument("--adapter", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)

    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--anchor-lambda", type=float, default=1e-4)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--patience", type=int, default=0)

    ap.add_argument("--include-regex", default=None)
    ap.add_argument("--exclude-regex", default=None)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    with (args.adapter / "adapter_config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    rank = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / rank

    include_re = re.compile(args.include_regex) if args.include_regex else None
    exclude_re = re.compile(args.exclude_regex) if args.exclude_regex else None

    adapter_path = args.adapter / "adapter_model.safetensors"
    tensors = {}
    pairs = defaultdict(dict)

    with safe_open(str(adapter_path), framework="pt", device="cpu") as af:
        for k in af.keys():
            t = af.get_tensor(k)
            parsed = adapter_key_to_weight_key(k)
            if parsed is None:
                tensors[k] = t
                continue
            wk, side = parsed
            pairs[wk][side] = (k, t)

    selected = []
    for wk, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            continue
        if include_re and not include_re.search(wk):
            continue
        if exclude_re and exclude_re.search(wk):
            continue
        selected.append(wk)

    if not selected:
        raise RuntimeError("No adapter modules selected")

    base_map = read_weight_map(args.base)
    merged_map = read_weight_map(args.merged)

    print("=== BF16 Interval Refinement ===")
    print(f"BASE       : {args.base.resolve()}")
    print(f"MERGED     : {args.merged.resolve()}")
    print(f"ADAPTER    : {args.adapter.resolve()}")
    print(f"OUT        : {args.out.resolve()}")
    print(f"rank/alpha : {rank}/{alpha}  scale={scale}")
    print(f"modules    : {len(selected)}")
    print(f"steps      : {args.steps}")
    print(f"lr         : {args.lr}")
    print(f"anchor     : {args.anchor_lambda}")
    print()

    # Preserve unselected LoRA pairs unchanged too.
    for wk, ab in pairs.items():
        if wk not in selected:
            for side in ("A", "B"):
                if side in ab:
                    k, t = ab[side]
                    tensors[k] = t

    manifest = {
        "method": "bf16_interval_refinement",
        "rank": rank,
        "alpha": alpha,
        "scale": scale,
        "steps": args.steps,
        "lr": args.lr,
        "anchor_lambda": args.anchor_lambda,
        "items": [],
    }

    # Group selected modules by shard pair.
    groups = defaultdict(list)
    for wk in selected:
        if wk not in base_map or wk not in merged_map:
            raise KeyError(f"{wk} not found in both checkpoints")
        groups[(base_map[wk], merged_map[wk])].append(wk)

    done = 0
    for (bfname, mfname), wks in sorted(groups.items()):
        with SafeTensorStream(args.base / bfname) as bf, \
             SafeTensorStream(args.merged / mfname) as mf:

            for wk in wks:
                done += 1
                print(f"[{done}/{len(selected)}] {wk}")
                base = bf.get_tensor(wk)
                target = mf.get_tensor(wk)

                a_key, A = pairs[wk]["A"]
                b_key, B = pairs[wk]["B"]

                with torch.no_grad():
                    dev = torch.device(args.device)
                    before = metrics(
                        actual_merge(
                            base.to(dev),
                            A.to(dev),
                            B.to(dev),
                            scale,
                        ),
                        target.to(dev),
                    )
                print(
                    f"    before: exact={before['exact_ratio']:.6f} "
                    f"relF={before['relative_fro_error']:.3e} "
                    f"mae={before['mae']:.3e}"
                )
                torch.cuda.empty_cache()

                A2, B2, history = refine_one(
                    base, target, A, B, scale,
                    device=args.device,
                    steps=args.steps,
                    lr=args.lr,
                    anchor_lambda=args.anchor_lambda,
                    log_every=args.log_every,
                    patience=args.patience,
                )

                with torch.no_grad():
                    dev = torch.device(args.device)
                    after = metrics(
                        actual_merge(
                            base.to(dev),
                            A2.to(dev),
                            B2.to(dev),
                            scale,
                        ),
                        target.to(dev),
                    )
                print(
                    f"    after : exact={after['exact_ratio']:.6f} "
                    f"relF={after['relative_fro_error']:.3e} "
                    f"mae={after['mae']:.3e}"
                )

                tensors[a_key] = A2.contiguous()
                tensors[b_key] = B2.contiguous()
                manifest["items"].append({
                    "weight_key": wk,
                    "A_key": a_key,
                    "B_key": b_key,
                    "before": before,
                    "after": after,
                    "history": history,
                })

                del base, target, A, B, A2, B2
                gc.collect()
                torch.cuda.empty_cache()

    save_file(
        tensors,
        str(args.out / "adapter_model.safetensors"),
        metadata={
            "format": "pt",
            "refinement": "bf16_interval",
        },
    )
    shutil.copy2(args.adapter / "adapter_config.json", args.out / "adapter_config.json")

    with (args.out / "interval_refinement_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print()
    print("=== DONE ===")
    print(f"Adapter  : {args.out / 'adapter_model.safetensors'}")
    print(f"Config   : {args.out / 'adapter_config.json'}")
    print(f"Manifest : {args.out / 'interval_refinement_manifest.json'}")


if __name__ == "__main__":
    main()