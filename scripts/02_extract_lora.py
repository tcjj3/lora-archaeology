#!/usr/bin/env python3
"""
02_extract_lora.py

Reconstruct a functionally equivalent LoRA adapter from:
    BASE checkpoint + MERGED checkpoint

Core model:
    W_merged ~= merge_bf16(W_base, scale * B @ A)

The original A/B factors are not identifiable, but an equivalent rank-r
factorization can be reconstructed.

Workflow:
  1) read tensor_diff_report.json from 01_diff_scan.py
  2) select changed 2-D floating tensors
  3) compute D = merged - base in FP32
  4) rank-r SVD initialization
  5) optionally refine A/B against the actual BF16 merge result
  6) save PEFT-style adapter_model.safetensors + adapter_config.json
  7) save extraction_manifest.json with per-tensor reconstruction metrics

This tool never needs to load the full model.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file


FLOAT_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_dtype(name: str):
    name = name.replace("torch.", "")
    table = {
        "float32": torch.float32,
        "float": torch.float32,
        "float16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if name not in table:
        raise ValueError(f"Unsupported adapter dtype: {name}")
    return table[name]


def selected_records(report, selection: str, include_re, exclude_re):
    out = []
    for r in report["records"]:
        if not r.get("changed", False):
            continue
        if r.get("ndim") != 2:
            continue
        if "float" not in str(r.get("dtype_base", "")) and "bfloat" not in str(r.get("dtype_base", "")):
            continue

        if selection == "likely" and not r.get("likely_lora_target", False):
            continue

        key = r["key"]
        if include_re and not include_re.search(key):
            continue
        if exclude_re and exclude_re.search(key):
            continue

        out.append(r)
    return out


def peft_keys_from_weight_key(weight_key: str) -> Tuple[str, str, str]:
    if not weight_key.endswith(".weight"):
        raise ValueError(f"Expected a .weight tensor, got: {weight_key}")
    module_path = weight_key[:-len(".weight")]
    a_key = f"base_model.model.{module_path}.lora_A.default.weight"
    b_key = f"base_model.model.{module_path}.lora_B.default.weight"
    return module_path, a_key, b_key


@torch.inference_mode()
def svd_factorize(
    d_cpu: torch.Tensor,
    rank: int,
    q: int,
    niter: int,
    device: str,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor, List[float], str]:
    """
    Find B, A such that scale * B @ A approximates d_cpu.

    Returns FP32 CPU B [out, r], A [r, in].
    """
    if scale <= 0:
        raise ValueError("Only positive LoRA scale is supported")

    q = max(rank, q)
    q = min(q, d_cpu.shape[0], d_cpu.shape[1])

    def run(dev):
        x = d_cpu.to(dev, non_blocking=True)
        u, s, v = torch.svd_lowrank(x, q=q, niter=niter)

        # Sort explicitly.
        order = torch.argsort(s, descending=True)
        s = s[order]
        u = u[:, order]
        v = v[:, order]

        r = min(rank, s.numel())
        u = u[:, :r].float()
        s = s[:r].float()
        v = v[:, :r].float()

        # scale * B @ A = U S V^T
        root = torch.sqrt(s / scale)
        b = u * root.unsqueeze(0)          # [out, r]
        a = root.unsqueeze(1) * v.T        # [r, in]

        sv = [float(z) for z in s.detach().cpu().tolist()]
        return b.cpu(), a.cpu(), sv

    if device.startswith("cuda") and torch.cuda.is_available():
        try:
            b, a, sv = run(device)
            torch.cuda.empty_cache()
            return b, a, sv, device
        except torch.cuda.OutOfMemoryError:
            print("    [WARN] CUDA OOM in SVD, retrying on CPU", file=sys.stderr)
            torch.cuda.empty_cache()
            gc.collect()

    b, a, sv = run("cpu")
    return b, a, sv, "cpu"


@torch.inference_mode()
def simulate_merge(
    base: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    scale: float,
    device: str,
) -> torch.Tensor:
    """
    Simulates the author's merge pattern:
        delta = scale * (B @ A)      # FP32 in their manual script
        W.add_(delta.to(W.dtype))    # W itself is BF16 in the final merge
    Returns CPU tensor in base dtype.
    """
    dev = device if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    base_d = base.to(dev)
    b_d = b.to(dev, dtype=torch.float32)
    a_d = a.to(dev, dtype=torch.float32)
    delta = scale * (b_d @ a_d)
    recon = (base_d + delta.to(base_d.dtype)).to(base_d.dtype)
    out = recon.cpu()
    del base_d, b_d, a_d, delta, recon
    if dev.startswith("cuda"):
        torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def compare_tensors(recon: torch.Tensor, target: torch.Tensor) -> dict:
    if recon.shape != target.shape:
        return {"shape_match": False}
    rf = recon.float()
    tf = target.float()
    d = rf - tf
    n = d.numel()
    exact = int(torch.count_nonzero(recon == target).item())
    fro_t = float(torch.linalg.vector_norm(tf.double()).item())
    fro_d = float(torch.linalg.vector_norm(d.double()).item())
    return {
        "shape_match": True,
        "exact_ratio": exact / max(1, n),
        "max_abs_error": float(d.abs().max().item()) if n else 0.0,
        "mean_abs_error": float(d.abs().double().mean().item()) if n else 0.0,
        "fro_error": fro_d,
        "relative_fro_error": fro_d / fro_t if fro_t > 0 else 0.0,
    }


def qat_refine(
    base_cpu: torch.Tensor,
    target_cpu: torch.Tensor,
    b_cpu: torch.Tensor,
    a_cpu: torch.Tensor,
    scale: float,
    device: str,
    steps: int,
    lr: float,
    log_every: int,
) -> Tuple[torch.Tensor, torch.Tensor, List[dict]]:
    """
    Optional BF16-aware refinement.

    PyTorch casts participate in autograd, which gives us a practical
    straight-through-like optimization path through dtype conversions.

    This is experimental. SVD-only remains the clean baseline.
    """
    if steps <= 0:
        return b_cpu, a_cpu, []

    if not (device.startswith("cuda") and torch.cuda.is_available()):
        raise RuntimeError("QAT refinement currently requires CUDA for practical speed")

    dev = torch.device(device)
    base = base_cpu.to(dev)
    target = target_cpu.to(dev)

    b = torch.nn.Parameter(b_cpu.to(dev, dtype=torch.float32))
    a = torch.nn.Parameter(a_cpu.to(dev, dtype=torch.float32))
    opt = torch.optim.Adam([b, a], lr=lr)

    history = []

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)

        delta = scale * (b @ a)

        # Mirror: delta.to(W.dtype); W.add_(...)
        delta_q = delta.to(base.dtype)
        recon = (base + delta_q).to(base.dtype)

        # Compare in FP32 for stable gradients.
        loss = torch.mean((recon.float() - target.float()) ** 2)
        loss.backward()
        opt.step()

        if step == 1 or step % log_every == 0 or step == steps:
            with torch.no_grad():
                exact = float((recon == target).float().mean().item())
                mae = float((recon.float() - target.float()).abs().mean().item())
                item = {
                    "step": step,
                    "loss": float(loss.item()),
                    "exact_ratio": exact,
                    "mae": mae,
                }
                history.append(item)
                print(
                    f"      QAT step {step:4d}/{steps}: "
                    f"loss={item['loss']:.3e} exact={exact:.6f} mae={mae:.3e}"
                )

        del delta, delta_q, recon, loss

    bout = b.detach().cpu()
    aout = a.detach().cpu()
    del base, target, b, a, opt
    torch.cuda.empty_cache()
    gc.collect()
    return bout, aout, history


def main():
    ap = argparse.ArgumentParser(description="Recover an equivalent LoRA from Base + Merged.")
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--merged", required=True, type=Path)
    ap.add_argument("--scan", required=True, type=Path, help="tensor_diff_report.json from 01_diff_scan.py")
    ap.add_argument("--out", type=Path, default=Path("recovered_lora"))

    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--svd-q", type=int, default=48)
    ap.add_argument("--svd-niter", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument(
        "--selection",
        choices=["changed2d", "likely"],
        default="changed2d",
        help="changed2d is safer for blind recovery; 'likely' trusts the scan heuristic.",
    )
    ap.add_argument("--include-regex", default=None)
    ap.add_argument(
        "--exclude-regex",
        default=None,
        help="Optional regex to exclude tensors, e.g. 'vision|embed|lm_head'",
    )

    ap.add_argument(
        "--adapter-dtype",
        default="float32",
        choices=["float32", "float16", "bfloat16"],
        help="Use float32 for the first scientific reconstruction.",
    )

    ap.add_argument("--qat-steps", type=int, default=0, help="Experimental BF16-aware refinement steps")
    ap.add_argument("--qat-lr", type=float, default=1e-3)
    ap.add_argument("--qat-log-every", type=int, default=10)

    ap.add_argument(
        "--base-model-name",
        default="unknown",
        help="Written into adapter_config.json metadata only",
    )
    ap.add_argument("--max-tensors", type=int, default=0, help="Smoke-test limit; 0 = all")

    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    scale = args.alpha / args.rank
    if scale <= 0:
        raise ValueError("alpha/rank must be positive")

    report = read_json(args.scan)
    include_re = re.compile(args.include_regex) if args.include_regex else None
    exclude_re = re.compile(args.exclude_regex) if args.exclude_regex else None
    records = selected_records(report, args.selection, include_re, exclude_re)

    if args.max_tensors:
        records = records[:args.max_tensors]

    if not records:
        raise RuntimeError("No tensors selected. Check --selection/include/exclude filters.")

    print("=== LoRA Extraction ===")
    print(f"BASE      : {args.base.resolve()}")
    print(f"MERGED    : {args.merged.resolve()}")
    print(f"SCAN      : {args.scan.resolve()}")
    print(f"OUT       : {args.out.resolve()}")
    print(f"rank      : {args.rank}")
    print(f"alpha     : {args.alpha}")
    print(f"scale     : {scale}")
    print(f"selection : {args.selection}")
    print(f"tensors   : {len(records)}")
    print(f"device    : {args.device}")
    print(f"QAT       : {args.qat_steps} steps")
    print()

    # Group by shard-pair so we do not repeatedly reopen the same huge files.
    groups = defaultdict(list)
    for r in records:
        groups[(r["base_file"], r["merged_file"])].append(r)

    adapter_tensors: Dict[str, torch.Tensor] = {}
    manifest_items = []
    t0 = time.time()
    done = 0

    for (base_file, merged_file), rs in sorted(groups.items()):
        bpath = args.base / base_file
        mpath = args.merged / merged_file
        print(f"[SHARDS] {base_file} <-> {merged_file} ({len(rs)} selected)")

        with safe_open(str(bpath), framework="pt", device="cpu") as bf, \
             safe_open(str(mpath), framework="pt", device="cpu") as mf:

            for r in rs:
                done += 1
                key = r["key"]
                ts = time.time()
                print(f"[{done}/{len(records)}] {key}")

                base = bf.get_tensor(key)
                merged = mf.get_tensor(key)

                if base.shape != merged.shape or base.ndim != 2:
                    print("    SKIP: incompatible shape/ndim")
                    continue
                if base.dtype not in FLOAT_DTYPES or merged.dtype not in FLOAT_DTYPES:
                    print("    SKIP: non-floating")
                    continue

                d = merged.float() - base.float()

                bfac, afac, sv, svd_device = svd_factorize(
                    d_cpu=d,
                    rank=args.rank,
                    q=args.svd_q,
                    niter=args.svd_niter,
                    device=args.device,
                    scale=scale,
                )

                # Baseline roundtrip using FP32 recovered factors.
                recon0 = simulate_merge(base, bfac, afac, scale, args.device)
                metrics0 = compare_tensors(recon0, merged)
                print(
                    f"    SVD roundtrip: exact={metrics0.get('exact_ratio', 0):.6f} "
                    f"relF={metrics0.get('relative_fro_error', float('nan')):.3e} "
                    f"max={metrics0.get('max_abs_error', float('nan')):.3e}"
                )

                qat_history = []
                if args.qat_steps > 0:
                    bfac, afac, qat_history = qat_refine(
                        base_cpu=base,
                        target_cpu=merged,
                        b_cpu=bfac,
                        a_cpu=afac,
                        scale=scale,
                        device=args.device,
                        steps=args.qat_steps,
                        lr=args.qat_lr,
                        log_every=args.qat_log_every,
                    )

                recon1 = simulate_merge(base, bfac, afac, scale, args.device)
                metrics1 = compare_tensors(recon1, merged)
                if args.qat_steps > 0:
                    print(
                        f"    QAT roundtrip: exact={metrics1.get('exact_ratio', 0):.6f} "
                        f"relF={metrics1.get('relative_fro_error', float('nan')):.3e} "
                        f"max={metrics1.get('max_abs_error', float('nan')):.3e}"
                    )

                module_path, a_key, b_key = peft_keys_from_weight_key(key)
                save_dtype = parse_dtype(args.adapter_dtype)
                adapter_tensors[a_key] = afac.to(save_dtype).contiguous()
                adapter_tensors[b_key] = bfac.to(save_dtype).contiguous()

                manifest_items.append({
                    "weight_key": key,
                    "module_path": module_path,
                    "shape": list(base.shape),
                    "base_dtype": str(base.dtype),
                    "merged_dtype": str(merged.dtype),
                    "rank": args.rank,
                    "alpha": args.alpha,
                    "scale": scale,
                    "svd_device": svd_device,
                    "singular_values_rank": sv,
                    "scan_rank_energy_ratio": r.get("rank_energy_ratio"),
                    "scan_observed_change_ratio": r.get("observed_change_ratio"),
                    "svd_roundtrip": metrics0,
                    "final_roundtrip": metrics1,
                    "qat_history": qat_history,
                    "elapsed_sec": time.time() - ts,
                    "adapter_A_key": a_key,
                    "adapter_B_key": b_key,
                })

                del base, merged, d, bfac, afac, recon0, recon1
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    adapter_path = args.out / "adapter_model.safetensors"
    save_file(adapter_tensors, str(adapter_path), metadata={
        "format": "pt",
        "recovered_from": "base_plus_merged",
        "method": "rank_svd_plus_optional_bf16_aware_refinement",
    })

    adapter_cfg = {
        "base_model_name_or_path": args.base_model_name,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": args.alpha,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": args.rank,
        "revision": None,
        "target_modules": "all-linear",
        "task_type": "CAUSAL_LM",
        "use_rslora": False,
    }
    with (args.out / "adapter_config.json").open("w", encoding="utf-8") as f:
        json.dump(adapter_cfg, f, indent=2)

    manifest = {
        "base": str(args.base.resolve()),
        "merged": str(args.merged.resolve()),
        "scan": str(args.scan.resolve()),
        "method": "blind_lora_recovery",
        "rank": args.rank,
        "alpha": args.alpha,
        "scale": scale,
        "adapter_dtype": args.adapter_dtype,
        "selection": args.selection,
        "include_regex": args.include_regex,
        "exclude_regex": args.exclude_regex,
        "qat_steps": args.qat_steps,
        "tensor_count": len(manifest_items),
        "elapsed_sec": time.time() - t0,
        "items": manifest_items,
    }
    with (args.out / "extraction_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print()
    print("=== DONE ===")
    print(f"Recovered tensors : {len(manifest_items)} modules / {len(adapter_tensors)} LoRA tensors")
    print(f"Adapter           : {adapter_path}")
    print(f"Config            : {args.out / 'adapter_config.json'}")
    print(f"Manifest          : {args.out / 'extraction_manifest.json'}")
    print()
    print("Important:")
    print("  The recovered A/B are an equivalent factorization, not the original deleted A/B.")
    print("  Judge success by roundtrip merge fidelity and later logits/behavior fidelity.")


if __name__ == "__main__":
    main()