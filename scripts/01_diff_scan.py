#!/usr/bin/env python3
"""
01_diff_scan.py

Blind LoRA archaeology scanner.

Given:
  - BASE checkpoint directory
  - MERGED checkpoint directory

This script:
  1) discovers safetensors shards from model.safetensors.index.json or *.safetensors
  2) compares common tensors one-by-one without loading the full model
  3) records exact equality / diff statistics for all numeric tensors
  4) for changed 2-D floating tensors, estimates the top singular values
  5) reports rank-r energy concentration (default r=32)

It does NOT reconstruct a LoRA yet.
The goal is to determine whether MERGED - BASE contains a clean low-rank signature.

Designed for large sharded checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from safetensors import safe_open


FLOAT_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}


@dataclass
class TensorRecord:
    key: str
    base_file: str
    merged_file: str
    shape: List[int]
    ndim: int
    dtype_base: str
    dtype_merged: str
    numel: int

    # Exact / scalar difference stats
    exact_equal: Optional[bool] = None
    exact_equal_ratio: Optional[float] = None
    changed_elements: Optional[int] = None
    observed_change_ratio: Optional[float] = None
    max_abs_diff: Optional[float] = None
    mean_abs_diff: Optional[float] = None
    fro_diff: Optional[float] = None
    fro_base: Optional[float] = None
    relative_fro_diff: Optional[float] = None

    # Low-rank diagnostics
    svd_attempted: bool = False
    svd_device: Optional[str] = None
    top_singular_values: Optional[List[float]] = None
    rank_energy_ratio: Optional[float] = None
    residual_ratio_after_rank: Optional[float] = None
    sigma_r: Optional[float] = None
    sigma_r_plus_1: Optional[float] = None
    spectral_cliff_ratio: Optional[float] = None

    # Classification
    changed: Optional[bool] = None
    likely_lora_target: Optional[bool] = None
    note: str = ""


def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)


def read_weight_map(model_dir: Path) -> Dict[str, str]:
    """
    Returns {tensor_key: safetensors_filename}.
    Supports:
      - model.safetensors.index.json
      - any *.safetensors.index.json
      - single / multiple safetensors without index by inspecting keys
    """
    model_dir = model_dir.resolve()

    preferred = model_dir / "model.safetensors.index.json"
    index_files = [preferred] if preferred.exists() else sorted(model_dir.glob("*.safetensors.index.json"))

    if index_files:
        idx_path = index_files[0]
        with idx_path.open("r", encoding="utf-8") as f:
            idx = json.load(f)
        weight_map = idx.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(f"{idx_path} has no valid weight_map")
        return {k: str(v) for k, v in weight_map.items()}

    safes = sorted(model_dir.glob("*.safetensors"))
    if not safes:
        raise FileNotFoundError(f"No safetensors files found in {model_dir}")

    out: Dict[str, str] = {}
    for sf in safes:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in out:
                    raise ValueError(f"Duplicate tensor key {key} in {sf} and {out[key]}")
                out[key] = sf.name
    return out


def group_keys_by_file_pair(
    keys: Iterable[str],
    base_map: Dict[str, str],
    merged_map: Dict[str, str],
) -> Dict[Tuple[str, str], List[str]]:
    groups: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for key in keys:
        groups[(base_map[key], merged_map[key])].append(key)
    return groups


def is_numeric_tensor(t: torch.Tensor) -> bool:
    return t.dtype in FLOAT_DTYPES or t.dtype in {
        torch.int8, torch.int16, torch.int32, torch.int64,
        torch.uint8, torch.bool
    }


def exact_equal_ratio_chunked(a: torch.Tensor, b: torch.Tensor, chunk_elems: int = 8_000_000) -> Tuple[int, float]:
    """
    Avoids allocating one giant boolean tensor for huge matrices.
    """
    if a.shape != b.shape:
        return 0, 0.0
    af = a.reshape(-1)
    bf = b.reshape(-1)
    equal_count = 0
    n = af.numel()
    for i in range(0, n, chunk_elems):
        aa = af[i:i + chunk_elems]
        bb = bf[i:i + chunk_elems]
        equal_count += int(torch.count_nonzero(aa == bb).item())
    return equal_count, equal_count / max(1, n)


@torch.inference_mode()
def compute_diff_stats(
    base: torch.Tensor,
    merged: torch.Tensor,
    chunk_rows: int = 2048,
) -> dict:
    """
    Computes exact equality and FP32 difference statistics.
    For 2-D tensors, works row-by-row to keep peak RAM reasonable.
    For other tensors, uses flattened chunks.
    """
    if base.shape != merged.shape:
        raise ValueError("shape mismatch")

    numel = base.numel()
    equal_count, equal_ratio = exact_equal_ratio_chunked(base, merged)

    # Non-floating tensors: exact comparison only.
    if base.dtype not in FLOAT_DTYPES or merged.dtype not in FLOAT_DTYPES:
        return {
            "exact_equal": equal_count == numel,
            "exact_equal_ratio": equal_ratio,
            "changed_elements": numel - equal_count,
            "observed_change_ratio": 1.0 - equal_ratio,
            "max_abs_diff": None,
            "mean_abs_diff": None,
            "fro_diff": None,
            "fro_base": None,
            "relative_fro_diff": None,
        }

    sum_abs = 0.0
    sum_sq = 0.0
    sum_base_sq = 0.0
    max_abs = 0.0

    if base.ndim == 2:
        rows = base.shape[0]
        for r0 in range(0, rows, chunk_rows):
            r1 = min(rows, r0 + chunk_rows)
            bb = base[r0:r1].float()
            mm = merged[r0:r1].float()
            dd = mm - bb

            absd = dd.abs()
            max_abs = max(max_abs, float(absd.max().item()) if absd.numel() else 0.0)
            sum_abs += float(absd.sum(dtype=torch.float64).item())
            sum_sq += float((dd.double() * dd.double()).sum().item())
            sum_base_sq += float((bb.double() * bb.double()).sum().item())

            del bb, mm, dd, absd
    else:
        af = base.reshape(-1)
        mf = merged.reshape(-1)
        chunk_elems = 8_000_000
        for i in range(0, numel, chunk_elems):
            bb = af[i:i + chunk_elems].float()
            mm = mf[i:i + chunk_elems].float()
            dd = mm - bb
            absd = dd.abs()

            max_abs = max(max_abs, float(absd.max().item()) if absd.numel() else 0.0)
            sum_abs += float(absd.sum(dtype=torch.float64).item())
            sum_sq += float((dd.double() * dd.double()).sum().item())
            sum_base_sq += float((bb.double() * bb.double()).sum().item())

            del bb, mm, dd, absd

    fro_diff = math.sqrt(sum_sq)
    fro_base = math.sqrt(sum_base_sq)
    rel = fro_diff / fro_base if fro_base > 0 else (0.0 if fro_diff == 0 else float("inf"))

    return {
        "exact_equal": equal_count == numel,
        "exact_equal_ratio": equal_ratio,
        "changed_elements": numel - equal_count,
        "observed_change_ratio": 1.0 - equal_ratio,
        "max_abs_diff": max_abs,
        "mean_abs_diff": sum_abs / max(1, numel),
        "fro_diff": fro_diff,
        "fro_base": fro_base,
        "relative_fro_diff": rel,
    }


@torch.inference_mode()
def build_diff_matrix(base: torch.Tensor, merged: torch.Tensor) -> torch.Tensor:
    """
    Materializes one FP32 delta matrix: merged - base.
    This is intentionally only called for changed 2-D float tensors.
    """
    return merged.float() - base.float()


@torch.inference_mode()
def top_singular_values(
    d: torch.Tensor,
    q: int,
    niter: int,
    device: str,
) -> Tuple[List[float], str]:
    """
    Uses torch.svd_lowrank to estimate the leading singular values.
    Falls back to CPU if CUDA OOMs.

    q must be <= min(m, n).
    """
    q = min(q, d.shape[0], d.shape[1])
    if q <= 0:
        return [], "none"

    def _run(x: torch.Tensor, dev: str):
        x = x.to(dev, non_blocking=True)
        # center=False is what we want: raw matrix low-rank approximation.
        _u, s, _v = torch.svd_lowrank(x, q=q, niter=niter)
        vals = [float(v) for v in s.detach().float().cpu().tolist()]
        del _u, s, _v, x
        return vals

    if device.startswith("cuda") and torch.cuda.is_available():
        try:
            vals = _run(d, device)
            torch.cuda.empty_cache()
            return vals, device
        except torch.cuda.OutOfMemoryError:
            eprint("    [WARN] CUDA OOM during svd_lowrank; falling back to CPU")
            torch.cuda.empty_cache()
            gc.collect()

    vals = _run(d, "cpu")
    return vals, "cpu"


def decide_lora_candidate(
    rec: TensorRecord,
    rank: int,
    min_energy: float,
    min_relative_change: float,
) -> bool:
    """
    Conservative heuristic only.
    Final target selection should use the report, not blindly trust this boolean.
    """
    if not rec.changed or rec.ndim != 2:
        return False
    if rec.rank_energy_ratio is None:
        return False
    if rec.relative_fro_diff is not None and rec.relative_fro_diff < min_relative_change:
        return False
    return rec.rank_energy_ratio >= min_energy


def save_json(path: Path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def save_csv(path: Path, records: List[TensorRecord]):
    fields = [
        "key", "base_file", "merged_file", "shape", "ndim",
        "dtype_base", "dtype_merged", "numel",
        "exact_equal", "exact_equal_ratio", "changed_elements", "observed_change_ratio",
        "max_abs_diff", "mean_abs_diff", "fro_diff", "fro_base",
        "relative_fro_diff",
        "svd_attempted", "svd_device",
        "rank_energy_ratio", "residual_ratio_after_rank",
        "sigma_r", "sigma_r_plus_1", "spectral_cliff_ratio",
        "likely_lora_target", "note",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rec in records:
            d = asdict(rec)
            d["shape"] = "x".join(str(x) for x in rec.shape)
            d.pop("top_singular_values", None)
            w.writerow({k: d.get(k) for k in fields})


def summarize(records: List[TensorRecord], missing_base: List[str], missing_merged: List[str], rank: int) -> dict:
    changed = [r for r in records if r.changed]
    unchanged = [r for r in records if r.changed is False]
    changed_2d = [r for r in changed if r.ndim == 2]
    candidates = [r for r in records if r.likely_lora_target]

    by_prefix = defaultdict(lambda: {"total": 0, "changed": 0, "candidate": 0})
    for r in records:
        prefix = r.key.split(".")[0] if "." in r.key else r.key
        by_prefix[prefix]["total"] += 1
        if r.changed:
            by_prefix[prefix]["changed"] += 1
        if r.likely_lora_target:
            by_prefix[prefix]["candidate"] += 1

    best = sorted(
        [r for r in changed_2d if r.rank_energy_ratio is not None],
        key=lambda x: x.rank_energy_ratio,
        reverse=True
    )[:50]

    return {
        "tensor_count_common": len(records),
        "tensor_count_changed": len(changed),
        "tensor_count_unchanged": len(unchanged),
        "changed_2d_count": len(changed_2d),
        "likely_lora_target_count": len(candidates),
        "missing_from_base_count": len(missing_base),
        "missing_from_merged_count": len(missing_merged),
        "missing_from_base": missing_base,
        "missing_from_merged": missing_merged,
        "rank": rank,
        "by_top_level_prefix": dict(by_prefix),
        "top_rank_energy_tensors": [
            {
                "key": r.key,
                "shape": r.shape,
                "rank_energy_ratio": r.rank_energy_ratio,
                "residual_ratio_after_rank": r.residual_ratio_after_rank,
                "spectral_cliff_ratio": r.spectral_cliff_ratio,
                "relative_fro_diff": r.relative_fro_diff,
            }
            for r in best
        ],
    }


def main():
    ap = argparse.ArgumentParser(
        description="Scan BASE vs MERGED safetensors for a low-rank LoRA signature."
    )
    ap.add_argument("--base", required=True, type=Path, help="Base HF checkpoint directory")
    ap.add_argument("--merged", required=True, type=Path, help="Merged HF checkpoint directory")
    ap.add_argument("--out", type=Path, default=Path("diff_scan_out"), help="Output directory")

    ap.add_argument("--rank", type=int, default=32, help="Expected LoRA rank")
    ap.add_argument(
        "--svd-q",
        type=int,
        default=48,
        help="Number of leading singular values to estimate; should be > rank",
    )
    ap.add_argument("--svd-niter", type=int, default=2, help="Power iterations for torch.svd_lowrank")
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="SVD device, e.g. cuda, cuda:0, cpu",
    )

    ap.add_argument(
        "--svd-min-numel",
        type=int,
        default=4096,
        help="Skip SVD for tiny matrices below this many elements",
    )
    ap.add_argument(
        "--min-energy",
        type=float,
        default=0.50,
        help=(
            "Heuristic only: minimum observed top-r energy ratio for the optional "
            "'likely_lora_target' flag. BF16 merging can make a true rank-r LoRA "
            "look much higher-rank, so this is NOT a proof threshold."
        ),
    )
    ap.add_argument(
        "--no-svd",
        action="store_true",
        help="Fast pre-scan: compute exact/difference statistics only; skip all SVD work.",
    )
    ap.add_argument(
        "--min-relative-change",
        type=float,
        default=1e-8,
        help="Heuristic: ignore numerically tiny changes",
    )
    ap.add_argument(
        "--checkpoint-every",
        type=int,
        default=10,
        help="Write partial JSON every N processed tensors",
    )
    ap.add_argument(
        "--only-key-contains",
        default=None,
        help="Optional substring filter for quick tests, e.g. 'language_model.layers.0'",
    )
    ap.add_argument(
        "--max-tensors",
        type=int,
        default=0,
        help="Optional limit for smoke tests; 0 = all",
    )

    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("=== Blind LoRA Diff Scan ===")
    print(f"BASE   : {args.base.resolve()}")
    print(f"MERGED : {args.merged.resolve()}")
    print(f"OUT    : {args.out.resolve()}")
    print(f"rank   : {args.rank}")
    print(f"svd-q  : {args.svd_q}")
    print(f"device : {args.device}")
    print(f"SVD    : {'OFF (pre-scan)' if args.no_svd else 'ON'}")
    print()

    base_map = read_weight_map(args.base)
    merged_map = read_weight_map(args.merged)

    base_keys = set(base_map)
    merged_keys = set(merged_map)

    common = sorted(base_keys & merged_keys)
    missing_base = sorted(merged_keys - base_keys)
    missing_merged = sorted(base_keys - merged_keys)

    if args.only_key_contains:
        common = [k for k in common if args.only_key_contains in k]

    if args.max_tensors > 0:
        common = common[:args.max_tensors]

    print(f"Base tensors   : {len(base_keys)}")
    print(f"Merged tensors : {len(merged_keys)}")
    print(f"Common         : {len(common)}")
    print(f"Only in merged : {len(missing_base)}")
    print(f"Only in base   : {len(missing_merged)}")
    print()

    groups = group_keys_by_file_pair(common, base_map, merged_map)
    records: List[TensorRecord] = []
    total = len(common)
    processed = 0
    t0 = time.time()

    for (base_file, merged_file), keys in sorted(groups.items()):
        bpath = args.base / base_file
        mpath = args.merged / merged_file

        print(f"[SHARDS] {base_file}  <->  {merged_file}  ({len(keys)} tensors)")

        with safe_open(str(bpath), framework="pt", device="cpu") as bf, \
             safe_open(str(mpath), framework="pt", device="cpu") as mf:

            for key in keys:
                processed += 1
                start = time.time()

                try:
                    b = bf.get_tensor(key)
                    m = mf.get_tensor(key)
                except Exception as exc:
                    rec = TensorRecord(
                        key=key,
                        base_file=base_file,
                        merged_file=merged_file,
                        shape=[],
                        ndim=-1,
                        dtype_base="?",
                        dtype_merged="?",
                        numel=0,
                        note=f"read_error: {exc}",
                    )
                    records.append(rec)
                    print(f"[{processed}/{total}] ERROR {key}: {exc}")
                    continue

                rec = TensorRecord(
                    key=key,
                    base_file=base_file,
                    merged_file=merged_file,
                    shape=list(b.shape),
                    ndim=b.ndim,
                    dtype_base=str(b.dtype),
                    dtype_merged=str(m.dtype),
                    numel=b.numel(),
                )

                if b.shape != m.shape:
                    rec.changed = True
                    rec.note = f"shape mismatch: base={tuple(b.shape)} merged={tuple(m.shape)}"
                    records.append(rec)
                    print(f"[{processed}/{total}] SHAPE-MISMATCH {key}")
                    del b, m
                    continue

                if not is_numeric_tensor(b) or not is_numeric_tensor(m):
                    rec.note = "unsupported non-numeric dtype"
                    records.append(rec)
                    print(f"[{processed}/{total}] SKIP-DTYPE {key}")
                    del b, m
                    continue

                try:
                    stats = compute_diff_stats(b, m)
                    for k, v in stats.items():
                        setattr(rec, k, v)

                    rec.changed = not bool(rec.exact_equal)

                    if (
                        not args.no_svd
                        and rec.changed
                        and b.ndim == 2
                        and b.dtype in FLOAT_DTYPES
                        and m.dtype in FLOAT_DTYPES
                        and b.numel() >= args.svd_min_numel
                    ):
                        rec.svd_attempted = True
                        d = build_diff_matrix(b, m)

                        # Exact Frobenius norm from the actual delta is already known.
                        total_energy = (rec.fro_diff or 0.0) ** 2

                        if total_energy > 0:
                            svals, used_dev = top_singular_values(
                                d,
                                q=max(args.svd_q, args.rank + 1),
                                niter=args.svd_niter,
                                device=args.device,
                            )
                            rec.svd_device = used_dev
                            rec.top_singular_values = svals

                            r_eff = min(args.rank, len(svals))
                            captured = sum(x * x for x in svals[:r_eff])
                            rec.rank_energy_ratio = min(1.0, captured / total_energy) if total_energy > 0 else 1.0
                            rec.residual_ratio_after_rank = math.sqrt(max(0.0, 1.0 - rec.rank_energy_ratio))

                            if len(svals) >= args.rank:
                                rec.sigma_r = svals[args.rank - 1]
                            if len(svals) >= args.rank + 1:
                                rec.sigma_r_plus_1 = svals[args.rank]
                                if rec.sigma_r_plus_1 > 0:
                                    rec.spectral_cliff_ratio = rec.sigma_r / rec.sigma_r_plus_1
                                elif rec.sigma_r and rec.sigma_r > 0:
                                    rec.spectral_cliff_ratio = float("inf")

                        del d

                    rec.likely_lora_target = decide_lora_candidate(
                        rec,
                        rank=args.rank,
                        min_energy=args.min_energy,
                        min_relative_change=args.min_relative_change,
                    )

                except Exception as exc:
                    rec.note = f"analysis_error: {type(exc).__name__}: {exc}"

                records.append(rec)

                elapsed = time.time() - start
                status = "UNCHANGED"
                if rec.changed:
                    status = "CHANGED"
                    if rec.likely_lora_target:
                        status = "LORA?"
                energy = (
                    f"E{args.rank}={rec.rank_energy_ratio:.6f}"
                    if rec.rank_energy_ratio is not None
                    else ""
                )
                cliff = (
                    f"cliff={rec.spectral_cliff_ratio:.2f}"
                    if rec.spectral_cliff_ratio is not None and math.isfinite(rec.spectral_cliff_ratio)
                    else ("cliff=inf" if rec.spectral_cliff_ratio == float("inf") else "")
                )
                rel = (
                    f"rel={rec.relative_fro_diff:.3e}"
                    if rec.relative_fro_diff is not None
                    else ""
                )
                print(
                    f"[{processed}/{total}] {status:9s} "
                    f"{key} shape={tuple(rec.shape)} {rel} {energy} {cliff} "
                    f"({elapsed:.1f}s)"
                )

                del b, m
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if args.checkpoint_every > 0 and processed % args.checkpoint_every == 0:
                    partial = {
                        "config": vars(args) | {
                            "base": str(args.base),
                            "merged": str(args.merged),
                            "out": str(args.out),
                        },
                        "progress": {"processed": processed, "total": total},
                        "records": [asdict(r) for r in records],
                    }
                    save_json(args.out / "tensor_diff_report.partial.json", partial)

    summary = summarize(records, missing_base, missing_merged, args.rank)

    payload = {
        "config": vars(args) | {
            "base": str(args.base),
            "merged": str(args.merged),
            "out": str(args.out),
        },
        "summary": summary,
        "records": [asdict(r) for r in records],
    }

    save_json(args.out / "tensor_diff_report.json", payload)
    save_csv(args.out / "tensor_diff_report.csv", records)

    # Human-readable candidate list
    candidates = sorted(
        [r for r in records if r.likely_lora_target],
        key=lambda r: (
            -(r.rank_energy_ratio or 0.0),
            -(r.relative_fro_diff or 0.0),
            r.key,
        ),
    )

    with (args.out / "likely_lora_targets.txt").open("w", encoding="utf-8") as f:
        for r in candidates:
            f.write(
                f"{r.key}\tshape={tuple(r.shape)}"
                f"\tE{args.rank}={r.rank_energy_ratio}"
                f"\tresidual={r.residual_ratio_after_rank}"
                f"\tcliff={r.spectral_cliff_ratio}"
                f"\trel={r.relative_fro_diff}\n"
            )

    elapsed_total = time.time() - t0

    print()
    print("=== DONE ===")
    print(f"Processed                 : {len(records)}")
    print(f"Changed tensors           : {summary['tensor_count_changed']}")
    print(f"Unchanged tensors         : {summary['tensor_count_unchanged']}")
    print(f"Changed 2-D tensors       : {summary['changed_2d_count']}")
    print(f"Likely LoRA targets       : {summary['likely_lora_target_count']}")
    print(f"Only in merged            : {summary['missing_from_base_count']}")
    print(f"Only in base              : {summary['missing_from_merged_count']}")
    print(f"Elapsed                   : {elapsed_total / 60:.1f} min")
    print()
    print(f"JSON : {args.out / 'tensor_diff_report.json'}")
    print(f"CSV  : {args.out / 'tensor_diff_report.csv'}")
    print(f"List : {args.out / 'likely_lora_targets.txt'}")
    print()
    print("Interpretation:")
    print(f"  - E{args.rank} is evidence, NOT a hard LoRA test: BF16 merge rounding can")
    print("    turn an exactly rank-r update into an apparently high-rank observed delta.")
    print(f"  - A large sigma_{args.rank}/sigma_{args.rank+1} cliff is strong positive evidence when present,")
    print("    but the absence of a cliff does not by itself rule out a LoRA target.")
    print("  - observed_change_ratio is useful: it shows how much of the BF16 tensor actually moved.")
    print("  - Frozen modules should be bit-identical if the base checkpoint lineage matches.")
    print("  - Do NOT reconstruct yet if many supposedly frozen tensors changed.")


if __name__ == "__main__":
    main()