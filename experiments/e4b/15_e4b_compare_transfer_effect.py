#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
import torch.nn.functional as F

def load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)

def check_alignment(*objs):
    n = len(objs[0]["cases"])
    for o in objs:
        if len(o["cases"]) != n:
            raise RuntimeError("case count mismatch")
    for i in range(n):
        ids = [o["cases"][i]["id"] for o in objs]
        if len(set(ids)) != 1:
            raise RuntimeError(f"case id mismatch at {i}: {ids}")
        pos = [tuple(o["cases"][i]["prefix_positions"]) for o in objs]
        if len(set(pos)) != 1:
            raise RuntimeError(f"prefix mismatch for {ids[0]}")
        shapes = [tuple(o["cases"][i]["logits"].shape) for o in objs]
        if len(set(shapes)) != 1:
            raise RuntimeError(f"logit shape mismatch for {ids[0]}: {shapes}")

def centered_effect(base_logits, tuned_logits):
    a = F.log_softmax(base_logits.float(), dim=-1)
    b = F.log_softmax(tuned_logits.float(), dim=-1)
    d = b - a
    return d - d.mean(dim=-1, keepdim=True)

def quantile(v, p):
    return float(torch.quantile(torch.tensor(v, dtype=torch.float64), p).item())

def stat(rows, key):
    v = [float(x[key]) for x in rows]
    return {
        "mean": sum(v)/len(v),
        "median": quantile(v, 0.5),
        "p05": quantile(v, 0.05),
        "p95": quantile(v, 0.95),
        "min": min(v),
        "max": max(v),
    }

def summary(rows):
    return {
        "state_count": len(rows),
        "effect_cosine": stat(rows, "effect_cosine"),
        "effect_norm_ratio": stat(rows, "effect_norm_ratio"),
        "relative_effect_residual": stat(rows, "relative_effect_residual"),
        "effect_sign_agreement": stat(rows, "effect_sign_agreement"),
        "source_aura_vs_target_transfer_argmax_agreement": (
            sum(bool(x["same_final_top1"]) for x in rows) / len(rows)
        ),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-aura", required=True, type=Path)
    ap.add_argument("--source-base", required=True, type=Path)
    ap.add_argument("--target-base", required=True, type=Path)
    ap.add_argument("--target-transfer", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--zero-eps", type=float, default=1e-7)
    args = ap.parse_args()

    sa, sb, tb, tx = map(load, [args.source_aura, args.source_base, args.target_base, args.target_transfer])
    check_alignment(sa, sb, tb, tx)

    rows, by_probe = [], {}
    for i in range(len(sa["cases"])):
        pid = sa["cases"][i]["id"]
        z_sa, z_sb = sa["cases"][i]["logits"], sb["cases"][i]["logits"]
        z_tb, z_tx = tb["cases"][i]["logits"], tx["cases"][i]["logits"]
        d_src = centered_effect(z_sb, z_sa)
        d_tgt = centered_effect(z_tb, z_tx)

        for j, prefix in enumerate(sa["cases"][i]["prefix_positions"]):
            a, b = d_src[j], d_tgt[j]
            na = float(torch.linalg.vector_norm(a).item())
            nb = float(torch.linalg.vector_norm(b).item())
            cos = 0.0 if na == 0 or nb == 0 else float(F.cosine_similarity(a[None,:], b[None,:]).item())
            norm_ratio = nb / max(na, 1e-30)
            residual = float(torch.linalg.vector_norm(b-a).item() / max(na, 1e-30))
            mask = (a.abs() > args.zero_eps) | (b.abs() > args.zero_eps)
            sign_agree = float(((a[mask] >= 0) == (b[mask] >= 0)).float().mean().item()) if bool(mask.any()) else 1.0
            source_top1 = int(z_sa[j].argmax().item())
            target_top1 = int(z_tx[j].argmax().item())
            row = {
                "probe_id": pid,
                "prefix_len": int(prefix),
                "effect_cosine": cos,
                "effect_norm_ratio": norm_ratio,
                "relative_effect_residual": residual,
                "effect_sign_agreement": sign_agree,
                "source_effect_norm": na,
                "target_effect_norm": nb,
                "source_aura_top1": source_top1,
                "target_transfer_top1": target_top1,
                "same_final_top1": source_top1 == target_top1,
            }
            rows.append(row)
            by_probe.setdefault(pid, []).append(row)

    sm = summary(rows)
    result = {
        "method": {
            "source_effect": "center(logP(source_aura)-logP(source_base))",
            "transfer_effect": "center(logP(target_transfer)-logP(target_base))",
            "vocabulary": "FULL",
            "forward": "Gemma4 text-only path for all four captures",
        },
        "summary": sm,
        "per_probe": {k: summary(v) for k, v in by_probe.items()},
        "states": rows,
    }
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n=== FULL-VOCAB TRANSFER EFFECT ===")
    print("states:", sm["state_count"])
    print("effect cosine mean/median:", f"{sm['effect_cosine']['mean']:.6f}", "/", f"{sm['effect_cosine']['median']:.6f}")
    print("effect norm ratio mean:", f"{sm['effect_norm_ratio']['mean']:.6f}")
    print("relative residual mean:", f"{sm['relative_effect_residual']['mean']:.6f}")
    print("sign agreement mean:", f"{sm['effect_sign_agreement']['mean']:.6f}")
    print("target final top1 == source Aura:", f"{sm['source_aura_vs_target_transfer_argmax_agreement']:.4%}")
    print("JSON:", args.out)

if __name__ == "__main__":
    main()