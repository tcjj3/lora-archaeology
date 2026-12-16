#!/usr/bin/env python3
"""
13_e4b_transfer_effect_probe.py

Full-vocabulary teacher-forced transfer test.

Source effect:
    d_src = center(logP(Source Aura) - logP(Source Base))

Transfer effect:
    d_tgt = center(logP(Target+AuraTransfer) - logP(Target Base))

All four distributions are evaluated on the SAME token contexts.
The Source Aura logits come from the existing .reference.pt cache.
No top-N intersection approximation is used: metrics use the full vocabulary.
"""

from __future__ import annotations
import argparse, gc, json, math
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F
from transformers import Gemma4ForConditionalGeneration


def model_input_device(model):
    emb = model.get_input_embeddings()
    if emb is not None and hasattr(emb, "weight") and emb.weight.device.type != "meta":
        return emb.weight.device
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path: str):
    print("Loading:", path)
    m = Gemma4ForConditionalGeneration.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    m.eval()
    return m


def free_model(m):
    del m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.inference_mode()
def selected_logits(model, full_ids: torch.Tensor, indices: List[int]) -> torch.Tensor:
    dev = model_input_device(model)
    ids = full_ids.to(dev)
    attn = torch.ones_like(ids, dtype=torch.long, device=dev)
    out = model(
        input_ids=ids,
        attention_mask=attn,
        use_cache=False,
        return_dict=True,
    )
    return out.logits[0, indices, :].float().cpu()


def eval_all(model, cases, label):
    out = []
    print(f"\n=== {label} ===")
    for i, c in enumerate(cases, 1):
        z = selected_logits(model, c["full_ids"], c["logit_indices"])
        out.append(z)
        print(f"[{i}/{len(cases)}] {c['id']} states={z.shape[0]}")
    return out


def centered_logprob_effect(a_logits, b_logits):
    # effect of B relative to A
    a = F.log_softmax(a_logits.float(), dim=-1)
    b = F.log_softmax(b_logits.float(), dim=-1)
    d = b - a
    return d - d.mean(dim=-1, keepdim=True)


def q(v, p):
    t = torch.tensor(v, dtype=torch.float64)
    return float(torch.quantile(t, p).item())


def summarize(rows):
    def stats(k):
        v = [float(r[k]) for r in rows]
        return {
            "mean": sum(v)/len(v),
            "median": q(v, 0.5),
            "p05": q(v, 0.05),
            "p95": q(v, 0.95),
            "min": min(v),
            "max": max(v),
        }
    return {
        "state_count": len(rows),
        "effect_cosine": stats("effect_cosine"),
        "effect_norm_ratio": stats("effect_norm_ratio"),
        "relative_effect_residual": stats("relative_effect_residual"),
        "effect_sign_agreement": stats("effect_sign_agreement"),
        "final_argmax_same_as_source_aura": sum(
            bool(r["final_argmax_same_as_source_aura"]) for r in rows
        ) / len(rows),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-base", required=True)
    ap.add_argument("--target-base", required=True)
    ap.add_argument("--target-transfer", required=True)
    ap.add_argument("--reference-cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--zero-eps", type=float, default=1e-7)
    args = ap.parse_args()

    print("torch:", torch.__version__)
    print("cuda:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    print("gpu:", torch.cuda.get_device_name(0))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)

    cases = torch.load(args.reference_cache, map_location="cpu", weights_only=False)
    aura_logits = [c["reference_logits"].float() for c in cases]

    src = load_model(args.source_base)
    src_base_logits = eval_all(src, cases, "SOURCE BASE")
    free_model(src)

    tgt = load_model(args.target_base)
    tgt_base_logits = eval_all(tgt, cases, "TARGET BASE")
    free_model(tgt)

    tr = load_model(args.target_transfer)
    tgt_transfer_logits = eval_all(tr, cases, "TARGET + TRANSFER")
    free_model(tr)

    rows = []
    by_probe = {}

    for ci, c in enumerate(cases):
        d_src = centered_logprob_effect(src_base_logits[ci], aura_logits[ci])
        d_tgt = centered_logprob_effect(tgt_base_logits[ci], tgt_transfer_logits[ci])

        for j, prefix in enumerate(c["prefix_positions"]):
            a = d_src[j]
            b = d_tgt[j]

            na = float(torch.linalg.vector_norm(a).item())
            nb = float(torch.linalg.vector_norm(b).item())

            if na == 0 or nb == 0:
                cos = 0.0
            else:
                cos = float(F.cosine_similarity(a[None, :], b[None, :]).item())

            residual = float(
                torch.linalg.vector_norm(b-a).item() / max(na, 1e-30)
            )
            norm_ratio = nb / max(na, 1e-30)

            mask = (a.abs() > args.zero_eps) | (b.abs() > args.zero_eps)
            if bool(mask.any()):
                sign_agree = float(
                    ((a[mask] >= 0) == (b[mask] >= 0)).float().mean().item()
                )
            else:
                sign_agree = 1.0

            source_aura_top1 = int(aura_logits[ci][j].argmax().item())
            target_transfer_top1 = int(tgt_transfer_logits[ci][j].argmax().item())

            row = {
                "probe_id": c["id"],
                "prefix_len": int(prefix),
                "effect_cosine": cos,
                "effect_norm_ratio": norm_ratio,
                "relative_effect_residual": residual,
                "effect_sign_agreement": sign_agree,
                "source_effect_norm": na,
                "target_effect_norm": nb,
                "source_aura_top1": source_aura_top1,
                "target_transfer_top1": target_transfer_top1,
                "final_argmax_same_as_source_aura": source_aura_top1 == target_transfer_top1,
            }
            rows.append(row)
            by_probe.setdefault(c["id"], []).append(row)

    summary = summarize(rows)
    per_probe = {k: summarize(v) for k, v in by_probe.items()}

    result = {
        "method": {
            "source_effect": "center(logP(SourceAura)-logP(SourceBase))",
            "transfer_effect": "center(logP(Target+RecoveredAura)-logP(TargetBase))",
            "candidate_tokens": "FULL VOCABULARY",
            "reference_cache": str(args.reference_cache),
        },
        "models": {
            "source_base": args.source_base,
            "target_base": args.target_base,
            "target_transfer": args.target_transfer,
        },
        "summary": summary,
        "per_probe": per_probe,
        "states": rows,
    }
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n=== TRANSFER EFFECT SUMMARY ===")
    print("states:", summary["state_count"])
    print(f"effect cosine mean/median : "
          f"{summary['effect_cosine']['mean']:.6f} / {summary['effect_cosine']['median']:.6f}")
    print(f"effect norm ratio mean    : {summary['effect_norm_ratio']['mean']:.6f}")
    print(f"relative residual mean    : {summary['relative_effect_residual']['mean']:.6f}")
    print(f"sign agreement mean       : {summary['effect_sign_agreement']['mean']:.6f}")
    print(f"final top1==source Aura   : {summary['final_argmax_same_as_source_aura']:.4%}")
    print("JSON:", args.out)


if __name__ == "__main__":
    main()