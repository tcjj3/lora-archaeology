#!/usr/bin/env python3
import argparse, json, math, statistics
from pathlib import Path

EPS = 1e-12

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def probs_map(state):
    top = state["test_probs"]["top"]
    return {int(x["id"]): float(x["logprob"]) for x in top}

def chosen(state):
    return int(state["test_probs"]["chosen_id"])

def center(xs):
    m = sum(xs) / len(xs)
    return [x - m for x in xs]

def dot(a, b):
    return sum(x*y for x, y in zip(a, b))

def norm(a):
    return math.sqrt(dot(a, a))

def cosine(a, b):
    na, nb = norm(a), norm(b)
    if na < EPS or nb < EPS:
        return None
    return dot(a, b) / (na * nb)

def rms(a):
    return math.sqrt(sum(x*x for x in a) / len(a)) if a else None

def mean_abs(a):
    return sum(abs(x) for x in a) / len(a) if a else None

def sign_agreement(a, b, tol=1e-6):
    pairs = [(x, y) for x, y in zip(a, b) if abs(x) > tol or abs(y) > tol]
    if not pairs:
        return None
    return sum((x >= 0) == (y >= 0) for x, y in pairs) / len(pairs)

def index_eval(obj):
    out = {}
    for p in obj["probes"]:
        for st in p["states"]:
            out[(p["id"], int(st["prefix_len"]))] = st
    return out

def mean(vals):
    vals = [x for x in vals if x is not None]
    return statistics.fmean(vals) if vals else None

def median(vals):
    vals = [x for x in vals if x is not None]
    return statistics.median(vals) if vals else None

def main():
    ap = argparse.ArgumentParser(description="Compare Aura effect vectors before/after a foreign LoRA")
    ap.add_argument("--base", required=True)
    ap.add_argument("--aura", required=True)
    ap.add_argument("--foreign", required=True)
    ap.add_argument("--both", required=True)
    ap.add_argument("--min-intersection", type=int, default=16)
    ap.add_argument("--out", default="aura_transfer_vector_report.json")
    args = ap.parse_args()

    B = index_eval(load(args.base))
    A = index_eval(load(args.aura))
    C = index_eval(load(args.foreign))
    D = index_eval(load(args.both))

    keys = sorted(set(B) & set(A) & set(C) & set(D))
    rows = []

    for key in keys:
        b, a, c, d = B[key], A[key], C[key], D[key]
        mb, ma, mc, md = map(probs_map, (b, a, c, d))
        ids = sorted(set(mb) & set(ma) & set(mc) & set(md))

        if len(ids) < args.min_intersection:
            rows.append({
                "probe": key[0],
                "prefix_len": key[1],
                "intersection_count": len(ids),
                "skipped": True,
                "reason": "small_topk_intersection"
            })
            continue

        delta_orig = center([ma[i] - mb[i] for i in ids])
        delta_xfer = center([md[i] - mc[i] for i in ids])
        foreign_drift = center([mc[i] - mb[i] for i in ids])
        residual = [y - x for x, y in zip(delta_orig, delta_xfer)]

        no, nx = norm(delta_orig), norm(delta_xfer)
        aura_winner = chosen(a)
        winner_lift_orig = ma.get(aura_winner) - mb.get(aura_winner) if aura_winner in ma and aura_winner in mb else None
        winner_lift_xfer = md.get(aura_winner) - mc.get(aura_winner) if aura_winner in md and aura_winner in mc else None

        rows.append({
            "probe": key[0],
            "prefix_len": key[1],
            "intersection_count": len(ids),
            "skipped": False,
            "effect_cosine": cosine(delta_orig, delta_xfer),
            "effect_norm_original": no,
            "effect_norm_transfer": nx,
            "effect_norm_ratio": nx / no if no > EPS else None,
            "relative_effect_residual": norm(residual) / no if no > EPS else None,
            "effect_rmse": rms(residual),
            "effect_mae": mean_abs(residual),
            "effect_sign_agreement": sign_agreement(delta_orig, delta_xfer),
            "aura_vs_foreign_cosine": cosine(delta_orig, foreign_drift),
            "foreign_drift_norm": norm(foreign_drift),
            "base_top1": chosen(b),
            "aura_top1": chosen(a),
            "foreign_top1": chosen(c),
            "both_top1": chosen(d),
            "original_aura_changed_top1": chosen(a) != chosen(b),
            "transfer_aura_changed_top1": chosen(d) != chosen(c),
            "same_final_top1_as_aura": chosen(d) == chosen(a),
            "aura_winner_lift_original": winner_lift_orig,
            "aura_winner_lift_transfer": winner_lift_xfer,
        })

    ok = [r for r in rows if not r.get("skipped")]
    cos = [r["effect_cosine"] for r in ok if r["effect_cosine"] is not None]
    rr = [r["relative_effect_residual"] for r in ok if r["relative_effect_residual"] is not None]
    nr = [r["effect_norm_ratio"] for r in ok if r["effect_norm_ratio"] is not None]
    sa = [r["effect_sign_agreement"] for r in ok if r["effect_sign_agreement"] is not None]
    drift = [r["foreign_drift_norm"] for r in ok]
    negcos = [r["aura_vs_foreign_cosine"] for r in ok if r["aura_vs_foreign_cosine"] is not None]

    summary = {
        "state_count_total": len(rows),
        "state_count_used": len(ok),
        "state_count_skipped": len(rows) - len(ok),
        "intersection_count_mean": mean([r["intersection_count"] for r in ok]),
        "effect_cosine_mean": mean(cos),
        "effect_cosine_median": median(cos),
        "effect_cosine_ge_0_90_rate": sum(x >= 0.90 for x in cos) / len(cos) if cos else None,
        "effect_cosine_ge_0_95_rate": sum(x >= 0.95 for x in cos) / len(cos) if cos else None,
        "effect_norm_ratio_mean": mean(nr),
        "effect_norm_ratio_median": median(nr),
        "relative_effect_residual_mean": mean(rr),
        "relative_effect_residual_median": median(rr),
        "effect_sign_agreement_mean": mean(sa),
        "aura_vs_foreign_cosine_mean": mean(negcos),
        "aura_vs_foreign_cosine_median": median(negcos),
        "transfer_specificity_cosine_gap_mean": (
            mean(cos) - mean(negcos) if cos and negcos else None
        ),
        "foreign_drift_norm_mean": mean(drift),
        "original_aura_top1_change_count": sum(r["original_aura_changed_top1"] for r in ok),
        "transfer_aura_top1_change_count": sum(r["transfer_aura_changed_top1"] for r in ok),
        "same_final_top1_as_aura_rate": sum(r["same_final_top1_as_aura"] for r in ok) / len(ok) if ok else None,
    }

    payload = {
        "method": {
            "description": "Centered log-probability effect-vector transfer test",
            "original_effect": "(Base+Aura) - Base",
            "transfer_effect": "(Base+Foreign+Aura) - (Base+Foreign)",
            "centering_reason": "removes per-context log-softmax normalization constant",
            "candidate_tokens": "intersection of top-N tokens from all four runs",
            "min_intersection": args.min_intersection
        },
        "summary": summary,
        "states": rows
    }

    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Aura transfer vector test ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print("saved:", args.out)

if __name__ == "__main__":
    main()