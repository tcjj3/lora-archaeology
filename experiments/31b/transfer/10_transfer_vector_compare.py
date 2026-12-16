#!/usr/bin/env python3
import argparse, json, math, statistics
from pathlib import Path

EPS = 1e-12

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def index_eval(obj):
    out = {}
    for p in obj["probes"]:
        for st in p["states"]:
            out[(p["id"], int(st["prefix_len"]))] = st
    return out

def probs_map(state):
    tp = state.get("test_probs")
    if not tp or not tp.get("top"):
        return None
    return {int(x["id"]): float(x["logprob"]) for x in tp["top"]}

def chosen(state):
    tp = state.get("test_probs")
    return None if not tp else tp.get("chosen_id")

def center(xs):
    m = sum(xs) / len(xs)
    return [x - m for x in xs]

def dot(a,b): return sum(x*y for x,y in zip(a,b))
def norm(a): return math.sqrt(dot(a,a))

def cosine(a,b):
    na, nb = norm(a), norm(b)
    if na < EPS or nb < EPS:
        return None
    return dot(a,b)/(na*nb)

def mean(vals):
    vals = [x for x in vals if x is not None]
    return statistics.fmean(vals) if vals else None

def median(vals):
    vals = [x for x in vals if x is not None]
    return statistics.median(vals) if vals else None

def sign_agreement(a,b,tol=1e-6):
    pairs = [(x,y) for x,y in zip(a,b) if abs(x)>tol or abs(y)>tol]
    if not pairs: return None
    return sum((x>=0)==(y>=0) for x,y in pairs)/len(pairs)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--aura", required=True)
    ap.add_argument("--foreign", required=True)
    ap.add_argument("--both", required=True)
    ap.add_argument("--min-intersection", type=int, default=32)
    ap.add_argument("--out", default="aura_transfer_vector_report.json")
    args=ap.parse_args()

    sets = {
        "base": index_eval(load(args.base)),
        "aura": index_eval(load(args.aura)),
        "foreign": index_eval(load(args.foreign)),
        "both": index_eval(load(args.both)),
    }
    keys = sorted(set.intersection(*(set(x) for x in sets.values())))

    rows=[]
    for key in keys:
        states = {name: idx[key] for name,idx in sets.items()}
        maps = {name: probs_map(st) for name,st in states.items()}

        missing = [name for name,m in maps.items() if m is None]
        if missing:
            rows.append({
                "probe":key[0], "prefix_len":key[1],
                "status":"missing_probs", "missing_models":missing,
                "intersection_count":0,
            })
            continue

        ids = set(maps["base"])
        for name in ("aura","foreign","both"):
            ids &= set(maps[name])
        ids = sorted(ids)

        if len(ids) < args.min_intersection:
            rows.append({
                "probe":key[0], "prefix_len":key[1],
                "status":"small_intersection",
                "intersection_count":len(ids),
            })
            continue

        mb,ma,mc,md = (maps[x] for x in ("base","aura","foreign","both"))

        # Centered log-probability differences remove the arbitrary
        # log-softmax normalization offset for each model/context.
        orig = center([ma[i]-mb[i] for i in ids])
        xfer = center([md[i]-mc[i] for i in ids])
        foreign = center([mc[i]-mb[i] for i in ids])
        residual = [y-x for x,y in zip(orig,xfer)]

        no, nx = norm(orig), norm(xfer)

        rows.append({
            "probe":key[0],
            "prefix_len":key[1],
            "status":"used",
            "intersection_count":len(ids),
            "effect_cosine":cosine(orig,xfer),
            "effect_norm_ratio":nx/no if no>EPS else None,
            "relative_effect_residual":norm(residual)/no if no>EPS else None,
            "effect_sign_agreement":sign_agreement(orig,xfer),
            "aura_vs_foreign_cosine":cosine(orig,foreign),
            "base_top1":chosen(states["base"]),
            "aura_top1":chosen(states["aura"]),
            "foreign_top1":chosen(states["foreign"]),
            "both_top1":chosen(states["both"]),
            "same_final_top1_as_aura":(
                chosen(states["both"]) == chosen(states["aura"])
                if chosen(states["both"]) is not None and chosen(states["aura"]) is not None
                else None
            ),
        })

    used=[r for r in rows if r["status"]=="used"]
    miss=[r for r in rows if r["status"]=="missing_probs"]
    small=[r for r in rows if r["status"]=="small_intersection"]

    cos=[r["effect_cosine"] for r in used]
    neg=[r["aura_vs_foreign_cosine"] for r in used]
    rr=[r["relative_effect_residual"] for r in used]
    nr=[r["effect_norm_ratio"] for r in used]
    sa=[r["effect_sign_agreement"] for r in used]

    summary={
        "state_count_total":len(rows),
        "state_count_used":len(used),
        "coverage_rate":len(used)/len(rows) if rows else None,
        "missing_probs_count":len(miss),
        "small_intersection_count":len(small),
        "intersection_count_mean_used":mean([r["intersection_count"] for r in used]),
        "intersection_count_median_used":median([r["intersection_count"] for r in used]),
        "effect_cosine_mean":mean(cos),
        "effect_cosine_median":median(cos),
        "effect_cosine_ge_0_90_rate":(
            sum(x is not None and x>=0.90 for x in cos)/len(cos) if cos else None
        ),
        "effect_cosine_ge_0_95_rate":(
            sum(x is not None and x>=0.95 for x in cos)/len(cos) if cos else None
        ),
        "effect_norm_ratio_mean":mean(nr),
        "effect_norm_ratio_median":median(nr),
        "relative_effect_residual_mean":mean(rr),
        "relative_effect_residual_median":median(rr),
        "effect_sign_agreement_mean":mean(sa),
        "aura_vs_foreign_cosine_mean":mean(neg),
        "aura_vs_foreign_cosine_median":median(neg),
        "transfer_specificity_cosine_gap_mean":(
            mean(cos)-mean(neg) if mean(cos) is not None and mean(neg) is not None else None
        ),
        "same_final_top1_as_aura_rate":mean([
            1.0 if r["same_final_top1_as_aura"] else 0.0
            for r in used if r["same_final_top1_as_aura"] is not None
        ]),
    }

    payload={
        "method":{
            "original_effect":"center(logP(Base+Aura)-logP(Base))",
            "transfer_effect":"center(logP(Base+Foreign+Aura)-logP(Base+Foreign))",
            "candidate_tokens":"four-way intersection of captured top-N token sets",
            "min_intersection":args.min_intersection,
            "warning":"Interpret cosine only when coverage is adequate; increase n_probs if intersection coverage is low.",
        },
        "summary":summary,
        "missing_states":miss,
        "small_intersection_states":small,
        "states":rows,
    }
    Path(args.out).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")

    print("=== Aura transfer vector test v2 ===")
    for k,v in summary.items():
        print(f"{k}: {v}")
    if len(used) < max(20, len(rows)//2):
        print()
        print("WARNING: low coverage; increase --n-probs in the four evaluation runs.")
    print("saved:",args.out)

if __name__=="__main__":
    main()