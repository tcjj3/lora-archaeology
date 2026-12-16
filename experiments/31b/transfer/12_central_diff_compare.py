#!/usr/bin/env python3
import argparse, json, math, statistics
from pathlib import Path

EPS = 1e-12

def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def index_eval(obj):
    out = {}
    for p in obj["probes"]:
        for st in p["states"]:
            out[(p["id"], int(st["prefix_len"]))] = st
    return out

def probs_map(st):
    tp = st.get("test_probs")
    if not tp or not tp.get("top"):
        return None
    return {int(x["id"]): float(x["logprob"]) for x in tp["top"]}

def center(v):
    m = sum(v)/len(v)
    return [x-m for x in v]

def dot(a,b): return sum(x*y for x,y in zip(a,b))
def norm(a): return math.sqrt(dot(a,a))

def cosine(a,b):
    na, nb = norm(a), norm(b)
    if na < EPS or nb < EPS:
        return None
    return dot(a,b)/(na*nb)

def mean(xs):
    xs=[x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None

def median(xs):
    xs=[x for x in xs if x is not None]
    return statistics.median(xs) if xs else None

def main():
    ap=argparse.ArgumentParser(description="Central-difference Aura transfer test")
    ap.add_argument("--g-plus", required=True)
    ap.add_argument("--g-minus", required=True)
    ap.add_argument("--c-plus", required=True)
    ap.add_argument("--c-minus", required=True)
    ap.add_argument("--lambda", dest="lam", type=float, required=True)
    ap.add_argument("--min-intersection", type=int, default=32)
    ap.add_argument("--out", default="aura_central_diff_report.json")
    args=ap.parse_args()

    GP=index_eval(load(args.g_plus))
    GM=index_eval(load(args.g_minus))
    CP=index_eval(load(args.c_plus))
    CM=index_eval(load(args.c_minus))

    keys=sorted(set(GP)&set(GM)&set(CP)&set(CM))
    rows=[]

    for key in keys:
        maps={
            "g_plus":probs_map(GP[key]),
            "g_minus":probs_map(GM[key]),
            "c_plus":probs_map(CP[key]),
            "c_minus":probs_map(CM[key]),
        }
        missing=[k for k,v in maps.items() if v is None]
        if missing:
            rows.append({"probe":key[0],"prefix_len":key[1],"status":"missing","missing":missing})
            continue

        ids=set(maps["g_plus"])
        for name in ("g_minus","c_plus","c_minus"):
            ids &= set(maps[name])
        ids=sorted(ids)

        if len(ids)<args.min_intersection:
            rows.append({
                "probe":key[0],"prefix_len":key[1],
                "status":"small","intersection_count":len(ids)
            })
            continue

        dg=center([
            (maps["g_plus"][i]-maps["g_minus"][i])/(2*args.lam)
            for i in ids
        ])
        dc=center([
            (maps["c_plus"][i]-maps["c_minus"][i])/(2*args.lam)
            for i in ids
        ])

        ng,nc=norm(dg),norm(dc)
        residual=[y-x for x,y in zip(dg,dc)]
        sign_pairs=[(x,y) for x,y in zip(dg,dc) if abs(x)>1e-6 or abs(y)>1e-6]

        rows.append({
            "probe":key[0],"prefix_len":key[1],"status":"used",
            "intersection_count":len(ids),
            "central_cross_cosine":cosine(dg,dc),
            "central_norm_ratio":nc/ng if ng>EPS else None,
            "central_relative_residual":norm(residual)/ng if ng>EPS else None,
            "central_sign_agreement":(
                sum((x>=0)==(y>=0) for x,y in sign_pairs)/len(sign_pairs)
                if sign_pairs else None
            ),
            "g_derivative_norm":ng,
            "c_derivative_norm":nc,
        })

    used=[r for r in rows if r["status"]=="used"]
    summary={
        "lambda":args.lam,
        "states_total":len(rows),
        "states_used":len(used),
        "coverage_rate":len(used)/len(rows) if rows else None,
        "missing_count":sum(r["status"]=="missing" for r in rows),
        "small_intersection_count":sum(r["status"]=="small" for r in rows),
        "intersection_mean":mean([r["intersection_count"] for r in used]),
        "central_cross_cosine_mean":mean([r["central_cross_cosine"] for r in used]),
        "central_cross_cosine_median":median([r["central_cross_cosine"] for r in used]),
        "central_norm_ratio_mean":mean([r["central_norm_ratio"] for r in used]),
        "central_relative_residual_mean":mean([r["central_relative_residual"] for r in used]),
        "central_sign_agreement_mean":mean([r["central_sign_agreement"] for r in used]),
    }

    Path(args.out).write_text(
        json.dumps({"summary":summary,"states":rows},ensure_ascii=False,indent=2),
        encoding="utf-8"
    )

    print("=== Aura central-difference transfer test ===")
    for k,v in summary.items():
        print(f"{k}: {v}")
    print("saved:",args.out)

if __name__=="__main__":
    main()