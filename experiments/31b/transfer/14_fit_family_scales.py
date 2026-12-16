#!/usr/bin/env python3
import argparse, json, math, statistics
from pathlib import Path
import numpy as np

FAMILIES = ("q","k","v","o","up","gate","down")
EPS = 1e-12

DEFAULT_TRAIN = {
    "identity_open","continuity","warmth_without_flattery","playful",
    "technical_depth","multi_turn","chinese_style","disagreement",
}
DEFAULT_TEST = {"ambiguity","short_direct","french_style","creative_metaphor"}

def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def index_eval(obj):
    d = {}
    for p in obj["probes"]:
        for st in p["states"]:
            d[(p["id"], int(st["prefix_len"]))] = st
    return d

def probs(st):
    tp = st.get("test_probs")
    if not tp or not tp.get("top"):
        return None
    return {int(x["id"]): float(x["logprob"]) for x in tp["top"]}

def center(v):
    v = np.asarray(v, dtype=np.float64)
    return v - v.mean()

def cos(a,b):
    na=np.linalg.norm(a); nb=np.linalg.norm(b)
    if na<EPS or nb<EPS: return None
    return float(np.dot(a,b)/(na*nb))

def med(xs):
    xs=[x for x in xs if x is not None]
    return statistics.median(xs) if xs else None

def avg(xs):
    xs=[x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None

def build_states(G, GA, GC, fams, basis_scale, min_intersection):
    keys = set(G)&set(GA)&set(GC)
    for f in FAMILIES:
        keys &= set(fams[f])
    rows=[]
    for key in sorted(keys):
        maps={"G":probs(G[key]), "GA":probs(GA[key]), "GC":probs(GC[key])}
        for f in FAMILIES:
            maps[f]=probs(fams[f][key])
        if any(v is None for v in maps.values()):
            continue

        ids=set(maps["G"])
        for v in maps.values():
            ids &= set(v)
        ids=sorted(ids)
        if len(ids)<min_intersection:
            continue

        y=center([maps["GA"][i]-maps["G"][i] for i in ids])
        cols=[]
        for f in FAMILIES:
            x=center([(maps[f][i]-maps["GC"][i])/basis_scale for i in ids])
            cols.append(x)
        X=np.stack(cols, axis=1)

        # Equalize state contribution instead of letting states with more captured
        # tokens dominate the least-squares solution.
        w=1.0/math.sqrt(len(ids))
        rows.append({
            "key":key, "probe":key[0], "n":len(ids),
            "y":y*w, "X":X*w,
            "y_unweighted":y, "X_unweighted":X,
        })
    return rows

def fit(rows, ridge):
    X=np.concatenate([r["X"] for r in rows],axis=0)
    y=np.concatenate([r["y"] for r in rows],axis=0)
    gram=X.T@X
    alpha=np.linalg.solve(gram + ridge*np.eye(len(FAMILIES)), X.T@y)
    s=np.linalg.svd(X,compute_uv=False)
    cond=float(s[0]/s[-1]) if len(s) and s[-1]>EPS else float("inf")
    return alpha, cond

def eval_rows(rows, alpha):
    cs=[]; ratios=[]; residuals=[]
    details=[]
    for r in rows:
        y=r["y_unweighted"]
        pred=r["X_unweighted"]@alpha
        c=cos(y,pred)
        ny=np.linalg.norm(y); npred=np.linalg.norm(pred)
        ratio=float(npred/ny) if ny>EPS else None
        resid=float(np.linalg.norm(pred-y)/ny) if ny>EPS else None
        cs.append(c); ratios.append(ratio); residuals.append(resid)
        details.append({
            "probe":r["key"][0], "prefix_len":r["key"][1],
            "intersection_count":r["n"],
            "cosine":c, "norm_ratio":ratio, "relative_residual":resid,
        })
    return {
        "state_count":len(rows),
        "cosine_mean":avg(cs),
        "cosine_median":med(cs),
        "norm_ratio_mean":avg(ratios),
        "relative_residual_mean":avg(residuals),
        "states":details,
    }

def parse_family(items):
    out={}
    for item in items:
        if "=" not in item:
            raise SystemExit("--family must be family=file.json")
        k,v=item.split("=",1)
        if k not in FAMILIES:
            raise SystemExit(f"unknown family {k}")
        out[k]=v
    missing=set(FAMILIES)-set(out)
    if missing:
        raise SystemExit(f"missing families: {sorted(missing)}")
    return out

def main():
    ap=argparse.ArgumentParser(description="Fit projection-family scales for functional Aura transplantation.")
    ap.add_argument("--base", required=True, help="G eval")
    ap.add_argument("--aura", required=True, help="G+A eval")
    ap.add_argument("--foreign", required=True, help="G+C eval")
    ap.add_argument("--family", action="append", required=True, help="q=file.json etc, repeat 7x")
    ap.add_argument("--basis-scale", type=float, default=0.125)
    ap.add_argument("--ridge", type=float, default=1e-2)
    ap.add_argument("--clip", type=float, default=2.0)
    ap.add_argument("--min-intersection", type=int, default=32)
    ap.add_argument("--out", default="family_scale_fit.json")
    args=ap.parse_args()

    fam_paths=parse_family(args.family)
    G=index_eval(load(args.base)); GA=index_eval(load(args.aura)); GC=index_eval(load(args.foreign))
    fams={f:index_eval(load(fam_paths[f])) for f in FAMILIES}

    rows=build_states(G,GA,GC,fams,args.basis_scale,args.min_intersection)
    train=[r for r in rows if r["probe"] in DEFAULT_TRAIN]
    test=[r for r in rows if r["probe"] in DEFAULT_TEST]

    alpha,cond=fit(train,args.ridge)
    alpha_clip=np.clip(alpha,-args.clip,args.clip)

    result={
        "method":{
            "target":"center(logP(G+A)-logP(G))",
            "basis":"center((logP(G+C+eps*A_family)-logP(G+C))/eps)",
            "basis_scale":args.basis_scale,
            "ridge":args.ridge,
            "train_probes":sorted(DEFAULT_TRAIN),
            "test_probes":sorted(DEFAULT_TEST),
        },
        "condition_number":cond,
        "alpha_raw":{f:float(alpha[i]) for i,f in enumerate(FAMILIES)},
        "alpha_clipped":{f:float(alpha_clip[i]) for i,f in enumerate(FAMILIES)},
        "train_raw":eval_rows(train,alpha),
        "test_raw":eval_rows(test,alpha),
        "train_clipped":eval_rows(train,alpha_clip),
        "test_clipped":eval_rows(test,alpha_clip),
    }
    Path(args.out).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")

    print("=== Projection-family transplantation fit ===")
    print("condition_number:",cond)
    print("family       raw_scale     clipped")
    for i,f in enumerate(FAMILIES):
        print(f"{f:>6} {alpha[i]:>14.6f} {alpha_clip[i]:>12.6f}")
    for name in ("train_raw","test_raw","train_clipped","test_clipped"):
        r=result[name]
        print(f"{name:>14}: states={r['state_count']:>2} "
              f"cos={r['cosine_mean']:.6f} med={r['cosine_median']:.6f} "
              f"norm={r['norm_ratio_mean']:.6f} resid={r['relative_residual_mean']:.6f}")
    print("saved:",args.out)

if __name__=="__main__":
    main()