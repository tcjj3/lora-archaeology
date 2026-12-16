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

def mean(v):
    v=[x for x in v if x is not None]
    return statistics.fmean(v) if v else None

def median(v):
    v=[x for x in v if x is not None]
    return statistics.median(v) if v else None

def effect(base_map, mod_map, ids, scale):
    # Per-unit centered log-probability effect.
    # Dividing by lambda makes norms comparable across scales.
    raw = [(mod_map[i]-base_map[i])/scale for i in ids]
    return center(raw)

def compare_pair(base_idx, foreign_idx, orig_idx, xfer_idx, scale, min_intersection):
    rows=[]
    keys=sorted(set(base_idx)&set(foreign_idx)&set(orig_idx)&set(xfer_idx))
    for key in keys:
        maps = {
            "G": probs_map(base_idx[key]),
            "GC": probs_map(foreign_idx[key]),
            "GA": probs_map(orig_idx[key]),
            "GCA": probs_map(xfer_idx[key]),
        }
        missing=[k for k,v in maps.items() if v is None]
        if missing:
            rows.append({"probe":key[0],"prefix_len":key[1],"status":"missing","missing":missing})
            continue
        ids=set(maps["G"])
        for name in ("GC","GA","GCA"):
            ids &= set(maps[name])
        ids=sorted(ids)
        if len(ids)<min_intersection:
            rows.append({"probe":key[0],"prefix_len":key[1],"status":"small","intersection_count":len(ids)})
            continue

        eg=effect(maps["G"], maps["GA"], ids, scale)
        ec=effect(maps["GC"], maps["GCA"], ids, scale)
        ng, nc = norm(eg), norm(ec)
        residual=[y-x for x,y in zip(eg,ec)]
        sign_pairs=[(x,y) for x,y in zip(eg,ec) if abs(x)>1e-6 or abs(y)>1e-6]
        sign_agree=(sum((x>=0)==(y>=0) for x,y in sign_pairs)/len(sign_pairs)) if sign_pairs else None

        rows.append({
            "probe":key[0],
            "prefix_len":key[1],
            "status":"used",
            "intersection_count":len(ids),
            "cross_base_cosine":cosine(eg,ec),
            "cross_base_norm_ratio_per_unit":(nc/ng if ng>EPS else None),
            "relative_residual_per_unit":(norm(residual)/ng if ng>EPS else None),
            "sign_agreement":sign_agree,
            "orig_unit_norm":ng,
            "xfer_unit_norm":nc,
        })
    return rows

def within_linearity(base_idx, ref_idx, cur_idx, ref_scale, cur_scale, min_intersection):
    vals=[]
    keys=sorted(set(base_idx)&set(ref_idx)&set(cur_idx))
    for key in keys:
        mb, mr, mc = probs_map(base_idx[key]), probs_map(ref_idx[key]), probs_map(cur_idx[key])
        if mb is None or mr is None or mc is None:
            continue
        ids=sorted(set(mb)&set(mr)&set(mc))
        if len(ids)<min_intersection:
            continue
        er=effect(mb,mr,ids,ref_scale)
        ec=effect(mb,mc,ids,cur_scale)
        vals.append(cosine(er,ec))
    return {
        "count": len(vals),
        "cosine_mean": mean(vals),
        "cosine_median": median(vals),
    }

def summarize(rows):
    used=[r for r in rows if r["status"]=="used"]
    total=len(rows)
    return {
        "states_total":total,
        "states_used":len(used),
        "coverage_rate":len(used)/total if total else None,
        "missing_count":sum(r["status"]=="missing" for r in rows),
        "small_intersection_count":sum(r["status"]=="small" for r in rows),
        "intersection_mean":mean([r["intersection_count"] for r in used]),
        "cross_base_cosine_mean":mean([r["cross_base_cosine"] for r in used]),
        "cross_base_cosine_median":median([r["cross_base_cosine"] for r in used]),
        "cross_base_cosine_ge_0_90_rate":(
            sum((r["cross_base_cosine"] or -2)>=0.90 for r in used)/len(used) if used else None
        ),
        "cross_base_norm_ratio_per_unit_mean":mean([r["cross_base_norm_ratio_per_unit"] for r in used]),
        "cross_base_norm_ratio_per_unit_median":median([r["cross_base_norm_ratio_per_unit"] for r in used]),
        "relative_residual_per_unit_mean":mean([r["relative_residual_per_unit"] for r in used]),
        "sign_agreement_mean":mean([r["sign_agreement"] for r in used]),
        "orig_unit_norm_mean":mean([r["orig_unit_norm"] for r in used]),
        "xfer_unit_norm_mean":mean([r["xfer_unit_norm"] for r in used]),
    }

def main():
    ap=argparse.ArgumentParser(description="Aura LoRA scale-sweep / local Jacobian transfer test")
    ap.add_argument("--base", required=True, help="G eval")
    ap.add_argument("--foreign", required=True, help="GC eval")
    ap.add_argument("--manifest", required=True, help="JSON mapping scales to GA/GCA eval files")
    ap.add_argument("--min-intersection", type=int, default=32)
    ap.add_argument("--out", default="aura_scale_sweep_report.json")
    args=ap.parse_args()

    G=index_eval(load(args.base))
    GC=index_eval(load(args.foreign))
    manifest=load(args.manifest)

    pairs={}
    for item in manifest["scales"]:
        lam=float(item["lambda"])
        if lam <= 0:
            continue
        pairs[lam]={
            "orig":index_eval(load(item["orig"])),
            "xfer":index_eval(load(item["xfer"])),
            "orig_path":item["orig"],
            "xfer_path":item["xfer"],
        }

    if 1.0 not in pairs:
        raise SystemExit("manifest must include lambda=1.0 for within-base finite-step diagnostics")

    report=[]
    for lam in sorted(pairs):
        rows=compare_pair(G,GC,pairs[lam]["orig"],pairs[lam]["xfer"],lam,args.min_intersection)
        summ=summarize(rows)

        orig_linear=within_linearity(
            G,pairs[1.0]["orig"],pairs[lam]["orig"],1.0,lam,args.min_intersection
        )
        xfer_linear=within_linearity(
            GC,pairs[1.0]["xfer"],pairs[lam]["xfer"],1.0,lam,args.min_intersection
        )

        report.append({
            "lambda":lam,
            **summ,
            "original_vs_lambda1_linearity":orig_linear,
            "caveman_vs_lambda1_linearity":xfer_linear,
            "states":rows,
        })

    out={
        "method":{
            "original_unit_effect":"center((logP(G+lambda*A)-logP(G))/lambda)",
            "caveman_unit_effect":"center((logP(G+C+lambda*A)-logP(G+C))/lambda)",
            "interpretation":{
                "small_lambda_cross_cosine_high":"finite-step nonlinear interference dominates",
                "small_lambda_cross_cosine_low":"local Jacobian/base-state dependence dominates",
                "within_base_linearity_high":"effect direction is stable as lambda changes on that base",
            },
            "min_intersection":args.min_intersection,
        },
        "scales":report,
    }
    Path(args.out).write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")

    print("=== Aura scale sweep ===")
    print("lambda   used/total   coverage   cross_cos_mean  cross_cos_med   norm_ratio  residual   orig_lin  caveman_lin")
    for r in report:
        print(
            f"{r['lambda']:<7g} "
            f"{r['states_used']:>3}/{r['states_total']:<3} "
            f"{r['coverage_rate']:>9.3f} "
            f"{(r['cross_base_cosine_mean'] if r['cross_base_cosine_mean'] is not None else float('nan')):>15.6f} "
            f"{(r['cross_base_cosine_median'] if r['cross_base_cosine_median'] is not None else float('nan')):>14.6f} "
            f"{(r['cross_base_norm_ratio_per_unit_mean'] if r['cross_base_norm_ratio_per_unit_mean'] is not None else float('nan')):>11.6f} "
            f"{(r['relative_residual_per_unit_mean'] if r['relative_residual_per_unit_mean'] is not None else float('nan')):>9.6f} "
            f"{(r['original_vs_lambda1_linearity']['cosine_mean'] if r['original_vs_lambda1_linearity']['cosine_mean'] is not None else float('nan')):>9.6f} "
            f"{(r['caveman_vs_lambda1_linearity']['cosine_mean'] if r['caveman_vs_lambda1_linearity']['cosine_mean'] is not None else float('nan')):>11.6f}"
        )
    print("saved:", args.out)

if __name__=="__main__":
    main()