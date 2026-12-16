#!/usr/bin/env python3
"""
07_compare_evals.py

Compare teacher-forced evaluation summaries, typically:
  recovered_eval.json vs base_eval.json

The stronger claim is not merely "recovered looks close", but:
  recovered is systematically closer to Official Aura than plain Base.
"""

from __future__ import annotations
import argparse, json
from pathlib import Path


METRICS_HIGHER = [
    "teacher_token_match_rate",
    "top1_match_rate",
    "topk_jaccard_mean",
    "topk_jaccard_median",
]

METRICS_LOWER = [
    "logprob_rmse_intersection_mean",
    "reference_token_rank_test_mean",
]


def load(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    return obj.get("summary", obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recovered", required=True, type=Path)
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    r = load(args.recovered)
    b = load(args.base)

    rows = []
    print("=== Recovered vs Base, both against Official Aura ===")
    print()

    for k in METRICS_HIGHER:
        rv, bv = r.get(k), b.get(k)
        if rv is None or bv is None:
            continue
        delta = rv - bv
        rows.append({"metric": k, "direction": "higher_is_better",
                     "recovered": rv, "base": bv, "advantage": delta})
        print(f"{k:38s} recovered={rv:.6f}  base={bv:.6f}  delta={delta:+.6f}")

    for k in METRICS_LOWER:
        rv, bv = r.get(k), b.get(k)
        if rv is None or bv is None:
            continue
        advantage = bv - rv
        rows.append({"metric": k, "direction": "lower_is_better",
                     "recovered": rv, "base": bv, "advantage": advantage})
        print(f"{k:38s} recovered={rv:.6f}  base={bv:.6f}  advantage={advantage:+.6f}")

    payload = {
        "recovered_file": str(args.recovered),
        "base_file": str(args.base),
        "recovered_label": r.get("label"),
        "base_label": b.get("label"),
        "rows": rows,
    }

    if args.out:
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print()
        print("saved:", args.out)


if __name__ == "__main__":
    main()
