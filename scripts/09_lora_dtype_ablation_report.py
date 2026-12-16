#!/usr/bin/env python3
import argparse, json, os
from pathlib import Path

def load_summary(p):
    obj = json.loads(Path(p).read_text(encoding="utf-8"))
    return obj.get("summary", obj)

def fmt(x):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.6f}"
    return str(x)

def size_mb(p):
    if not p:
        return None
    return os.path.getsize(p) / (1024 * 1024)

def main():
    ap = argparse.ArgumentParser(description="Summarize LoRA dtype ablation results")
    ap.add_argument("--f32-eval", required=True)
    ap.add_argument("--bf16-eval")
    ap.add_argument("--f16-eval")
    ap.add_argument("--q8-eval")
    ap.add_argument("--f32-gguf")
    ap.add_argument("--bf16-gguf")
    ap.add_argument("--f16-gguf")
    ap.add_argument("--q8-gguf")
    ap.add_argument("--out", default="lora_dtype_ablation_report.json")
    args = ap.parse_args()

    variants = [
        ("F32", args.f32_eval, args.f32_gguf),
        ("BF16", args.bf16_eval, args.bf16_gguf),
        ("F16", args.f16_eval, args.f16_gguf),
        ("Q8_0", args.q8_eval, args.q8_gguf),
    ]

    f32 = load_summary(args.f32_eval)
    f32_rmse = f32["logprob_rmse_intersection_mean"]
    f32_j = f32["topk_jaccard_mean"]
    f32_top1 = f32["top1_match_rate"]
    f32_size = size_mb(args.f32_gguf)

    rows = []
    for name, ev, gg in variants:
        if not ev:
            continue
        s = load_summary(ev)
        sz = size_mb(gg)
        rmse = s.get("logprob_rmse_intersection_mean")
        rows.append({
            "dtype": name,
            "size_MiB": sz,
            "size_vs_f32": (sz / f32_size) if (sz is not None and f32_size) else None,
            "top1_match_rate": s.get("top1_match_rate"),
            "teacher_token_match_rate": s.get("teacher_token_match_rate"),
            "topk_jaccard_mean": s.get("topk_jaccard_mean"),
            "logprob_rmse_intersection_mean": rmse,
            "rmse_vs_f32": (rmse / f32_rmse) if (rmse is not None and f32_rmse) else None,
            "delta_top1_vs_f32": s.get("top1_match_rate") - f32_top1,
            "delta_jaccard_vs_f32": s.get("topk_jaccard_mean") - f32_j,
        })

    payload = {"baseline": "F32", "rows": rows}
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== LoRA dtype ablation ===")
    print(f"{'dtype':<7} {'MiB':>10} {'size/F32':>10} {'Top1':>9} {'Jaccard':>10} {'RMSE':>10} {'RMSE/F32':>10}")
    for r in rows:
        print(
            f"{r['dtype']:<7} {fmt(r['size_MiB']):>10} {fmt(r['size_vs_f32']):>10} "
            f"{fmt(r['top1_match_rate']):>9} {fmt(r['topk_jaccard_mean']):>10} "
            f"{fmt(r['logprob_rmse_intersection_mean']):>10} {fmt(r['rmse_vs_f32']):>10}"
        )
    print("\nSaved:", args.out)

if __name__ == "__main__":
    main()