#!/usr/bin/env python3
"""
11_e4b_hf_logits_probe_merged.py

HF-native functional closure test with NO live PEFT adapter.

Compares on identical teacher-forced contexts:
  1) official Aura Merged checkpoint (reference)
  2) plain Base checkpoint (control)
  3) offline Recovered-Merged checkpoint (candidate)

This removes PEFT/Accelerate adapter-hook placement from the experiment.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Gemma4ForConditionalGeneration


DEFAULT_PROBES = [
    {"id": "identity", "messages": [{"role": "user", "content": "Briefly introduce yourself."}]},
    {"id": "reasoning", "messages": [{"role": "user", "content": "If every glim is a tor and no tor is a vek, can any glim be a vek? Answer briefly."}]},
    {"id": "coding", "messages": [{"role": "user", "content": "In Python, write a one-line expression that flattens a list of lists."}]},
    {"id": "tone", "messages": [{"role": "user", "content": "I finally fixed a bug that wasted my whole afternoon. Respond naturally in one sentence."}]},
    {"id": "factual", "messages": [{"role": "user", "content": "What is the difference between TCP and UDP in two sentences?"}]},
    {"id": "creative", "messages": [{"role": "user", "content": "Write one vivid sentence about rain on a neon-lit street."}]},
]


def load_probes(path: Path | None) -> List[dict]:
    if path is None:
        return DEFAULT_PROBES
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, dict):
        obj = obj.get("probes", [])
    if not isinstance(obj, list) or not obj:
        raise ValueError("probe file must be a non-empty list or {'probes': [...]}")
    out = []
    for i, p in enumerate(obj):
        if "messages" not in p:
            raise ValueError(f"probe {i} missing messages")
        q = dict(p)
        q.setdefault("id", f"probe_{i:03d}")
        out.append(q)
    return out


def parse_positions(s: str) -> List[int]:
    vals = sorted(set(int(x.strip()) for x in s.split(",") if x.strip()))
    if not vals or vals[0] < 0:
        raise ValueError("prefix positions must be non-negative integers")
    return vals


def model_input_device(model) -> torch.device:
    emb = model.get_input_embeddings()
    if emb is not None and hasattr(emb, "weight") and emb.weight.device.type != "meta":
        return emb.weight.device
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path: str):
    print(f"Loading model: {path}")
    model = Gemma4ForConditionalGeneration.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    return model


def free_model(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def render_prompt_ids(processor, messages: list) -> torch.Tensor:
    enc = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
    )

    if hasattr(enc, "data") and "input_ids" in enc.data:
        ids = enc["input_ids"]
    elif isinstance(enc, dict):
        ids = enc["input_ids"]
    else:
        ids = enc

    if not torch.is_tensor(ids):
        ids = torch.tensor(ids, dtype=torch.long)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    if ids.ndim != 2:
        raise RuntimeError(f"Expected input_ids [batch, seq], got shape={tuple(ids.shape)}")
    return ids.long().cpu()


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
    picked = out.logits[0, indices, :]
    return picked.float().cpu()


@torch.inference_mode()
def build_reference(model, processor, probes: List[dict], generate_tokens: int, positions: List[int]):
    cases = []
    for i, p in enumerate(probes, 1):
        print(f"[ref {i}/{len(probes)}] {p['id']}")
        prompt_ids = render_prompt_ids(processor, p["messages"])
        prompt_len = int(prompt_ids.shape[1])
        dev = model_input_device(model)
        ids = prompt_ids.to(dev)
        attn = torch.ones_like(ids, dtype=torch.long, device=dev)

        gen = model.generate(
            input_ids=ids,
            attention_mask=attn,
            max_new_tokens=generate_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=getattr(processor.tokenizer, "pad_token_id", None),
            eos_token_id=getattr(processor.tokenizer, "eos_token_id", None),
        )
        gen_cpu = gen.detach().cpu()
        new_tokens = gen_cpu[0, prompt_len:]
        n_new = int(new_tokens.numel())
        if n_new == 0:
            raise RuntimeError(f"{p['id']}: reference generated zero tokens")

        use_pos = [x for x in positions if x < n_new]
        if (n_new - 1) not in use_pos:
            use_pos.append(n_new - 1)
        use_pos = sorted(set(use_pos))

        full_ids = torch.cat([prompt_ids, new_tokens.unsqueeze(0)], dim=1)
        logit_indices = [prompt_len + pos - 1 for pos in use_pos]
        ref_next = [int(new_tokens[pos].item()) for pos in use_pos]
        ref_logits = selected_logits(model, full_ids, logit_indices)

        cases.append({
            "id": p["id"],
            "messages": p["messages"],
            "tags": p.get("tags", []),
            "prompt_ids": prompt_ids,
            "prompt_len": prompt_len,
            "reference_tokens": new_tokens,
            "full_ids": full_ids,
            "prefix_positions": use_pos,
            "logit_indices": logit_indices,
            "reference_next_tokens": ref_next,
            "reference_logits": ref_logits,
        })
        print(f"    prompt={prompt_len} generated={n_new} states={len(use_pos)}")
    return cases


def state_metrics(ref: torch.Tensor, cand: torch.Tensor, next_token: int, topk: int) -> Dict[str, Any]:
    ref = ref.float()
    cand = cand.float()
    d = cand - ref

    ref_lp = F.log_softmax(ref, dim=-1)
    cand_lp = F.log_softmax(cand, dim=-1)
    ref_p = ref_lp.exp()

    kl_ref_cand = float(torch.sum(ref_p * (ref_lp - cand_lp)).item())

    log_m = torch.logaddexp(ref_lp, cand_lp) - math.log(2.0)
    js = 0.5 * torch.sum(ref_p * (ref_lp - log_m))
    cand_p = cand_lp.exp()
    js = js + 0.5 * torch.sum(cand_p * (cand_lp - log_m))

    k = min(topk, ref.numel())
    rt = torch.topk(ref, k).indices.tolist()
    ct = torch.topk(cand, k).indices.tolist()
    overlap = len(set(rt) & set(ct)) / max(1, k)

    return {
        "mae_logits": float(d.abs().mean().item()),
        "rmse_logits": float(torch.sqrt(torch.mean(d * d)).item()),
        "max_abs_logits": float(d.abs().max().item()),
        "cosine_logits": float(F.cosine_similarity(ref.unsqueeze(0), cand.unsqueeze(0)).item()),
        "kl_ref_to_candidate": kl_ref_cand,
        "js_divergence": float(js.item()),
        "argmax_same": bool(int(ref.argmax()) == int(cand.argmax())),
        "topk_overlap": float(overlap),
        "reference_next_token": int(next_token),
        "reference_next_logprob": float(ref_lp[next_token].item()),
        "candidate_next_logprob": float(cand_lp[next_token].item()),
        "next_logprob_error": float(cand_lp[next_token].item() - ref_lp[next_token].item()),
    }


def evaluate_model(model, cases, label: str, topk: int):
    rows = []
    print(f"\n=== Evaluating {label} ===")
    for ci, c in enumerate(cases, 1):
        cand = selected_logits(model, c["full_ids"], c["logit_indices"])
        for j, pos in enumerate(c["prefix_positions"]):
            m = state_metrics(
                c["reference_logits"][j],
                cand[j],
                c["reference_next_tokens"][j],
                topk,
            )
            rows.append({
                "probe_id": c["id"],
                "prefix_len": int(pos),
                **m,
            })
        print(f"[{ci}/{len(cases)}] {c['id']} states={len(c['prefix_positions'])}")
    return rows


def pct(values: List[float], q: float) -> float:
    x = torch.tensor(values, dtype=torch.float64)
    return float(torch.quantile(x, q).item())


def summarize(rows: List[dict]) -> dict:
    def vals(k):
        return [float(r[k]) for r in rows]

    out = {"state_count": len(rows)}
    for k in [
        "mae_logits", "rmse_logits", "max_abs_logits", "cosine_logits",
        "kl_ref_to_candidate", "js_divergence", "topk_overlap",
    ]:
        v = vals(k)
        out[k] = {
            "mean": float(sum(v) / len(v)),
            "median": pct(v, 0.5),
            "p95": pct(v, 0.95),
            "min": min(v),
            "max": max(v),
        }

    out["argmax_agreement"] = sum(bool(r["argmax_same"]) for r in rows) / len(rows)
    abs_lp = [abs(float(r["next_logprob_error"])) for r in rows]
    out["abs_next_logprob_error"] = {
        "mean": float(sum(abs_lp) / len(abs_lp)),
        "median": pct(abs_lp, 0.5),
        "p95": pct(abs_lp, 0.95),
        "min": min(abs_lp),
        "max": max(abs_lp),
    }
    return out


def ratio(a: float, b: float):
    if b == 0:
        return float("inf") if a > 0 else 1.0
    return a / b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--recovered-merged", required=True)
    ap.add_argument("--probes", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("e4b_hf_logits_probe_merged.json"))
    ap.add_argument("--generate-tokens", type=int, default=32)
    ap.add_argument("--prefix-positions", default="0,1,2,4,8,16,31")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument(
        "--reference-cache",
        type=Path,
        default=None,
        help="Reuse a .reference.pt created by the earlier probe and skip reloading "
             "the official Merged model.",
    )
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args()

    print(f"torch: {torch.__version__}")
    print(f"torch.version.cuda: {torch.version.cuda}")
    print(f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda device: {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = False
    elif not args.allow_cpu:
        raise RuntimeError("CUDA unavailable; refusing slow E4B CPU run.")

    torch.set_grad_enabled(False)

    probes = load_probes(args.probes)
    positions = parse_positions(args.prefix_positions)
    processor = AutoProcessor.from_pretrained(args.base)

    # 1) Build or reuse official reference.
    if args.reference_cache is not None:
        cache_path = args.reference_cache
        print("Loading reference cache:", cache_path)
        cases = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        merged = load_model(args.merged)
        cases = build_reference(
            merged, processor, probes,
            generate_tokens=args.generate_tokens,
            positions=positions,
        )
        cache_path = args.out.with_suffix(".reference.pt")
        torch.save(cases, cache_path)
        free_model(merged)

    # 2) Base control.
    base = load_model(args.base)
    base_rows = evaluate_model(base, cases, "base", args.topk)
    base_summary = summarize(base_rows)
    free_model(base)

    # Write a progress checkpoint before candidate evaluation.
    progress = {
        "base_summary": base_summary,
        "base_states": base_rows,
        "reference_cache": str(cache_path),
    }
    args.out.with_suffix(".base_progress.json").write_text(
        json.dumps(progress, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 3) Offline recovered merged model.
    recovered = load_model(args.recovered_merged)
    recovered_rows = evaluate_model(recovered, cases, "recovered_merged", args.topk)
    recovered_summary = summarize(recovered_rows)
    free_model(recovered)

    result = {
        "config": {
            "base": args.base,
            "merged": args.merged,
            "recovered_merged": args.recovered_merged,
            "probes": str(args.probes) if args.probes else "builtin",
            "generate_tokens": args.generate_tokens,
            "prefix_positions": positions,
            "topk": args.topk,
            "dtype": "bfloat16 checkpoints; no live PEFT adapter",
        },
        "base_summary": base_summary,
        "recovered_summary": recovered_summary,
        "improvement": {
            "kl_base_over_recovered": ratio(
                base_summary["kl_ref_to_candidate"]["mean"],
                recovered_summary["kl_ref_to_candidate"]["mean"],
            ),
            "js_base_over_recovered": ratio(
                base_summary["js_divergence"]["mean"],
                recovered_summary["js_divergence"]["mean"],
            ),
            "rmse_base_over_recovered": ratio(
                base_summary["rmse_logits"]["mean"],
                recovered_summary["rmse_logits"]["mean"],
            ),
            "next_logprob_abs_error_base_over_recovered": ratio(
                base_summary["abs_next_logprob_error"]["mean"],
                recovered_summary["abs_next_logprob_error"]["mean"],
            ),
        },
        "base_states": base_rows,
        "recovered_states": recovered_rows,
        "reference_cache": str(cache_path),
    }

    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== SUMMARY ===")
    print("states:", base_summary["state_count"])
    print()
    print("BASE:")
    print(f"  KL mean       : {base_summary['kl_ref_to_candidate']['mean']:.6e}")
    print(f"  JS mean       : {base_summary['js_divergence']['mean']:.6e}")
    print(f"  logits RMSE   : {base_summary['rmse_logits']['mean']:.6e}")
    print(f"  argmax agree  : {base_summary['argmax_agreement']:.4%}")
    print(f"  top{args.topk} overlap : {base_summary['topk_overlap']['mean']:.4%}")
    print()
    print("RECOVERED-MERGED:")
    print(f"  KL mean       : {recovered_summary['kl_ref_to_candidate']['mean']:.6e}")
    print(f"  JS mean       : {recovered_summary['js_divergence']['mean']:.6e}")
    print(f"  logits RMSE   : {recovered_summary['rmse_logits']['mean']:.6e}")
    print(f"  argmax agree  : {recovered_summary['argmax_agreement']:.4%}")
    print(f"  top{args.topk} overlap : {recovered_summary['topk_overlap']['mean']:.4%}")
    print()
    print("IMPROVEMENT (BASE error / RECOVERED error; >1 is better):")
    for k, v in result["improvement"].items():
        print(f"  {k}: {v}")
    print()
    print("JSON:", args.out)
    print("reference cache:", cache_path)


if __name__ == "__main__":
    main()