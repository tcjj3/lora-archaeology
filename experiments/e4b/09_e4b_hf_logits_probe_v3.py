#!/usr/bin/env python3
"""
09_e4b_hf_logits_probe.py

HF-native functional closure test for recovered Gemma-4 E4B LoRA.

Compares, on identical teacher-forced token contexts:
  1) official Merged checkpoint (reference)
  2) plain Base checkpoint (control)
  3) Base + recovered PEFT LoRA (candidate)

The reference model greedily generates a short continuation for each probe.
All three models are then evaluated on exactly the same prompt + reference
continuation, so divergence in free-running generation cannot contaminate the
comparison.

Outputs per-state full-vocabulary metrics and aggregate improvement ratios.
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
    if emb is not None and hasattr(emb, "weight"):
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



def align_lora_adapter_devices(model, adapter_name: str = "recovered"):
    """Move every LoRA A/B module to the same device as its wrapped base layer.

    With Accelerate device_map="auto", adapters loaded *after* dispatch can
    remain on CPU even when their base Linear lives on CUDA. PEFT then fails
    at the first LoRA matmul with a CPU-vs-CUDA device mismatch.
    """
    try:
        from peft.tuners.lora.layer import LoraLayer
    except Exception as exc:
        raise RuntimeError(f"Could not import PEFT LoraLayer: {exc}") from exc

    moved = 0
    missing = []
    device_counts = {}

    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        if adapter_name not in module.lora_A or adapter_name not in module.lora_B:
            continue

        # Resolve the actual wrapped base layer and use its real parameter device.
        if hasattr(module, "get_base_layer"):
            base_layer = module.get_base_layer()
        else:
            base_layer = getattr(module, "base_layer", None)

        base_param = None
        if base_layer is not None:
            for p in base_layer.parameters(recurse=False):
                if p.device.type != "meta":
                    base_param = p
                    break
        if base_param is None:
            # Fallback to any non-meta parameter owned by the LoRA wrapper.
            for p in module.parameters():
                if p.device.type != "meta":
                    base_param = p
                    break

        if base_param is None:
            missing.append(name)
            continue

        dev = base_param.device
        module.lora_A[adapter_name].to(device=dev)
        module.lora_B[adapter_name].to(device=dev)

        # Do not coerce dtype here: recovered adapter is intentionally FP32.
        # Current PEFT casts LoRA input to the adapter weight dtype internally.
        device_counts[str(dev)] = device_counts.get(str(dev), 0) + 1
        moved += 1

    if missing:
        raise RuntimeError(
            "Could not determine base-layer device for LoRA modules: "
            + ", ".join(missing[:10])
        )

    # Hard verification: no active A/B tensor may disagree with its base device.
    bad = []
    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        if adapter_name not in module.lora_A or adapter_name not in module.lora_B:
            continue
        base_layer = module.get_base_layer() if hasattr(module, "get_base_layer") else module.base_layer
        bp = next((p for p in base_layer.parameters(recurse=False) if p.device.type != "meta"), None)
        if bp is None:
            continue
        a_dev = module.lora_A[adapter_name].weight.device
        b_dev = module.lora_B[adapter_name].weight.device
        if a_dev != bp.device or b_dev != bp.device:
            bad.append((name, str(bp.device), str(a_dev), str(b_dev)))

    if bad:
        sample = "\n".join(map(str, bad[:10]))
        raise RuntimeError(f"LoRA device alignment failed for {len(bad)} modules:\n{sample}")

    print(f"LoRA device alignment OK: {moved} modules")
    for dev, n in sorted(device_counts.items()):
        print(f"  {dev}: {n} LoRA modules")

    return device_counts

def free_model(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def render_prompt_ids(processor, messages: list) -> torch.Tensor:
    enc = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    # AutoProcessor returns transformers.BatchFeature for Gemma 4, not a plain
    # torch.Tensor. BatchFeature is mapping-like but is not necessarily a dict,
    # so never fall through and treat the whole object as input_ids.
    try:
        ids = enc["input_ids"]
    except (TypeError, KeyError):
        if torch.is_tensor(enc):
            ids = enc
        else:
            raise TypeError(
                f"Unexpected apply_chat_template return type: {type(enc)!r}; "
                "expected BatchFeature/mapping containing input_ids or Tensor"
            )

    if not torch.is_tensor(ids):
        ids = torch.as_tensor(ids)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    if ids.ndim != 2:
        raise RuntimeError(f"Unexpected input_ids shape: {tuple(ids.shape)}")

    return ids.to(dtype=torch.long, device="cpu")


@torch.inference_mode()
def selected_logits(model, full_ids_cpu: torch.Tensor, indices: List[int]) -> torch.Tensor:
    dev = model_input_device(model)
    ids = full_ids_cpu.to(dev)
    attn = torch.ones_like(ids, dtype=torch.long, device=dev)
    idx = torch.tensor(indices, dtype=torch.long, device=dev)

    out = model(
        input_ids=ids,
        attention_mask=attn,
        use_cache=False,
        logits_to_keep=idx,
        return_dict=True,
    )
    logits = out.logits

    # Current Gemma 4 returns only requested sequence positions when a tensor
    # is supplied to logits_to_keep. Keep a fallback for older builds.
    if logits.shape[1] == len(indices):
        picked = logits[0]
    elif logits.shape[1] == ids.shape[1]:
        picked = logits[0, idx]
    else:
        raise RuntimeError(
            f"Unexpected logits shape {tuple(logits.shape)} for "
            f"seq={ids.shape[1]} indices={len(indices)}"
        )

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
        # Context with prefix_len=p predicts reference token p from the last
        # context token at position prompt_len + p - 1.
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

    # Symmetric Jensen-Shannon divergence.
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
            "max": max(v),
        }

    lp_abs = [abs(float(r["next_logprob_error"])) for r in rows]
    out["abs_next_logprob_error"] = {
        "mean": float(sum(lp_abs) / len(lp_abs)),
        "median": pct(lp_abs, 0.5),
        "p95": pct(lp_abs, 0.95),
        "max": max(lp_abs),
    }
    out["argmax_agreement"] = sum(bool(r["argmax_same"]) for r in rows) / len(rows)
    return out


def ratio(a: float, b: float) -> float | None:
    if b == 0:
        return None
    return a / b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--probes", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("e4b_hf_logits_probe.json"))
    ap.add_argument("--generate-tokens", type=int, default=32)
    ap.add_argument("--prefix-positions", default="0,1,2,4,8,16,31")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow the probe to run without CUDA. This is extremely slow for E4B.",
    )
    args = ap.parse_args()

    print(f"torch: {torch.__version__}")
    print(f"torch.version.cuda: {torch.version.cuda}")
    print(f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda device: {torch.cuda.get_device_name(0)}")
    elif not args.allow_cpu:
        raise RuntimeError(
            "CUDA is not available in this Python environment. Refusing to run the E4B "
            "probe on CPU. Use a CUDA-enabled PyTorch environment, or pass --allow-cpu "
            "only if you intentionally want a very slow CPU run."
        )
    else:
        print("WARNING: CUDA is unavailable; CPU run explicitly allowed.")

    # Keep numerical policy fixed across all three passes.
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)

    probes = load_probes(args.probes)
    positions = parse_positions(args.prefix_positions)
    processor = AutoProcessor.from_pretrained(args.base)

    # 1) Official merged reference.
    merged = load_model(args.merged)
    cases = build_reference(
        merged, processor, probes,
        generate_tokens=args.generate_tokens,
        positions=positions,
    )

    # Persist reference contexts + logits so later experiments can reuse the
    # exact same teacher-forced states without regenerating them.
    cache_path = args.out.with_suffix(".reference.pt")
    torch.save(cases, cache_path)
    free_model(merged)

    # 2) Base control.
    base = load_model(args.base)
    base_rows = evaluate_model(base, cases, "base", args.topk)
    base_summary = summarize(base_rows)

    # 3) Same in-memory base + recovered adapter.
    print(f"\nLoading recovered adapter: {args.lora}")
    base.load_adapter(args.lora, adapter_name="recovered")
    base.set_adapter("recovered")
    align_lora_adapter_devices(base, "recovered")
    base.eval()
    recovered_rows = evaluate_model(base, cases, "recovered", args.topk)
    recovered_summary = summarize(recovered_rows)

    result = {
        "config": {
            "base": args.base,
            "merged": args.merged,
            "lora": args.lora,
            "probes": str(args.probes) if args.probes else "builtin",
            "generate_tokens": args.generate_tokens,
            "prefix_positions": positions,
            "topk": args.topk,
            "dtype": "bfloat16 base/merged; adapter as loaded by PEFT",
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

    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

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
    print("RECOVERED:")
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