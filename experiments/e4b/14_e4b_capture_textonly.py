#!/usr/bin/env python3
from __future__ import annotations
import argparse, gc
from pathlib import Path
import torch
from transformers import Gemma4ForConditionalGeneration

def hook_device(module):
    hook = getattr(module, "_hf_hook", None)
    dev = getattr(hook, "execution_device", None)
    if dev is not None:
        return torch.device(dev)
    w = getattr(module, "weight", None)
    if w is not None and getattr(w, "device", None) is not None and w.device.type != "meta":
        return w.device
    for p in module.parameters(recurse=False):
        if p.device.type != "meta":
            return p.device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def load_model(path: str):
    print("Loading:", path)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    text = model.model.language_model
    print("hf_device_map:", getattr(model, "hf_device_map", None))
    print("embed_tokens weight:", text.embed_tokens.weight.device)
    print("embed_tokens execution:", hook_device(text.embed_tokens))
    print("lm_head weight:", model.lm_head.weight.device)
    print("lm_head execution:", hook_device(model.lm_head))
    return model

@torch.inference_mode()
def textonly_selected_logits(model, full_ids: torch.Tensor, indices: list[int]) -> torch.Tensor:
    text = model.model.language_model
    dev = hook_device(text.embed_tokens)
    ids = full_ids.to(dev)
    attn = torch.ones_like(ids, dtype=torch.long, device=dev)
    outputs = text(
        input_ids=ids,
        attention_mask=attn,
        use_cache=False,
        return_dict=True,
    )
    hidden = outputs.last_hidden_state
    logits = model.lm_head(hidden)
    softcap = getattr(model.config.text_config, "final_logit_softcapping", None)
    if softcap is not None:
        softcap = float(softcap)
        logits = torch.tanh(logits / softcap) * softcap
    return logits[0, indices, :].float().cpu()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--reference-cache", required=True, type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    print("torch:", torch.__version__)
    print("cuda build:", torch.version.cuda)
    print("cuda:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    print("gpu:", torch.cuda.get_device_name(0))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)

    cases = torch.load(args.reference_cache, map_location="cpu", weights_only=False)
    model = load_model(args.model)

    captured = []
    for i, c in enumerate(cases, 1):
        z = textonly_selected_logits(model, c["full_ids"], c["logit_indices"])
        captured.append({
            "id": c["id"],
            "prefix_positions": [int(x) for x in c["prefix_positions"]],
            "logit_indices": [int(x) for x in c["logit_indices"]],
            "logits": z,
        })
        print(f"[{i}/{len(cases)}] {c['id']} states={z.shape[0]} vocab={z.shape[1]}")

    torch.save({
        "label": args.label,
        "model": args.model,
        "reference_cache": str(args.reference_cache),
        "forward": "model.model.language_model -> lm_head -> final_logit_softcapping",
        "cases": captured,
    }, args.out)

    print("\n=== DONE ===")
    print("label:", args.label)
    print("cases:", len(captured))
    print("states:", sum(x["logits"].shape[0] for x in captured))
    print("out:", args.out)

    del model
    gc.collect()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()