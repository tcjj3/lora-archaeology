#!/usr/bin/env python3
import argparse, json, shutil
from pathlib import Path
from safetensors.torch import load_file, save_file

FAMILIES = {
    "q": ".self_attn.q_proj.",
    "k": ".self_attn.k_proj.",
    "v": ".self_attn.v_proj.",
    "o": ".self_attn.o_proj.",
    "up": ".mlp.up_proj.",
    "gate": ".mlp.gate_proj.",
    "down": ".mlp.down_proj.",
}

def main():
    ap = argparse.ArgumentParser(description="Split a PEFT LoRA adapter into projection-family adapters.")
    ap.add_argument("--adapter-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()

    src = args.adapter_dir
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    model_file = src / "adapter_model.safetensors"
    config_file = src / "adapter_config.json"
    if not model_file.exists():
        raise SystemExit(f"missing {model_file}")
    if not config_file.exists():
        raise SystemExit(f"missing {config_file}")

    tensors = load_file(str(model_file), device="cpu")
    config = json.loads(config_file.read_text(encoding="utf-8"))

    assigned = set()
    report = {}

    for fam, needle in FAMILIES.items():
        subset = {k: v for k, v in tensors.items() if needle in k}
        fam_dir = out / fam
        fam_dir.mkdir(parents=True, exist_ok=True)

        # Keep only complete A/B module pairs.
        stems = {}
        for k in subset:
            if ".lora_A." in k:
                stem = k.replace(".lora_A.default.weight", "").replace(".lora_A.weight", "")
                stems.setdefault(stem, {})["A"] = k
            elif ".lora_B." in k:
                stem = k.replace(".lora_B.default.weight", "").replace(".lora_B.weight", "")
                stems.setdefault(stem, {})["B"] = k

        good_keys = []
        bad = []
        for stem, pair in stems.items():
            if "A" in pair and "B" in pair:
                good_keys += [pair["A"], pair["B"]]
            else:
                bad.append(stem)

        final = {k: subset[k] for k in good_keys}
        save_file(final, str(fam_dir / "adapter_model.safetensors"))

        cfg = dict(config)
        # Narrow target_modules when the config uses a list.
        if isinstance(cfg.get("target_modules"), list):
            module_name = {
                "q":"q_proj","k":"k_proj","v":"v_proj","o":"o_proj",
                "up":"up_proj","gate":"gate_proj","down":"down_proj"
            }[fam]
            cfg["target_modules"] = [module_name]
        (fam_dir / "adapter_config.json").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Copy common optional tokenizer/readme metadata if present.
        for name in ("README.md",):
            p = src / name
            if p.exists():
                shutil.copy2(p, fam_dir / name)

        assigned.update(final)
        report[fam] = {
            "tensor_count": len(final),
            "module_count": len(final)//2,
            "incomplete_modules": bad,
            "dir": str(fam_dir),
        }

    unassigned = sorted(set(tensors) - assigned)
    report["_total"] = {
        "source_tensor_count": len(tensors),
        "assigned_tensor_count": len(assigned),
        "unassigned_tensor_count": len(unassigned),
        "unassigned": unassigned,
    }
    (out / "split_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== LoRA family split ===")
    for fam in FAMILIES:
        r = report[fam]
        print(f"{fam:>4}: {r['module_count']:>3} modules / {r['tensor_count']:>3} tensors")
    print("unassigned:", len(unassigned))
    if unassigned:
        print("WARNING: inspect split_report.json before continuing.")
    print("report:", out / "split_report.json")

if __name__ == "__main__":
    main()