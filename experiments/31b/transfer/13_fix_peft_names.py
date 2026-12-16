#!/usr/bin/env python3
import argparse
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

def normalize_key(k: str) -> str:
    k2 = k.replace(".lora_A.default.weight", ".lora_A.weight")
    k2 = k2.replace(".lora_B.default.weight", ".lora_B.weight")
    return k2

def main():
    ap = argparse.ArgumentParser(
        description="Normalize PEFT LoRA tensor names for llama.cpp convert_lora_to_gguf.py"
    )
    ap.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Root containing family dirs (q/k/v/o/up/gate/down)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Show changes without rewriting files",
    )
    args = ap.parse_args()

    files = sorted(args.root.rglob("adapter_model.safetensors"))
    if not files:
        raise SystemExit(f"No adapter_model.safetensors found under {args.root}")

    total_changed = 0
    total_tensors = 0

    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            metadata = f.metadata()
            tensors = {k: f.get_tensor(k) for k in f.keys()}

        renamed = {}
        changed = 0

        for old, tensor in tensors.items():
            new = normalize_key(old)
            if new != old:
                changed += 1
            if new in renamed:
                raise RuntimeError(
                    f"Name collision in {path}: {old!r} -> {new!r}"
                )
            renamed[new] = tensor

        total_tensors += len(tensors)
        total_changed += changed
        print(f"{path}: tensors={len(tensors)} renamed={changed}")

        if not args.dry_run and changed:
            tmp = path.with_suffix(path.suffix + ".tmp")
            save_file(renamed, str(tmp), metadata=metadata)
            tmp.replace(path)

    print()
    print("=== DONE ===")
    print("files:", len(files))
    print("tensors:", total_tensors)
    print("renamed:", total_changed)

    if args.dry_run:
        print("dry-run only; no files changed")
    else:
        print("llama.cpp-compatible LoRA names written in place")

if __name__ == "__main__":
    main()