#!/usr/bin/env python3
r"""
05_prepare_llamacpp_lora.py

Prepare a recovered PEFT LoRA directory for llama.cpp conversion.

It copies:
  adapter_model.safetensors
  adapter_config.json

and rewrites base_model_name_or_path to a LOCAL HF base checkpoint path.
This avoids unnecessary HF downloads and makes convert_lora_to_gguf.py inspect
the exact base checkpoint used by the inverse-extraction experiment.

Usage:
  python 05_prepare_llamacpp_lora.py ^
    --adapter recovered_aura_full ^
    --base "E:\huggingface\SevenOfNine\Gemma-4-31B-It-Official" ^
    --out recovered_aura_full_llamacpp
"""

from __future__ import annotations
import argparse, json, shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, type=Path)
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    src_model = args.adapter / "adapter_model.safetensors"
    src_cfg = args.adapter / "adapter_config.json"

    if not src_model.exists():
        raise FileNotFoundError(src_model)
    if not src_cfg.exists():
        raise FileNotFoundError(src_cfg)
    if not (args.base / "config.json").exists():
        raise FileNotFoundError(args.base / "config.json")

    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_model, args.out / "adapter_model.safetensors")

    with src_cfg.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    cfg["base_model_name_or_path"] = str(args.base.resolve())

    with (args.out / "adapter_config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print("Prepared llama.cpp conversion directory:")
    print(args.out.resolve())
    print()
    print("base_model_name_or_path:")
    print(cfg["base_model_name_or_path"])


if __name__ == "__main__":
    main()
