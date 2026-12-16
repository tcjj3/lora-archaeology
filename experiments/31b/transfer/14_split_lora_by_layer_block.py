# 14_split_lora_by_layer_block.py
import argparse
import json
import re
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file


BLOCKS = [
    ("L00_09", 0, 9),
    ("L10_19", 10, 19),
    ("L20_29", 20, 29),
    ("L30_39", 30, 39),
    ("L40_49", 40, 49),
    ("L50_59", 50, 59),
]

LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    src = Path(args.adapter_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model_file = src / "adapter_model.safetensors"
    if not model_file.exists():
        raise FileNotFoundError(model_file)

    tensors = load_file(str(model_file), device="cpu")

    split = {name: {} for name, _, _ in BLOCKS}
    unassigned = []

    for key, tensor in tensors.items():
        m = LAYER_RE.search(key)
        if not m:
            unassigned.append(key)
            continue

        layer = int(m.group(1))

        found = False
        for name, lo, hi in BLOCKS:
            if lo <= layer <= hi:
                split[name][key] = tensor
                found = True
                break

        if not found:
            unassigned.append(key)

    report = {
        "source": str(src),
        "blocks": {},
        "unassigned_count": len(unassigned),
        "unassigned": unassigned,
    }

    for name, lo, hi in BLOCKS:
        dst = out / name
        dst.mkdir(parents=True, exist_ok=True)

        save_file(split[name], str(dst / "adapter_model.safetensors"))

        cfg = src / "adapter_config.json"
        if cfg.exists():
            shutil.copy2(cfg, dst / "adapter_config.json")

        report["blocks"][name] = {
            "layers": [lo, hi],
            "tensor_count": len(split[name]),
            "module_count_estimate": len(split[name]) // 2,
        }

        print(
            f"{name}: layers {lo:02d}-{hi:02d}  "
            f"{len(split[name]) // 2} modules / "
            f"{len(split[name])} tensors"
        )

    with open(out / "split_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print()
    print("unassigned:", len(unassigned))
    print("report:", out / "split_report.json")


if __name__ == "__main__":
    main()
