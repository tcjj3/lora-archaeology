#!/usr/bin/env python3
"""
10_e4b_rebuild_merged.py

Offline reconstruction of a standalone Gemma-4 E4B merged checkpoint from:
  - Base checkpoint
  - recovered raw LoRA adapter (the 294-module archaeological adapter)

This deliberately avoids PEFT live-loading / Accelerate hook interactions.
For each base weight with recovered LoRA factors:
    W_recovered = cast_to_original_dtype(W_base.float() + (alpha/r) * B@A)

All other tensors are copied exactly.

The output is written as normal Hugging Face safetensors shards plus
model.safetensors.index.json, so it can be loaded exactly like a regular model.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def base_weight_files(base_dir: Path) -> List[Path]:
    idx = base_dir / "model.safetensors.index.json"
    if idx.exists():
        obj = json.loads(idx.read_text(encoding="utf-8"))
        names = []
        seen = set()
        for fn in obj["weight_map"].values():
            if fn not in seen:
                seen.add(fn)
                names.append(fn)
        return [base_dir / x for x in names]

    single = base_dir / "model.safetensors"
    if single.exists():
        return [single]

    files = sorted(base_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors weights found under {base_dir}")
    return files


def copy_non_weight_files(src: Path, dst: Path):
    for p in src.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(src)

        # Don't copy old weights/index/cache/git internals.
        if p.suffix == ".safetensors":
            continue
        if p.name == "model.safetensors.index.json":
            continue
        if any(part in {".git", ".cache"} for part in rel.parts):
            continue

        q = dst / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, q)


def adapter_pair_keys(weight_key: str, adapter_keys: set[str]) -> Tuple[str, str] | None:
    if not weight_key.endswith(".weight"):
        return None

    module_path = weight_key[:-len(".weight")]
    prefix = f"base_model.model.{module_path}"

    candidates = [
        (
            f"{prefix}.lora_A.default.weight",
            f"{prefix}.lora_B.default.weight",
        ),
        (
            f"{prefix}.lora_A.weight",
            f"{prefix}.lora_B.weight",
        ),
    ]

    for a, b in candidates:
        if a in adapter_keys and b in adapter_keys:
            return a, b
    return None


def tensor_nbytes(x: torch.Tensor) -> int:
    return int(x.numel() * x.element_size())


def flush_bucket(
    out_dir: Path,
    bucket: Dict[str, torch.Tensor],
    bucket_names: List[str],
    temp_shards: List[Path],
    temp_weight_map: Dict[str, str],
):
    if not bucket:
        return

    shard_id = len(temp_shards) + 1
    temp_name = f"model-{shard_id:05d}.safetensors"
    temp_path = out_dir / temp_name

    save_file(
        bucket,
        str(temp_path),
        metadata={"format": "pt"},
    )

    temp_shards.append(temp_path)
    for name in bucket_names:
        temp_weight_map[name] = temp_name

    bucket.clear()
    bucket_names.clear()
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--adapter", required=True, type=Path,
                    help="RAW recovered adapter directory containing all 294 modules")
    ap.add_argument("--template", type=Path, default=None,
                    help="Directory whose non-weight files/configs are copied. "
                         "Use the official Merged directory for exact runtime metadata.")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--alpha", type=float, default=128.0)
    ap.add_argument("--max-shard-gb", type=float, default=1.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="Device used only for LoRA B@A reconstruction; output tensors are written from CPU")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    base_dir = args.base.resolve()
    adapter_dir = args.adapter.resolve()
    template_dir = (args.template or args.base).resolve()
    out_dir = args.out.resolve()

    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{out_dir} already exists. Pass --overwrite to replace it."
            )
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    copy_non_weight_files(template_dir, out_dir)

    adapter_path = adapter_dir / "adapter_model.safetensors"
    if not adapter_path.exists():
        raise FileNotFoundError(adapter_path)

    scale = float(args.alpha) / float(args.rank)
    max_shard_bytes = int(args.max_shard_gb * (1024 ** 3))

    base_files = base_weight_files(base_dir)
    print("Base shards:", len(base_files))
    print("Adapter:", adapter_path)
    print("Scale:", scale)
    print("Output:", out_dir)
    print("Max shard GiB:", args.max_shard_gb)
    print("Reconstruction device:", args.device)

    bucket: Dict[str, torch.Tensor] = {}
    bucket_names: List[str] = []
    bucket_bytes = 0
    temp_shards: List[Path] = []
    temp_weight_map: Dict[str, str] = {}

    reconstructed_modules = []
    total_tensors = 0
    total_size = 0

    with safe_open(str(adapter_path), framework="pt", device="cpu") as af:
        adapter_keys = set(af.keys())

        for shard_i, base_file in enumerate(base_files, 1):
            print(f"\n[{shard_i}/{len(base_files)}] {base_file.name}")
            with safe_open(str(base_file), framework="pt", device="cpu") as bf:
                keys = list(bf.keys())
                for i, key in enumerate(keys, 1):
                    w = bf.get_tensor(key)
                    pair = adapter_pair_keys(key, adapter_keys)

                    if pair is not None:
                        a_key, b_key = pair
                        dev = torch.device(args.device)
                        A = af.get_tensor(a_key).to(device=dev, dtype=torch.float32)
                        B = af.get_tensor(b_key).to(device=dev, dtype=torch.float32)

                        if B.shape[1] != A.shape[0]:
                            raise RuntimeError(
                                f"{key}: incompatible LoRA shapes B={tuple(B.shape)} "
                                f"A={tuple(A.shape)}"
                            )
                        if tuple(w.shape) != (B.shape[0], A.shape[1]):
                            raise RuntimeError(
                                f"{key}: weight={tuple(w.shape)} but B@A="
                                f"({B.shape[0]}, {A.shape[1]})"
                            )

                        # Match the scientific roundtrip used by extraction:
                        # FP32 base + FP32 LoRA delta -> cast back to base dtype.
                        delta = torch.matmul(B, A)
                        if scale != 1.0:
                            delta.mul_(scale)
                        w_fp32 = w.to(device=dev, dtype=torch.float32)
                        out_tensor = (w_fp32 + delta).to(dtype=w.dtype, device="cpu").contiguous()

                        reconstructed_modules.append({
                            "weight_key": key,
                            "adapter_A_key": a_key,
                            "adapter_B_key": b_key,
                            "shape": list(w.shape),
                            "dtype": str(w.dtype),
                        })

                        del A, B, delta, w_fp32
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                    else:
                        out_tensor = w.contiguous()

                    nbytes = tensor_nbytes(out_tensor)

                    if bucket and bucket_bytes + nbytes > max_shard_bytes:
                        flush_bucket(
                            out_dir, bucket, bucket_names,
                            temp_shards, temp_weight_map,
                        )
                        bucket_bytes = 0

                    bucket[key] = out_tensor
                    bucket_names.append(key)
                    bucket_bytes += nbytes
                    total_size += nbytes
                    total_tensors += 1

                    if i % 100 == 0 or i == len(keys):
                        print(
                            f"  {i}/{len(keys)} tensors, "
                            f"reconstructed={len(reconstructed_modules)}"
                        )

            gc.collect()

    if bucket:
        flush_bucket(
            out_dir, bucket, bucket_names,
            temp_shards, temp_weight_map,
        )

    # Rename temporary shard filenames now that total shard count is known.
    final_weight_map = {}
    n_shards = len(temp_shards)

    if n_shards == 1:
        old = temp_shards[0]
        new = out_dir / "model.safetensors"
        old.rename(new)
        old_name = old.name
        for k, v in temp_weight_map.items():
            if v != old_name:
                raise RuntimeError("Internal shard map mismatch")
            final_weight_map[k] = new.name
    else:
        rename_map = {}
        for i, old in enumerate(temp_shards, 1):
            new_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
            new = out_dir / new_name
            rename_map[old.name] = new_name
            old.rename(new)

        for k, v in temp_weight_map.items():
            final_weight_map[k] = rename_map[v]

        index = {
            "metadata": {"total_size": int(total_size)},
            "weight_map": final_weight_map,
        }
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2),
            encoding="utf-8",
        )

    manifest = {
        "base": str(base_dir),
        "adapter": str(adapter_dir),
        "template": str(template_dir),
        "out": str(out_dir),
        "rank": args.rank,
        "alpha": args.alpha,
        "scale": scale,
        "tensor_count": total_tensors,
        "reconstructed_module_count": len(reconstructed_modules),
        "output_shard_count": n_shards,
        "total_size_bytes": total_size,
        "reconstructed_modules": reconstructed_modules,
    }
    (out_dir / "rebuild_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n=== DONE ===")
    print("total tensors:", total_tensors)
    print("reconstructed modules:", len(reconstructed_modules))
    print("output shards:", n_shards)
    print("output:", out_dir)
    print("manifest:", out_dir / "rebuild_manifest.json")

    if len(reconstructed_modules) != 294:
        print(
            "WARNING: expected 294 recovered checkpoint matrices for this E4B experiment, "
            f"but reconstructed {len(reconstructed_modules)}."
        )


if __name__ == "__main__":
    main()