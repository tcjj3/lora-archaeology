#!/usr/bin/env python3
"""
12_e4b_transfer_rebuild.py

Apply the recovered E4B Aura LoRA update to a different, shape-compatible
Gemma-4 E4B checkpoint and write a standalone HF merged checkpoint.

Default use case:
  source LoRA recovered from:
    unsloth/gemma-4-E4B-it -> Aura-4o-Rebirth-Gemma-4-E4B-Merged
  target base:
    unsloth/gemma-4-E4B

Supports optional per-family scales for:
  q, k, v, o, up, gate, down
"""

from __future__ import annotations
import argparse, gc, json, shutil
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FAMILIES = ("q", "k", "v", "o", "up", "gate", "down")


def family_from_key(key: str) -> str | None:
    for fam in FAMILIES:
        if fam in ("q", "k", "v", "o"):
            needle = f".self_attn.{fam}_proj.weight"
        else:
            needle = f".mlp.{fam}_proj.weight"
        if key.endswith(needle):
            return fam
    return None


def parse_scales(s: str | None) -> dict:
    out = {k: 1.0 for k in FAMILIES}
    if not s:
        return out
    obj = json.loads(s)
    for k, v in obj.items():
        if k not in out:
            raise ValueError(f"Unknown family {k!r}; expected one of {FAMILIES}")
        out[k] = float(v)
    return out


def weight_files(model_dir: Path) -> List[Path]:
    idx = model_dir / "model.safetensors.index.json"
    if idx.exists():
        obj = json.loads(idx.read_text(encoding="utf-8"))
        names, seen = [], set()
        for fn in obj["weight_map"].values():
            if fn not in seen:
                seen.add(fn); names.append(fn)
        return [model_dir / x for x in names]
    single = model_dir / "model.safetensors"
    if single.exists():
        return [single]
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors under {model_dir}")
    return files


def copy_nonweights(src: Path, dst: Path):
    for p in src.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(src)
        if p.suffix == ".safetensors" or p.name == "model.safetensors.index.json":
            continue
        if any(x in {".git", ".cache"} for x in rel.parts):
            continue
        q = dst / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, q)


def adapter_pair(weight_key: str, keys: set[str]) -> Tuple[str, str] | None:
    if not weight_key.endswith(".weight"):
        return None
    module = weight_key[:-7]
    prefix = f"base_model.model.{module}"
    for a, b in [
        (f"{prefix}.lora_A.default.weight", f"{prefix}.lora_B.default.weight"),
        (f"{prefix}.lora_A.weight", f"{prefix}.lora_B.weight"),
    ]:
        if a in keys and b in keys:
            return a, b
    return None


def nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def flush(out_dir, bucket, names, shards, tmp_map):
    if not bucket:
        return
    name = f"model-{len(shards)+1:05d}.safetensors"
    path = out_dir / name
    save_file(bucket, str(path), metadata={"format": "pt"})
    shards.append(path)
    for k in names:
        tmp_map[k] = name
    bucket.clear(); names.clear()
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-base", required=True, type=Path)
    ap.add_argument("--adapter", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--alpha", type=float, default=128.0)
    ap.add_argument("--family-scales", default=None,
                    help='JSON, e.g. {"q":1,"k":1,"v":1,"o":1,"up":1,"gate":1,"down":1}')
    ap.add_argument("--max-shard-gb", type=float, default=1.5)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    base = args.target_base.resolve()
    adapter_dir = args.adapter.resolve()
    out = args.out.resolve()
    scales = parse_scales(args.family_scales)
    global_scale = float(args.alpha) / float(args.rank)

    if out.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out} exists; use --overwrite")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    copy_nonweights(base, out)

    adapter_path = adapter_dir / "adapter_model.safetensors"
    files = weight_files(base)

    print("Target base:", base)
    print("Adapter:", adapter_path)
    print("Global scale:", global_scale)
    print("Family scales:", json.dumps(scales, sort_keys=True))
    print("Input shards:", len(files))

    max_bytes = int(args.max_shard_gb * 1024**3)
    bucket, bucket_names, bucket_bytes = {}, [], 0
    shards, tmp_map = [], {}
    reconstructed = []
    family_counts = {k: 0 for k in FAMILIES}
    total_tensors = total_size = 0

    with safe_open(str(adapter_path), framework="pt", device="cpu") as af:
        akeys = set(af.keys())

        for si, f in enumerate(files, 1):
            print(f"\n[{si}/{len(files)}] {f.name}")
            with safe_open(str(f), framework="pt", device="cpu") as bf:
                ks = list(bf.keys())
                for i, key in enumerate(ks, 1):
                    w = bf.get_tensor(key)
                    pair = adapter_pair(key, akeys)
                    fam = family_from_key(key)

                    if pair is not None:
                        if fam is None:
                            raise RuntimeError(f"LoRA pair found but family unknown: {key}")
                        A = af.get_tensor(pair[0]).float()
                        B = af.get_tensor(pair[1]).float()
                        if tuple(w.shape) != (B.shape[0], A.shape[1]):
                            raise RuntimeError(
                                f"Shape mismatch {key}: W={tuple(w.shape)}, "
                                f"A={tuple(A.shape)}, B={tuple(B.shape)}"
                            )
                        delta = torch.matmul(B, A)
                        eff_scale = global_scale * scales[fam]
                        if eff_scale != 1.0:
                            delta.mul_(eff_scale)
                        out_t = (w.float() + delta).to(w.dtype).contiguous()
                        reconstructed.append(key)
                        family_counts[fam] += 1
                        del A, B, delta
                    else:
                        out_t = w.contiguous()

                    nb = nbytes(out_t)
                    if bucket and bucket_bytes + nb > max_bytes:
                        flush(out, bucket, bucket_names, shards, tmp_map)
                        bucket_bytes = 0
                    bucket[key] = out_t
                    bucket_names.append(key)
                    bucket_bytes += nb
                    total_size += nb
                    total_tensors += 1

                    if i % 100 == 0 or i == len(ks):
                        print(f"  {i}/{len(ks)} tensors reconstructed={len(reconstructed)}")

    flush(out, bucket, bucket_names, shards, tmp_map)
    n = len(shards)

    if n == 1:
        old = shards[0]
        new = out / "model.safetensors"
        old_name = old.name
        old.rename(new)
        final_map = {k: new.name for k, v in tmp_map.items() if v == old_name}
    else:
        rename = {}
        for i, old in enumerate(shards, 1):
            new_name = f"model-{i:05d}-of-{n:05d}.safetensors"
            rename[old.name] = new_name
            old.rename(out / new_name)
        final_map = {k: rename[v] for k, v in tmp_map.items()}
        index = {"metadata": {"total_size": int(total_size)}, "weight_map": final_map}
        (out / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2), encoding="utf-8"
        )

    manifest = {
        "target_base": str(base),
        "adapter": str(adapter_dir),
        "out": str(out),
        "rank": args.rank,
        "alpha": args.alpha,
        "global_scale": global_scale,
        "family_scales": scales,
        "tensor_count": total_tensors,
        "reconstructed_module_count": len(reconstructed),
        "family_counts": family_counts,
        "output_shard_count": n,
        "total_size_bytes": total_size,
    }
    (out / "transfer_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print("\n=== DONE ===")
    print("total tensors:", total_tensors)
    print("reconstructed modules:", len(reconstructed))
    print("family counts:", family_counts)
    print("output shards:", n)
    print("output:", out)
    if len(reconstructed) != 294:
        print("WARNING: expected 294 reconstructed checkpoint matrices.")


if __name__ == "__main__":
    main()