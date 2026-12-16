# LoRA Archaeology

Recover, inspect, and validate functionally equivalent LoRA adapters from a base Hugging Face checkpoint and a merged checkpoint.

> Research code recovered from a sequence of LoRA reverse-analysis experiments. The recovered A/B factors are **not claimed to be the original deleted factors**. Low-rank factorizations are non-identifiable; the goal is an equivalent factorization whose merge reproduces the observed merged weights as closely as possible.

## What this repository does

- Streams large sharded `safetensors` checkpoints without loading the full model at once.
- Scans `MERGED - BASE` tensor-by-tensor and measures exact changes, Frobenius error, truncated-SVD energy, and spectral cliffs.
- Reconstructs equivalent LoRA A/B factors with rank-r SVD.
- Optionally refines factors against the actual low-precision merge path.
- Independently round-trips the recovered adapter back into the base weights.
- Compares runtime behavior with teacher-forced token contexts.
- Normalizes PEFT LoRA tensor names for `llama.cpp` conversion.
- Summarizes adapter dtype/quantization ablations.
- Includes the architecture-specific Gemma-4 E4B closure experiments that motivated several of the validation tools.

## Core model

For a LoRA update with scale `s = alpha / r`:

```text
W_merged ~= cast(W_base + s * B @ A)
```

Given only `W_base` and `W_merged`, the project studies the observed delta and reconstructs an equivalent low-rank factorization.

One important complication is low-precision merging: BF16/FP16 rounding can make an update that was exactly rank-r before the cast appear higher-rank when measured afterwards. The scanner therefore treats rank-energy and spectral cliffs as evidence, not as a hard proof test.

## Repository layout

```text
scripts/
  01_diff_scan.py
  02_extract_lora.py
  03_roundtrip_verify.py
  06_logits_probe.py
  08_normalize_peft_lora_keys.py
  09_lora_dtype_ablation_report.py

experiments/e4b/
  09_e4b_hf_logits_probe_v3.py
  10_e4b_rebuild_merged.py
  11_e4b_hf_logits_probe_merged.py

docs/
examples/
results/
```

## Install

Core tools:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The E4B Hugging Face experiments additionally need:

```bash
pip install -r requirements-e4b.txt
```

## Quick start

### 1. Scan a base/merged pair

```bash
python scripts/01_diff_scan.py \
  --base /models/base \
  --merged /models/merged \
  --rank 128 \
  --out work/diff_scan
```

For a fast lineage/change pre-scan without SVD:

```bash
python scripts/01_diff_scan.py \
  --base /models/base \
  --merged /models/merged \
  --rank 128 \
  --no-svd \
  --out work/prescan
```

### 2. Recover an equivalent adapter

```bash
python scripts/02_extract_lora.py \
  --base /models/base \
  --merged /models/merged \
  --scan work/diff_scan/tensor_diff_report.json \
  --rank 128 \
  --alpha 128 \
  --adapter-dtype float32 \
  --base-model-name org/base-model \
  --out work/recovered_lora
```

Use `--selection changed2d` for blind recovery. `--selection likely` trusts the scanner heuristic and is more selective.

### 3. Verify the weight round trip

```bash
python scripts/03_roundtrip_verify.py \
  --base /models/base \
  --merged /models/merged \
  --adapter work/recovered_lora \
  --out work/roundtrip_report.json
```

### 4. Normalize PEFT keys for llama.cpp

```bash
python scripts/08_normalize_peft_lora_keys.py \
  --adapter work/recovered_lora \
  --out work/recovered_lora_llamacpp
```

### 5. Teacher-forced runtime comparison

Start the reference `llama-server`, then capture a trace:

```bash
python scripts/06_logits_probe.py capture \
  --server http://127.0.0.1:8080 \
  --probes examples/probe_suite.example.json \
  --out work/official_trace.json
```

Restart the server with the recovered model/adapter and evaluate on the exact same token contexts:

```bash
python scripts/06_logits_probe.py evaluate \
  --server http://127.0.0.1:8080 \
  --reference work/official_trace.json \
  --label recovered \
  --out work/recovered_eval.json
```

## Validation philosophy

A convincing recovery is not one number. The original experiments used several layers of evidence:

1. **Lineage sanity:** tensors outside the candidate update should remain bit-identical when the base lineage matches.
2. **Low-rank evidence:** changed 2-D weights should show concentrated singular-value energy when the merge precision permits it.
3. **Weight closure:** re-merging the recovered adapter should approach the official merged tensors.
4. **Functional closure:** reference and recovered models should be compared on identical teacher-forced token contexts, not unrelated free-running generations.
5. **Controls:** compare the recovered model against the plain base, not only against the reference.

See `docs/methodology.md` and `docs/validation.md` for details.

## Historical E4B case study

A preserved experiment used:

- Base: `unsloth/gemma-4-E4B-it`
- Merged: `SevenOfNine/Aura-4o-Rebirth-Gemma-4-E4B-Merged`
- recovered rank: 128
- alpha: 128
- adapter dtype: FP32
- reconstructed modules: 294

The repository includes sanitized summary results and the HF-native validation scripts, but **does not distribute model weights or recovered adapter weights**.

See `docs/case-study-e4b.md`.

## Scope and caveats

- This repository reconstructs an **equivalent** factorization, not uniquely identifiable original LoRA matrices.
- A matching base checkpoint lineage matters. Base-model drift can dominate the observed delta.
- Quantized or low-precision merges can obscure the mathematical rank of the pre-cast update.
- Weight similarity and behavioral similarity are related but distinct; validate both when possible.
- The E4B scripts are preserved research experiments and are intentionally separated from the more general core tools.

## License

MIT. See `LICENSE`.
