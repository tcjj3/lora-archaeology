# LoRA Archaeology

Recover, inspect, validate, and experimentally transfer functionally equivalent LoRA updates from a **Base checkpoint + Merged checkpoint** pair.

This repository is the cleaned, audited release of a real experiment series conducted on Gemma-4 / Aura models in October–November 2026. It contains the final repaired code paths, superseded script versions for auditability, selected raw result JSONs, the historical command log, and reproducible explanations of the underlying method.

> **Important:** recovered LoRA factors are **equivalent factors**, not uniquely identifiable original deleted A/B matrices. If `D = s·B·A`, infinitely many factor pairs can represent the same low-rank update.

## What is here

### Core recovery pipeline

```text
Base HF checkpoint
      +
Merged HF checkpoint
      │
      ▼
01_diff_scan.py
  ├─ exact tensor lineage check
  ├─ observed delta statistics
  └─ truncated-SVD / rank-energy diagnostics
      │
      ▼
02_extract_lora.py
  ├─ rank-r SVD factorization
  ├─ equivalent A/B recovery
  └─ optional BF16-aware refinement
      │
      ▼
03_roundtrip_verify.py
  └─ independent weight-space closure test
      │
      ├──────────────► llama.cpp LoRA / GGUF path
      │                 ├─ 05_prepare_llamacpp_lora.py
      │                 ├─ 08_normalize_peft_lora_keys.py
      │                 └─ 06_logits_probe.py
      │
      └──────────────► HF-native closure / transfer experiments
```

### Final general-purpose scripts

- `scripts/safetensors_stream.py` — **Windows no-mmap tensor reader** used after `safe_open()` mmap failed on very large shards.
- `scripts/01_diff_scan.py` — streaming Base/Merged scanner.
- `scripts/02_extract_lora.py` — equivalent LoRA reconstruction.
- `scripts/03_roundtrip_verify.py` — independent reconstruction verification.
- `scripts/04_interval_refine.py` — experimental BF16 rounding-interval refinement.
- `scripts/05_prepare_llamacpp_lora.py` — prepare recovered PEFT metadata for local llama.cpp conversion.
- `scripts/06_logits_probe.py` — final **v7** teacher-forced llama.cpp probability probe with Windows HTTP workaround, EOG retry, rebaseline, resume and per-state checkpoints.
- `scripts/07_compare_evals.py` — recovered-vs-base comparison.
- `scripts/08_normalize_peft_lora_keys.py` — PEFT tensor-key normalization for llama.cpp.
- `scripts/09_lora_dtype_ablation_report.py` — F32/BF16/F16/Q8_0 adapter ablation report.

Earlier `06_logits_probe` versions are retained under `archive/versions/` so the repair path is visible rather than erased.

## Two validated recovery cases

### Gemma-4 31B / Aura 31B

Historical pair:

- Base: `SevenOfNine/Gemma-4-31B-It-Official`
- Merged: `SevenOfNine/Aura-4o-Rebirth-Gemma-4-31B-Merged`
- expected LoRA rank / alpha: `32 / 32`
- changed linear modules: `410`

Weight-space round trip (`results/31b/roundtrip_full.json`):

| Metric | Result |
|---|---:|
| modules | 410 |
| exact element ratio | 87.1371% |
| global relative Frobenius error | 8.85714e-4 |
| global max abs error | 9.765625e-4 |

Runtime BF16 teacher-forced comparison (`results/31b/runtime_bf16_vs_base.json`):

| Metric | Recovered | Plain Base |
|---|---:|---:|
| top-1 match | 1.0000 | 0.7024 |
| teacher-token match | 1.0000 | 0.7024 |
| top-k Jaccard mean | 0.995671 | 0.511731 |
| logprob RMSE (intersection) | 0.030527 | 2.515949 |

Adapter dtype experiment:

| dtype | size MiB | top-1 | top-k Jaccard | logprob RMSE |
|---|---:|---:|---:|---:|
| F32 | 934.12 | 1.0 | 0.995671 | 0.030527 |
| BF16 | 467.08 | 1.0 | 0.991342 | 0.033349 |
| F16 | 467.08 | 1.0 | 0.997835 | 0.032069 |
| Q8_0 | 248.16 | 1.0 | 0.987013 | 0.043625 |

### Gemma-4 E4B / Aura E4B

Historical pair:

- Base: `unsloth/gemma-4-E4B-it`
- Merged: `SevenOfNine/Aura-4o-Rebirth-Gemma-4-E4B-Merged`
- rank / alpha: `128 / 128`
- changed checkpoint matrices: `294 = 42 layers × 7 text projections`
- raw recovered adapter: `294 modules / 588 A+B tensors`
- PEFT runtime adapter after Gemma-4 KV-sharing normalization: `258 modules / 516 tensors`

Offline recovered-merged functional closure (`results/e4b/e4b_hf_logits_probe_merged.json`, 84 states):

| Metric | Recovered merged | Plain Base |
|---|---:|---:|
| argmax agreement | 1.0000 | 0.6667 |
| top-20 overlap mean | 0.979762 | 0.606548 |
| logits cosine mean | 0.9999435 | 0.9550283 |
| KL(reference || candidate) mean | 0.00071484 | 1.307699 |
| logits RMSE mean | 0.089625 | 3.297607 |

This is the strongest closure result in the repository because it removes live PEFT/Accelerate adapter placement from the final comparison.

## Beyond recovery: transfer experiments

The later experiments ask a different question:

> If a recovered LoRA represents a behavioral update on one base state, does the **same parameter update** induce the same functional direction after the base model has changed?

The answer in these experiments was **no**.

- Direct Aura-over-Caveman transfer: mean effect cosine ≈ `0.3833`.
- Reducing Aura scale from `1.0` to `0.0625` made cross-base cosine *worse* (`0.3833 → 0.1767`), rejecting the simple “large step / nonlinear finite difference” explanation.
- Central-difference test at λ=0.125: mean cosine `0.20744`, confirming the mismatch persists locally.
- Seven global q/k/v/o/up/gate/down scale coefficients remained strongly underfit; replay mean cosine `0.3411`, norm ratio `0.2347`, residual `0.9495`.
- E4B raw transfer from the instruction-tuned base to a non-IT base was even more severe: mean full-vocabulary effect cosine `-0.0551`, sign agreement `47.82%`, source-Aura vs transferred argmax agreement `25%`.

See [`docs/transfer-experiments.md`](docs/transfer-experiments.md).

## Reproduce

Start here:

1. [`docs/principles.md`](docs/principles.md) — mathematical assumptions and what can/cannot be inferred.
2. [`docs/reproduction-31b.md`](docs/reproduction-31b.md) — complete 31B recovery + llama.cpp route.
3. [`docs/reproduction-e4b.md`](docs/reproduction-e4b.md) — complete E4B recovery + PEFT/HF route.
4. [`docs/llamacpp-windows-build-notes.md`](docs/llamacpp-windows-build-notes.md) — Windows `llama-export-lora` build archaeology: failed MinGW/CreateFile2 route and the successful narrow MSVC build.
5. [`docs/version-history.md`](docs/version-history.md) — why specific script versions are final.
6. [`docs/results.md`](docs/results.md) — result interpretation and raw JSON index.
7. [`archive/command-log/Aura-4o-Rebirth-Gemma-4-31B.txt`](archive/command-log/Aura-4o-Rebirth-Gemma-4-31B.txt) — original uncleaned command notebook preserved verbatim.

## Installation

Core recovery:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

E4B HF closure experiment (historical Transformers pin):

```bash
python -m pip install -r requirements-e4b.txt
```

Later E4B transfer experiment used Transformers 5.22.2:

```bash
python -m pip install -r requirements-e4b-transfer.txt
```

The original runs used an existing CUDA-enabled PyTorch install; the repository does not pin a CUDA wheel because that depends on the host CUDA/PyTorch build.

## Repository layout

```text
scripts/                    final general recovery/evaluation tools
experiments/31b/transfer/   cross-base transfer/Jacobian experiments
experiments/e4b/            E4B PEFT/HF recovery and transfer experiments
results/31b/                selected raw 31B result JSONs
results/e4b/                selected raw E4B result JSONs
results/summary.json        compact source-derived summary of transfer reports
docs/                       principles, procedures, audit history, interpretation
archive/versions/           superseded script versions
archive/command-log/        original command notebook
archive/source-package-manifest.json
                            provenance inventory for supplied code + selected results
```

Large multi-megabyte probability/basis traces from the supplied archive are deliberately not duplicated into Git history. The provenance manifest records the code lineage and selected principal result artifacts; the principal raw closure outputs plus a compact source-derived summary are committed under `results/`.

## Provenance and repair policy

The first public repository bootstrap accidentally used older `safe_open()` snapshots of `01/02/03`. The audited release restores the later Windows-safe versions from the supplied experiment package and adds their required `safetensors_stream.py` helper. See `docs/source-audit.md`.

The repository distinguishes three things rather than silently collapsing them:

- **final/repaired implementation** — used in the documented procedure;
- **superseded version** — kept under `archive/versions/` when useful to understand a bug fix;
- **unfinished experiment** — code exists but no completed result is claimed.

## License

MIT. See [`LICENSE`](LICENSE).