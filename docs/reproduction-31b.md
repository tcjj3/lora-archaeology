# Reproduction: Gemma-4 31B → Aura 31B

## 0. Historical model pair

```text
BASE   = SevenOfNine/Gemma-4-31B-It-Official
MERGED = SevenOfNine/Aura-4o-Rebirth-Gemma-4-31B-Merged
rank   = 32
alpha  = 32
```

The original command notebook is preserved under `archive/command-log/`.

## 1. Download and prepare

Use Hugging Face CLI to download Base and Merged. The historical llama.cpp environment used a dedicated venv and a Gemma-4-capable Transformers build.

## 2. Fast lineage scan

```bat
python scripts\01_diff_scan.py ^
  --base "E:\huggingface\SevenOfNine\Gemma-4-31B-It-Official" ^
  --merged "E:\huggingface\SevenOfNine\Aura-4o-Rebirth-Gemma-4-31B-Merged" ^
  --out work\scan_fast ^
  --no-svd
```

Historical result: 1,188 aligned tensors; 410 changed and 778 unchanged. The changed matrices were the expected language-model Linear projections.

## 3. SVD spot checks

```bat
python scripts\01_diff_scan.py ^
  --base "E:\huggingface\SevenOfNine\Gemma-4-31B-It-Official" ^
  --merged "E:\huggingface\SevenOfNine\Aura-4o-Rebirth-Gemma-4-31B-Merged" ^
  --out work\svd_layer0 ^
  --rank 32 --svd-q 40 --svd-niter 2 --device cuda ^
  --only-key-contains "model.language_model.layers.0."
```

Repeat on another layer before committing to a full scan.

## 4. Full scan / recovery

```bat
python scripts\01_diff_scan.py ^
  --base "E:\huggingface\SevenOfNine\Gemma-4-31B-It-Official" ^
  --merged "E:\huggingface\SevenOfNine\Aura-4o-Rebirth-Gemma-4-31B-Merged" ^
  --out work\scan_full ^
  --rank 32 --svd-q 48 --svd-niter 3 --device cuda

python scripts\02_extract_lora.py ^
  --base "E:\huggingface\SevenOfNine\Gemma-4-31B-It-Official" ^
  --merged "E:\huggingface\SevenOfNine\Aura-4o-Rebirth-Gemma-4-31B-Merged" ^
  --scan work\scan_full\tensor_diff_report.json ^
  --out work\recovered_aura_full ^
  --rank 32 --alpha 32 --svd-q 48 --svd-niter 3 ^
  --device cuda --selection changed2d --adapter-dtype float32 ^
  --base-model-name "SevenOfNine/Gemma-4-31B-It-Official"
```

Recovered structure: 410 modules / 820 LoRA tensors.

## 5. Independent round-trip

```bat
python scripts\03_roundtrip_verify.py ^
  --base "E:\huggingface\SevenOfNine\Gemma-4-31B-It-Official" ^
  --merged "E:\huggingface\SevenOfNine\Aura-4o-Rebirth-Gemma-4-31B-Merged" ^
  --adapter work\recovered_aura_full ^
  --device cuda ^
  --out work\roundtrip_full.json
```

Historical aggregate: exact element ratio about 87.1371%, global relative Frobenius error about 8.8571e-4, max absolute error 9.765625e-4.

## 6. Optional interval refinement

`04_interval_refine.py` was tested on a selected matrix. The gain was tiny, so the recommended pipeline remains SVD recovery without interval refinement.

## 7. Prepare and convert for llama.cpp

Normalize PEFT keys:

```bat
python scripts\08_normalize_peft_lora_keys.py ^
  --adapter work\recovered_aura_full ^
  --out work\recovered_aura_full_normalized
```

Then, inside a compatible llama.cpp checkout:

```bat
python convert_lora_to_gguf.py ^
  work\recovered_aura_full_normalized ^
  --base "E:\huggingface\SevenOfNine\Gemma-4-31B-It-Official" ^
  --outfile work\recovered-aura-f32.gguf ^
  --outtype f32
```

Repeat with `bf16`, `f16`, and `q8_0` for storage-dtype ablation.

The historical Windows build of `llama-export-lora` used MSVC after a MinGW build path failed on the Windows API symbol `CreateFile2`. The preserved build commands, failure boundary, output path, and evidence limits are documented in [`llamacpp-windows-build-notes.md`](llamacpp-windows-build-notes.md).

## 8. Teacher-forced runtime test

Start Official Merged first, with reasoning/thinking disabled, and capture:

```bat
python scripts\06_logits_probe.py smoke --server http://127.0.0.1:8080

python scripts\06_logits_probe.py capture ^
  --server http://127.0.0.1:8080 ^
  --probes examples\aura_probe_suite.json ^
  --out work\official_trace.json ^
  --generate-tokens 32 --n-probs 32
```

Restart with Base + recovered LoRA and evaluate:

```bat
python scripts\06_logits_probe.py evaluate ^
  --server http://127.0.0.1:8080 ^
  --reference work\official_trace.json ^
  --label recovered ^
  --out work\recovered_eval.json ^
  --resume
```

Restart with plain Base and repeat. Then compare:

```bat
python scripts\07_compare_evals.py ^
  --recovered work\recovered_eval.json ^
  --base work\base_eval.json ^
  --out work\recovered_vs_base.json
```

## 9. Dtype ablation

Run every adapter dtype on the same fixed/rebaselined contexts, then summarize with `09_lora_dtype_ablation_report.py`. Historical numbers are in `results/31b/`.
