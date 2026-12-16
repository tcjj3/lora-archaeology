# Script version and repair history

This file records why particular scripts are canonical.

## 01 / 02 / 03: Windows-safe repair

The early versions used `safetensors.safe_open()`. The 31B Windows run eventually failed with WinError 1455 while memory-mapping large shards.

The actual later repair introduced `safetensors_stream.py`, using ordinary `open/seek/read` per tensor. The user-supplied source package contains these repaired versions. They are the canonical files in `scripts/`.

The first bootstrap of this GitHub repository accidentally published older `safe_open()` snapshots. This audited revision explicitly corrects that regression.

## 04_interval_refine.py

Experimental BF16 rounding-cell optimization. It ran successfully but only marginally improved the selected matrix, so it is preserved as an experiment rather than the recommended default.

## 05_prepare_llamacpp_lora.py

Historical helper for rewriting `base_model_name_or_path` to a local HF checkpoint before llama.cpp conversion. Later, `08_normalize_peft_lora_keys.py` addressed the separate `.default` tensor-key compatibility issue.

## 06_logits_probe.py: v1 → v7

The public file is historical **v7**.

- **v2:** Windows transport switched toward `curl.exe --http1.1` + `Connection: close` after an urllib/keep-alive stall; added smoke test; reduced default probability-table width.
- **v3:** multi-token reference generation uses `n_probs=0`; probabilities are requested only for selected one-token states.
- **v4:** rejects `<|think|>` when reasoning must be off, and evaluates candidate models on the exact Official token IDs instead of re-rendering templates.
- **v5:** adds `rebaseline` for precision/dtype comparisons on fixed contexts.
- **v6:** handles first-token EOG/EOS cases with an `ignore_eos=True` retry and explicit `--n-probs`.
- **v7:** adds per-state checkpoints, `--resume`, probe filtering, request timeout, and `--max-new-states` chunking to survive llama-server restarts/leaks.

The v6→v7 overlap was checked on 28 states before v7 became the working final.

## E4B PEFT chain

`07_e4b_adapter_smoke_initial.py` exposed the raw adapter/runtime mismatch.

`08_fix_e4b_peft.py` performs two compatibility repairs:

1. remove the saved adapter-name suffix `.default` from LoRA A/B tensor keys;
2. drop k/v A+B tensors for E4B layers 24–41, where the runtime graph uses KV sharing and exposes no ordinary k_proj/v_proj targets.

Expected repaired adapter: 516 tensors = 258 modules, after dropping 72 tensors.

`09_e4b_hf_logits_probe.py` is historical v3:

- v2 fixed `AutoProcessor.apply_chat_template()` returning a BatchFeature and added CUDA preflight;
- v3 fixed PEFT adapters remaining on CPU after Accelerate `device_map="auto"` dispatch by aligning A/B modules to each wrapped base layer and validating the placement.

## E4B offline closure

`10_e4b_rebuild_merged.py` rebuilds a standalone checkpoint from Base + raw recovered LoRA. `11_e4b_hf_logits_probe_merged.py` compares Official Merged / Plain Base / Recovered-Merged on identical contexts. This removes live PEFT hooks from the strongest closure test.

## Transfer branch

`10_transfer_vector_compare.py` is the later v2 transfer-vector implementation. The scale sweep and central-difference tests were added specifically to test whether poor transfer was merely a large-step/nonlinearity artifact.

The 7-family scalar fit completed and remained a strong underfit. The six depth-block split script was prepared, but no completed depth-block result was recovered from the source/chat audit; it is therefore explicitly marked unfinished.
