# Reproduction: Gemma-4 E4B → Aura E4B

## 0. Model pair

```text
BASE   = unsloth/gemma-4-E4B-it
MERGED = SevenOfNine/Aura-4o-Rebirth-Gemma-4-E4B-Merged
rank   = 128
alpha  = 128
```

## 1. Fast lineage scan

```bat
python scripts\01_diff_scan.py ^
  --base "E:\huggingface\unsloth\gemma-4-E4B-it" ^
  --merged "E:\huggingface\SevenOfNine\Aura-4o-Rebirth-Gemma-4-E4B-Merged" ^
  --out work\e4b_diff_prescan ^
  --rank 128 --device cuda --no-svd --checkpoint-every 10
```

Historical result: 2,130 common tensors and exactly 294 changed matrices = 42 layers × seven text projections. Non-text branches remained unchanged.

## 2. Rank-128 spot check

```bat
python scripts\01_diff_scan.py ^
  --base "E:\huggingface\unsloth\gemma-4-E4B-it" ^
  --merged "E:\huggingface\SevenOfNine\Aura-4o-Rebirth-Gemma-4-E4B-Merged" ^
  --out work\e4b_layer0_svd128 ^
  --rank 128 --svd-q 160 --svd-niter 3 --device cuda ^
  --only-key-contains "model.language_model.layers.0." --checkpoint-every 1
```

Layer-0 top-128 energy ratios were roughly 0.972–0.995 across the seven projections.

## 3. Recover raw adapter

```bat
python scripts\02_extract_lora.py ^
  --base "E:\huggingface\unsloth\gemma-4-E4B-it" ^
  --merged "E:\huggingface\SevenOfNine\Aura-4o-Rebirth-Gemma-4-E4B-Merged" ^
  --scan work\e4b_diff_prescan\tensor_diff_report.json ^
  --out work\e4b_full_recovered_r128_f32 ^
  --rank 128 --alpha 128 --svd-q 160 --svd-niter 3 ^
  --device cuda --selection changed2d --adapter-dtype float32 ^
  --qat-steps 0 --base-model-name "unsloth/gemma-4-E4B-it"
```

Historical raw recovery: 294 modules / 588 tensors.

## 4. Repair for live PEFT topology

Run `experiments/e4b/08_fix_e4b_peft.py` after adjusting its historical SRC/DST paths if needed.

Expected runtime adapter:

```text
saved tensors = 516
dropped       = 72
modules       = 258
```

The 72 removed tensors are k/v A+B factors for layers 24–41, where the current E4B runtime graph uses KV sharing.

## 5. Historical HF environment

The successful closure run used CUDA PyTorch, Transformers 5.21.0, PEFT and Accelerate. See `requirements-e4b.txt`.

## 6. Live-adapter HF probe (v3)

```bat
python experiments\e4b\09_e4b_hf_logits_probe.py ^
  --base "E:\huggingface\unsloth\gemma-4-E4B-it" ^
  --merged "E:\huggingface\SevenOfNine\Aura-4o-Rebirth-Gemma-4-E4B-Merged" ^
  --lora "work\e4b_runtime_peft_r128_f32" ^
  --probes examples\aura_probe_suite.json ^
  --out work\e4b_hf_logits_probe.json
```

v3 contains the final adapter-device alignment repair.

## 7. Preferred closure: offline rebuild

```bat
python experiments\e4b\10_e4b_rebuild_merged.py ^
  --base "E:\huggingface\unsloth\gemma-4-E4B-it" ^
  --adapter "work\e4b_full_recovered_r128_f32" ^
  --template "E:\huggingface\SevenOfNine\Aura-4o-Rebirth-Gemma-4-E4B-Merged" ^
  --out "work\Aura-4o-Rebirth-Gemma-4-E4B-Recovered-Merged" ^
  --rank 128 --alpha 128 --device cuda

python experiments\e4b\11_e4b_hf_logits_probe_merged.py ^
  --base "E:\huggingface\unsloth\gemma-4-E4B-it" ^
  --merged "E:\huggingface\SevenOfNine\Aura-4o-Rebirth-Gemma-4-E4B-Merged" ^
  --recovered-merged "work\Aura-4o-Rebirth-Gemma-4-E4B-Recovered-Merged" ^
  --probes examples\aura_probe_suite.json ^
  --reference-cache work\e4b_hf_logits_probe.reference.pt ^
  --out work\e4b_hf_logits_probe_merged.json
```

This is the strongest closure test because it removes live PEFT/Accelerate hooks.

## 8. Cross-base transfer

Build a transfer checkpoint on non-IT E4B with `12_e4b_transfer_rebuild.py`, then evaluate the functional effect with `13_e4b_transfer_effect_probe.py`. This tests transferability, not recovery correctness. Historical transfer results are summarized separately.
