# Gemma-4 E4B case study

This directory preserves a historical validation branch of the LoRA archaeology experiments.

## Checkpoints

- Base: `unsloth/gemma-4-E4B-it`
- Merged reference: `SevenOfNine/Aura-4o-Rebirth-Gemma-4-E4B-Merged`

## Recovered adapter configuration

- rank: 128
- alpha: 128
- scale: 1.0
- adapter dtype: FP32
- selection: all changed 2-D floating tensors
- reconstructed LoRA modules: 294

## Offline rebuild

`experiments/e4b/10_e4b_rebuild_merged.py` rebuilds a standalone Hugging Face checkpoint from the base plus recovered adapter without live PEFT/Accelerate adapter hooks. Non-LoRA tensors are copied directly; reconstructed modules are merged in FP32 and cast back to the base dtype.

The historical rebuild manifest recorded 2,130 model tensors, 294 reconstructed modules, and 9 output safetensors shards.

## HF-native closure tests

`09_e4b_hf_logits_probe_v3.py` compares:

1. the official merged checkpoint,
2. the plain base checkpoint,
3. base + recovered PEFT LoRA,

on identical teacher-forced contexts.

`11_e4b_hf_logits_probe_merged.py` repeats the experiment with an offline recovered-merged checkpoint, removing live PEFT adapter placement from the comparison.

## Adapter dtype ablation

`results/e4b_lora_dtype_ablation.json` preserves a compact historical result summary. In that run, F32, BF16, F16, and Q8_0 adapter variants all retained 1.0 top-1 and teacher-token match rates over the sampled states, while storage size and distribution-level error differed.

No model weights or recovered adapter weights are distributed here.
