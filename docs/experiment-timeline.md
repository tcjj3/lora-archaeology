# Experiment timeline

## 31B archaeology

1. Download Base/Merged/GGUF references and establish llama.cpp conversion environment.
2. Fast Base-vs-Merged tensor scan.
3. Layer-level rank-32 SVD checks.
4. Full scan and rank-32 recovery.
5. QAT / BF16 interval-refinement experiments.
6. Independent round-trip verification.
7. PEFT key normalization and LoRA→GGUF conversion.
8. llama.cpp teacher-forced probability probes.
9. Probe-script repairs v1→v7.
10. F32/BF16/F16/Q8_0 adapter-dtype ablation.
11. Cross-base transfer, scale sweep, central difference and family-scaling experiments.

## E4B archaeology

1. Base/Merged lineage pre-scan.
2. Rank-128 layer spot check.
3. Full 294-module raw recovery.
4. PEFT runtime smoke test.
5. PEFT key + KV-sharing compatibility repair to 258 runtime modules.
6. HF-native probe v1→v3 repairs.
7. Offline recovered-merged rebuild.
8. Full-vocabulary Official/Base/Recovered closure test.
9. IT→non-IT raw transfer experiment.
10. Text-only / transfer-effect follow-up probes.

## Open branch

The six depth-block split tooling exists, but the audit found no completed final result for that branch.
