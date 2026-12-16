# Validation

LoRA recovery should be treated as a chain of evidence rather than a single score.

## A. Check checkpoint lineage

Before reconstructing anything, inspect how many tensors changed. If many tensors that should have been frozen differ, the base checkpoint may not be the correct ancestor.

Bit-identical frozen tensors are a particularly useful positive lineage signal.

## B. Inspect low-rank evidence

Use rank-energy concentration and spectral cliffs as evidence. Do not reject a candidate solely because BF16/FP16 post-merge deltas look higher-rank than expected.

## C. Measure round-trip closure

Re-merge the recovered adapter and compare against the official merged tensors. Useful metrics include exact-element ratio, maximum absolute error, mean absolute error, and relative Frobenius error.

## D. Compare behavior on identical contexts

Free-running generations are a poor numerical comparison because early token divergence changes every later conditional distribution.

The teacher-forced probes instead compare:

- top-1 token agreement
- teacher/reference token agreement
- top-k Jaccard overlap
- log-probability RMSE on the intersecting top-k set

## E. Include a base-model control

A recovered model matching the reference is more meaningful when it is also measurably closer than the plain base model.

## F. Test storage dtypes separately

Adapter storage dtype/quantization can be evaluated independently from the initial FP32 scientific reconstruction. `09_lora_dtype_ablation_report.py` summarizes size and functional-fidelity trade-offs.
