# Principles and mathematical model

## 1. What is being recovered?

A conventional LoRA merge updates a weight matrix approximately as:

```text
W_merged = cast(W_base + s · B · A)
s = alpha / rank
```

If both checkpoints are known, the observable quantity is:

```text
D_obs = float(W_merged) - float(W_base)
```

The task is to find **some** rank-r factors `(A, B)` whose merged update reproduces `D_obs` as closely as possible.

The original A/B factors are not identifiable from the merged matrix alone. For any invertible matrix `R` inside the rank-r subspace:

```text
B A = (B R) (R^-1 A)
```

so recovery is about **functional equivalence**, not historical factor identity.

## 2. Why SVD?

For an observed matrix delta:

```text
D ≈ U_r S_r V_r^T
```

and scale `s = alpha/r`, choose:

```text
B = U_r sqrt(S_r / s)
A = sqrt(S_r / s) V_r^T
```

then `s B A ≈ D`.

`02_extract_lora.py` implements this factorization tensor-by-tensor.

## 3. Why observed rank is not a perfect LoRA detector

If the merge is saved in BF16/FP16, the final checkpoint contains a rounded result. Rounding noise is not low-rank. Therefore an exactly rank-r pre-cast update can appear to have a high-rank tail after subtracting two low-precision checkpoints.

`01_diff_scan.py` therefore reports evidence rather than a binary proof: exact equality, changed-element ratio, relative Frobenius change, top-r singular-value energy, residual energy, and the spectral cliff around `sigma_r/sigma_(r+1)`.

## 4. Checkpoint lineage comes first

Before interpreting low rank, verify that supposedly frozen tensors are bit-identical. If unrelated tensors changed, `Merged - Base` no longer isolates one adapter update.

In the 31B experiment, 1,188 aligned tensors split into 410 changed / 778 unchanged. In E4B, exactly 294 text matrices changed while non-text branches remained unchanged.

## 5. Why the Windows-safe stream reader exists

The first scripts used `safetensors.safe_open()`. During the large 31B run on Windows, mmap of large shards hit WinError 1455 (paging-file / mapping failure).

The repaired path uses `scripts/safetensors_stream.py`:

1. read the safetensors 8-byte header length;
2. parse the JSON tensor offsets;
3. `seek()` directly to one tensor byte range;
4. `read()` only that tensor;
5. construct the tensor without mapping the whole shard.

This audited repository intentionally uses the repaired `SafeTensorStream` versions of `01/02/03`.

## 6. BF16 interval refinement

`04_interval_refine.py` treats the observed BF16 value as a rounding interval rather than one exact real-valued target. It is mathematically reasonable, but the measured gain was tiny: exact reconstruction moved only about 89.3773% → 89.4105%, and relative Frobenius error about 8.4395e-4 → 8.4207e-4 after 200 steps. It remains an optional experiment, not the default pipeline.

## 7. Why teacher forcing is required

Free-running generations become incomparable after their first divergent token. `06_logits_probe.py` instead captures exact reference token IDs, evaluates every candidate on the same token contexts, and compares next-token distributions.

Metrics include top-1 agreement, teacher-token agreement, top-k Jaccard overlap, and log-probability RMSE.

## 8. Weight closure and functional closure are different

A recovered adapter should be checked at both levels:

- **weight closure** — `Base + recovered update` versus official Merged tensors;
- **functional closure** — logits/probabilities on identical contexts.

The E4B offline recovered-merged experiment is especially useful because it removes live PEFT/Accelerate hooks from the final functional comparison.

## 9. Transfer asks a different question

Applying the same recovered weight update to a different base checkpoint does not imply the same functional effect. Later experiments compare centered log-probability effect vectors, e.g.:

```text
effect(G)   = center(logP(G+A)   - logP(G))
effect(G+C) = center(logP(G+C+A) - logP(G+C))
```

Cosine similarity asks whether the same parameter update produces the same local functional direction at two different model states. The observed answer was strongly base-state dependent; see `transfer-experiments.md`.
