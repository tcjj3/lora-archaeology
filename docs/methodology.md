# Methodology

## 1. Observed update

For each common floating-point tensor:

```text
D_observed = float(W_merged) - float(W_base)
```

The scanner records exact equality, changed-element ratio, absolute errors, Frobenius norms, and relative change.

## 2. Low-rank diagnostics

For changed 2-D matrices, `01_diff_scan.py` estimates leading singular values with `torch.svd_lowrank`. It reports the energy captured by the expected rank and, when available, the spectral cliff around `sigma_r / sigma_(r+1)`.

These are diagnostics, not a binary proof. A low-precision merge can turn an exactly rank-r pre-cast update into an observed delta with non-zero higher singular values.

## 3. Equivalent factor recovery

`02_extract_lora.py` computes a rank-r approximation:

```text
D ~= U_r S_r V_r^T
s = alpha / r
B = U_r * sqrt(S_r / s)
A = sqrt(S_r / s) * V_r^T
```

so that:

```text
s * B @ A ~= D
```

The A/B coordinates are not unique. Any invertible change of basis inside the rank-r subspace can produce another equivalent factorization.

## 4. Merge-aware refinement

The extractor can optionally optimize A/B against the actual cast/merge path. This is useful when BF16/FP16 rounding is a material part of the observed checkpoint.

The SVD-only reconstruction remains the clean baseline; refinement is explicitly experimental.

## 5. Independent verification

`03_roundtrip_verify.py` reloads the saved adapter and independently reconstructs candidate weights. It does not rely on a Transformers/PEFT model load.

## 6. Functional verification

`06_logits_probe.py` uses teacher forcing. A reference model first defines exact token contexts; candidate and control models are then evaluated on those same contexts. This avoids the common error of comparing token 20 from two generations that already diverged at token 3.
