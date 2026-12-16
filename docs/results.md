# Results

These are historical experiment results recovered from the supplied source package and chat audit.

## 31B recovery

- aligned tensors: 1,188
- changed: 410
- unchanged: 778
- recovered rank / alpha: 32 / 32
- recovered modules: 410 (820 A/B tensors)
- weight round-trip exact element ratio: ~87.1371%
- global relative Frobenius error: ~8.8571e-4
- max absolute weight error: 9.765625e-4

### Runtime recovered vs plain Base, both against Official Aura

One direct evaluation recorded:

| metric | recovered | base |
|---|---:|---:|
| teacher-token match | 0.9643 | 0.7381 |
| top-1 match | 0.9524 | 0.7262 |
| top-k Jaccard | 0.8942 | 0.4994 |
| logprob RMSE | 0.3089 | 2.5097 |

A later BF16-rebaselined run gave recovered top-1/teacher-token agreement 1.0, top-k Jaccard ~0.995671 and RMSE ~0.030527, versus Base top-1 ~0.7024, Jaccard ~0.511731 and RMSE ~2.515949.

### Adapter storage dtype

| dtype | size MiB | top1 | teacher token | top-k Jaccard | logprob RMSE |
|---|---:|---:|---:|---:|---:|
| F32 | 934.116 | 1.0 | 1.0 | 0.995671 | 0.030527 |
| BF16 | 467.085 | 1.0 | 1.0 | 0.991342 | 0.033349 |
| F16 | 467.085 | 1.0 | 1.0 | 0.997835 | 0.032069 |
| Q8_0 | 248.164 | 1.0 | 1.0 | 0.987013 | 0.043625 |

## E4B recovery

- common tensors: 2,130
- changed text matrices: 294
- rank / alpha: 128 / 128
- raw recovered adapter: 294 modules / 588 tensors
- runtime-compatible PEFT adapter after KV-sharing repair: 258 modules / 516 tensors
- mean raw per-matrix exact round-trip: ~81.67%
- mean relative Frobenius error: ~8.926e-4

### Offline recovered-merged closure (84 states)

| metric | Plain Base | Recovered-Merged |
|---|---:|---:|
| logits RMSE mean | 3.297607 | 0.0896254 |
| cosine mean | 0.9550283 | 0.9999435 |
| KL mean | 1.307699 | 0.000714841 |
| top-20 overlap | 0.606548 | 0.979762 |
| argmax agreement | 0.6667 | 1.0 |

Error improvement ratios (Base error / Recovered error):

- KL: ~1829.36×
- JS: ~893.21×
- logits RMSE: ~36.79×
- absolute next-logprob error: ~104.90×

## Interpretation

The recovery evidence is layered rather than binary: checkpoint lineage → low-rank signature → weight round-trip → fixed-context functional closure → control against plain Base. The E4B offline closure is the strongest validation because it also removes live adapter-hook placement from the final comparison.
