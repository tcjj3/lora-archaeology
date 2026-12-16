# Transfer experiments

This branch starts **after** LoRA recovery is already established. It asks whether the same recovered parameter update produces the same functional effect on another base state.

## E4B IT → non-IT raw transfer

Observed full-vocabulary effect comparison:

- mean effect cosine: -0.05506
- effect norm ratio: 1.6444
- residual ratio: 2.0016
- sign agreement: 0.4782
- source/transferred argmax agreement: 0.25

The same recovered parameter update therefore did not preserve its source functional direction on the non-IT base.

## 31B / Caveman transfer

Direct transfer effect comparison:

- cosine mean: 0.383303
- norm ratio: 0.908752
- residual ratio: 1.07015
- sign agreement: 0.603809

### Scale sweep

Reducing LoRA scale from λ=1 to 0.0625 reduced cross-base effect cosine roughly 0.3833 → 0.1767 while the effect-norm ratio stayed roughly 0.88–0.91.

This rejects the simple explanation that poor transfer was only a large-step/nonlinearity artifact.

### Central difference

At λ=0.125, a central-difference estimate gave:

- effect cosine mean: 0.207444
- median: 0.210867
- norm ratio: 0.854527
- residual: 1.18815
- sign agreement: 0.56677

This further argues against a one-sided finite-step artifact.

## Seven-family scalar fit

A seven-scalar fit over q/k/v/o/up/gate/down completed with:

```text
q    = -0.085914923
k    = -0.156428483
v    =  0.052831075
o    =  0.025947411
up   =  0.338442730
gate =  0.188641743
down =  0.040873861
```

Replay still strongly underfit the desired transfer effect:

- effect cosine mean: 0.3411
- norm ratio: 0.2347
- residual: 0.9495
- valid states: 71/84

Thus one global scalar per projection family was insufficient.

## Depth-block experiment status

`14_split_lora_by_layer_block.py` prepares six blocks (L00–09 … L50–59). The source/chat audit did **not** recover a completed final result for this experiment. The script is preserved, but no result is claimed.

## Structural conclusion

The observed LoRA effect is not a portable, base-independent semantic vector. The same parameter-space direction can be interpreted very differently by different model states. These results motivate local/Jacobian-style models rather than simple global rescaling.
