# Source audit

## Sources used

This repository revision was reconstructed from three evidence classes:

1. the user-supplied `lora_archaeology_windows_safe` source package;
2. the user-supplied historical command notebook;
3. the related chat history, used to identify which script revisions were fixes, which experiments actually completed, and which conclusions belonged to which run.

## Canonical-source policy

- `scripts/01_diff_scan.py`, `02_extract_lora.py`, and `03_roundtrip_verify.py` come from the repaired Windows-safe line in the supplied package.
- `06_logits_probe.py` is the final v7 line.
- `experiments/e4b/09_e4b_hf_logits_probe.py` is the final v3 line.
- `experiments/31b/transfer/10_transfer_vector_compare.py` is the later v2 line.
- superseded versions may be kept under `archive/versions/`, but are not the recommended entry points.

## Important correction to the first GitHub bootstrap

The initial repository bootstrap accidentally used older `safe_open()` copies of 01/02/03. That was inconsistent with the actual later Windows repair. This audited revision restores the no-mmap `SafeTensorStream` implementations and documents why.

## What was not inferred

No missing result was fabricated. In particular, the six depth-block experiment is marked unfinished because a final completed result was not recovered.

## Historical paths and commands

The raw command notebook is preserved verbatim under `archive/command-log/`. The cleaned reproduction documents intentionally use `work\...` placeholders where local absolute paths are not semantically important.

## Large model artifacts

Model checkpoints, recovered adapter weights and GGUFs are intentionally excluded. The repository preserves source code, commands, methodology and selected machine-readable result reports.
