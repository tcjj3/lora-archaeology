import json
import re
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


SRC = Path(r"D:\Codes\lora_archaeology_windows_safe\e4b_full_recovered_r128_f32")
DST = Path(r"D:\Codes\lora_archaeology_windows_safe\e4b_runtime_peft_r128_f32")

DST.mkdir(parents=True, exist_ok=True)

src_model = SRC / "adapter_model.safetensors"
dst_model = DST / "adapter_model.safetensors"

out = {}
dropped = []

with safe_open(str(src_model), framework="pt", device="cpu") as f:
    for key in f.keys():
        x = f.get_tensor(key)

        new_key = key.replace(
            ".lora_A.default.weight",
            ".lora_A.weight",
        ).replace(
            ".lora_B.default.weight",
            ".lora_B.weight",
        )

        m = re.search(
            r"language_model\.layers\.(\d+)\."
            r"self_attn\.(k_proj|v_proj)\."
            r"lora_[AB]\.weight$",
            new_key,
        )

        if m and int(m.group(1)) >= 24:
            dropped.append(new_key)
            continue

        if new_key in out:
            raise RuntimeError(f"duplicate key: {new_key}")

        out[new_key] = x


save_file(
    out,
    str(dst_model),
    metadata={
        "format": "pt",
        "recovered_from": "base_plus_merged",
        "method": "rank128_svd",
        "runtime": "gemma4_kv_sharing",
    },
)

cfg = json.loads(
    (SRC / "adapter_config.json").read_text(encoding="utf-8")
)

cfg["target_modules"] = (
    r"model\.language_model\.layers\.\d+\."
    r"(?:"
    r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|"
    r"mlp\.(?:gate_proj|up_proj|down_proj)"
    r")"
)

(DST / "adapter_config.json").write_text(
    json.dumps(cfg, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("=== DONE ===")
print("saved tensors :", len(out))
print("dropped       :", len(dropped))
print("modules       :", len(out) // 2)

print()
print("Expected:")
print("  saved tensors = 516")
print("  dropped       = 72")
print("  modules       = 258")

print()
print("Dropped KV-sharing checkpoint tensors:")
for x in dropped:
    print(" ", x)
