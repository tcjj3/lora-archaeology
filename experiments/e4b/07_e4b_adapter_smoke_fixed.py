import torch
from transformers import Gemma4ForConditionalGeneration
from peft.tuners.lora.layer import LoraLayer

BASE = r"E:\huggingface\unsloth\gemma-4-E4B-it"
LORA = r"D:\Codes\lora_archaeology_windows_safe\e4b_runtime_peft_r128_f32"

model = Gemma4ForConditionalGeneration.from_pretrained(
    BASE,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

model.load_adapter(
    LORA,
    adapter_name="recovered",
)

model.set_adapter("recovered")

targets = []

for name, module in model.named_modules():
    if isinstance(module, LoraLayer):
        if "recovered" in module.lora_A:
            targets.append(name)

print()
print("adapter loaded OK")
print("active:", model.active_adapters())
print("actual LoRA target modules:", len(targets))

for name in targets[:20]:
    print(name)
