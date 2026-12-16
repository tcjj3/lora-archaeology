import torch
from transformers import Gemma4ForConditionalGeneration

BASE = r"E:\huggingface\unsloth\gemma-4-E4B-it"
LORA = r"D:\Codes\lora_archaeology_windows_safe\e4b_full_recovered_r128_f32"

model = Gemma4ForConditionalGeneration.from_pretrained(
    BASE,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

model.load_adapter(LORA, adapter_name="recovered")
model.set_adapter("recovered")

print("adapter loaded OK")
print("active:", model.active_adapters())

names = [
    n for n, _ in model.named_modules()
    if "lora_A" in n
]

print("LoRA A module count:", len(names))

for x in names[:20]:
    print(x)
