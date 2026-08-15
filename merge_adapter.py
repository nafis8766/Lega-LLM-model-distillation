"""
Merges the LoRA adapter into the base model and saves a standalone HF model.
Run this before GGUF conversion with llama.cpp.

Usage:
    python merge_adapter.py

Output: ./gemma-2-2b-distilled-merged/
Then convert with:
    python llama.cpp/convert_hf_to_gguf.py ./gemma-2-2b-distilled-merged \
        --outfile gemma-2-2b-legal-q4.gguf --outtype q4_K_M
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL_ID = "google/gemma-2-2b-it"
ADAPTER_PATH  = "./gemma-2-2b-distilled-fulldata"
OUTPUT_PATH   = "./gemma-2-2b-distilled-merged"

print("Loading base model in float16 on CPU...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype=torch.float16,
    device_map="cpu",
)

print("Loading adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

print("Merging adapter weights into base model...")
model = model.merge_and_unload()

print(f"Saving merged model to {OUTPUT_PATH}...")
model.save_pretrained(OUTPUT_PATH)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
tokenizer.save_pretrained(OUTPUT_PATH)

print("Done. Merged model saved.")
print(f"\nNext step — convert to GGUF (requires llama.cpp):")
print(f"  python llama.cpp/convert_hf_to_gguf.py {OUTPUT_PATH} \\")
print(f"      --outfile gemma-2-2b-legal-q4.gguf --outtype q4_K_M")
