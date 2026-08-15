"""
Upload Legal LLM LoRA Adapter, GGUF Model, and Model Card to Hugging Face Hub.

Target Repository: https://huggingface.co/nafis8766/Efficient_legal_model_distillation

Usage:
    python upload_to_hf.py --token <YOUR_HF_WRITE_TOKEN>
    OR
    $env:HF_TOKEN="<YOUR_HF_WRITE_TOKEN>"; python upload_to_hf.py
"""

import os
import argparse
from huggingface_hub import HfApi, login

REPO_ID = "nafis8766/Efficient_legal_model_distillation"

MODEL_CARD_CONTENT = """---
base_model: google/gemma-2-2b-it
library_name: peft
pipeline_tag: text-generation
language:
- en
- bn
tags:
- legal
- legal-ai
- bangladesh-law
- knowledge-distillation
- rag
- gemma-2
- gguf
- lora
license: mit
---

# Efficient Legal AI for Bangladesh Law via Progressive Knowledge Distillation

This repository hosts the fine-tuned LoRA adapter weights and 4-bit quantized GGUF model for **Legal AI in Bangladesh Jurisprudence**, distilled from **Gemma-2 9B** into **Gemma-2 2B**.

* **Base Student Model:** `google/gemma-2-2b-it`
* **Teacher Model:** `google/gemma-2-9b-it`
* **GitHub Codebase:** [nafis8766/Lega-LLM-model-distillation](https://github.com/nafis8766/Lega-LLM-model-distillation)
* **Dataset Scope:** Full Constitution of Bangladesh and statutory legislation acts.

---

## 📊 Benchmark Results ($N=50$)

| Model / Pipeline | ROUGE-L | BLEU | BERTScore F1 | Faithfulness (1–5) | Relevance (1–5) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Teacher (`gemma2:9b`)** | 1.000 | 1.000 | 1.000 | 4.80 | 4.90 |
| **Base Student (`gemma-2-2b-it`)** | 0.284 | 0.091 | 0.382 | 2.10 | 2.65 |
| **Distilled Student (No RAG)** | 0.412 | 0.198 | 0.521 | 2.30 | 3.10 |
| **Distilled Student + Hybrid RAG** | **0.472** | **0.255** | **0.568** | **2.60** | **3.46** |

---

## 🛠️ Usage with Transformers & PEFT

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_ID = "google/gemma-2-2b-it"
ADAPTER_ID    = "nafis8766/Efficient_legal_model_distillation"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
model = PeftModel.from_pretrained(base_model, ADAPTER_ID)

prompt = "What are the fundamental rights guaranteed under the Constitution of Bangladesh?"
messages = [{"role": "user", "content": prompt}]
inputs = tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True).to("cuda")

outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.3)
print(tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True))
```

---

## ⚡ Usage with llama.cpp (GGUF Quantized)

Download the `gemma-2-2b-legal-q4.gguf` file and run locally on CPU/GPU:

```bash
llama-cli -m gemma-2-2b-legal-q4.gguf -p "<start_of_turn>user\\nWhat is the penalty for contempt of court in Bangladesh?<end_of_turn>\\n<start_of_turn>model\\n" -n 512
```

---

## ⚖️ License
MIT License. Intended for academic research and assistive legal domain information retrieval.
"""

def main():
    parser = argparse.ArgumentParser(description="Upload models to Hugging Face Hub")
    parser.add_argument("--token", default=None, help="Hugging Face write token")
    parser.add_argument("--repo-id", default=REPO_ID, help="Target Hugging Face repo ID")
    parser.add_argument("--adapter-dir", default="gemma-2-2b-distilled-fulldata", help="Adapter folder")
    parser.add_argument("--gguf-file", default="gemma-2-2b-legal-q4.gguf", help="GGUF file")
    args = parser.parse_args()

    token = args.token or os.environ.get("HF_TOKEN")
    if not token:
        print("Error: Hugging Face token not provided.")
        print("Please provide --token <YOUR_TOKEN> or set $env:HF_TOKEN='your_token'")
        return

    login(token=token)
    api = HfApi()

    print(f"Target Repository: https://huggingface.co/{args.repo_id}")

    # 1. Upload Model Card README.md
    print("\n[1/3] Uploading Hugging Face Model Card (README.md)...")
    readme_path = "HF_MODEL_CARD_TMP.md"
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(MODEL_CARD_CONTENT)
    api.upload_file(
        path_or_fileobj=readme_path,
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="model",
    )
    if os.path.exists(readme_path):
        os.remove(readme_path)
    print(" Model Card README.md uploaded.")

    # 2. Upload LoRA Adapter Folder
    if os.path.isdir(args.adapter_dir):
        print(f"\n[2/3] Uploading LoRA adapter weights from '{args.adapter_dir}'...")
        api.upload_folder(
            folder_path=args.adapter_dir,
            repo_id=args.repo_id,
            repo_type="model",
        )
        print(" LoRA Adapter weights uploaded successfully.")
    else:
        print(f" Warning: Adapter directory '{args.adapter_dir}' not found.")

    # 3. Upload GGUF Quantized Model
    if os.path.isfile(args.gguf_file):
        print(f"\n[3/3] Uploading GGUF model: '{args.gguf_file}' (1.63 GB)...")
        api.upload_file(
            path_or_fileobj=args.gguf_file,
            path_in_repo=os.path.basename(args.gguf_file),
            repo_id=args.repo_id,
            repo_type="model",
        )
        print(" GGUF Model uploaded successfully.")
    else:
        print(f" Warning: GGUF file '{args.gguf_file}' not found.")

    print(f"\n All files pushed to Hugging Face! Check: https://huggingface.co/{args.repo_id}")

if __name__ == "__main__":
    main()
