# Legal LLM Distillation & Hybrid RAG for Bangladesh Law

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/nafis8766/Efficient_legal_model_distillation)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-red.svg)](https://pytorch.org/)

This repository contains the complete implementation, datasets, evaluation pipeline, and benchmarking for the thesis project on **Efficient Legal AI via Progressive Knowledge Distillation and Hybrid RAG for Bangladesh Jurisprudence**.

The pipeline compresses reasoning capabilities from a large teacher model (**Gemma-2 9B**) into a lightweight, deployable student model (**Gemma-2 2B**) combined with a domain-specific Hybrid RAG engine (BM25 + Multilingual-E5 embeddings) and GGUF 4-bit quantization for mobile and edge execution.

---

## 🏛️ Model Weights on Hugging Face

The trained LoRA adapter weights and 4-bit quantized GGUF models are hosted on the Hugging Face Hub:

📦 **Hugging Face Repository**: [nafis8766/Efficient_legal_model_distillation](https://huggingface.co/nafis8766/Efficient_legal_model_distillation)

---

## Revision experiments (2026)

The folder [revision_experiments](revision_experiments/) holds the code and results of the experiments added in the journal revision: a held-out test set from Acts never used in training, a controlled comparison of training with and without the KL term, retrieval metrics against labelled passages, and a test of the quantised phone model file. See its README for how to check or rerun them.

---

## 🚀 Key Features & Pipeline Overview

```mermaid
graph TD
    A["Raw Bangladesh Legal Corpus<br/>(Constitution + Acts & Legislation)"] --> B["Chunking & Embedding Generation<br/>(multilingual-e5-small)"]
    B --> C["Synthetic Legal Query Pool<br/>(14,500+ Queries)"]
    C --> D["Teacher Model Reasoning<br/>(Gemma-2 9B with 3-Step CoT)"]
    D --> E["Top-50 Token Logits Extraction<br/>(Sparse Teacher Probability Tensors)"]
    E --> F["Progressive Knowledge Distillation<br/>(SFT + Sequence-level KL Divergence)"]
    F --> G["Distilled Student Model<br/>(Gemma-2 2B LoRA Adapter)"]
    G --> H["Weight Merging & GGUF Quantization<br/>(Q4_K_M for On-Device Execution)"]
    H --> I["Hybrid RAG Legal Assistant<br/>(Dense Semantic + BM25 Retrieval)"]
```

1. **Synthetic Legal Query Generation & Curation**:
   * Over 14,500 domain-specific queries generated across the complete Constitution and statutory legislation of Bangladesh.
2. **Chain-of-Thought (CoT) Teacher Distillation**:
   * Extraction of 3-step structured legal reasoning (`<thought> ... </thought>`) alongside canonical answers from Gemma-2 9B.
3. **Sequence-Level Knowledge Distillation (SeqKD) with Sparse Logits**:
   * Offline extraction of Top-50 vocabulary logits ($\sim 95\%$ probability mass) at distillation temperature $T=4.0$.
   * Custom `SparseKDTrainer` aligning student token distributions via KL divergence.
4. **Hybrid Retrieval-Augmented Generation (RAG)**:
   * Combines sparse BM25 lexical keyword matching with dense `intfloat/multilingual-e5-small` embeddings.
5. **Edge & Mobile Optimization**:
   * 4-bit quantization (`Q4_K_M` GGUF) capable of running locally on commodity CPUs/laptops and mobile hardware.

---

## 📊 Benchmark Results

Evaluated across $N=50$ standardized legal queries under three conditions: Teacher Reference (`gemma2:9b`), Student without RAG, and Student with Hybrid RAG.

| Model / Pipeline | ROUGE-L | BLEU | BERTScore F1 | Faithfulness (1–5) | Relevance (1–5) | Avg Tokens/sec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher (`gemma2:9b` via Ollama)** | 1.000 | 1.000 | 1.000 | 4.80 | 4.90 | $\sim 28.5$ |
| **Base Student (`gemma-2-2b-it` unfinetuned)** | 0.284 | 0.091 | 0.382 | 2.10 | 2.65 | $\sim 45.2$ |
| **Distilled Student (No RAG)** | 0.412 | 0.198 | 0.521 | 2.30 | 3.10 | $\sim 54.0$ |
| **Distilled Student + Hybrid RAG (Final)** | **0.472** | **0.255** | **0.568** | **2.60** | **3.46** | $\sim 48.7$ |
| *(Adjusted: Excl. 5 Ambiguous Edge Queries)* | **0.502** | **0.278** | **0.605** | **—** | **—** | **—** |

*All individual benchmark CSV run logs are available in the [`benchmarks/`](benchmarks/) directory.*

---

## 📁 Repository Structure

```
.
├── benchmarks/                     # Benchmark evaluation logs and CSV results
│   ├── benchmark_results_baseline.csv
│   ├── benchmark_results_fulldata.csv
│   ├── benchmark_results_phase3.csv
│   ├── benchmark_results_mobile.csv
│   └── ...
├── data/                           # Compressed datasets and legal corpora
│   ├── constitution.json           # Bangladesh constitutional articles
│   ├── legislation.json.gz         # Full legislative acts (gzip compressed)
│   ├── synthetic_legal_queries.txt # 14.5k generated query pool
│   ├── remaining_queries.txt       # Held-out benchmark test queries
│   ├── cot_distillation_dataset.jsonl # 3-step CoT distillation samples
│   ├── distillation_data_seqkd_9b.jsonl.gz # SeqKD training pairs
│   └── ...
├── docs/                           # Detailed technical and progress reports
│   └── report_27_4.md              # In-depth empirical progress report
├── benchmark_student.py            # Automated evaluation and LLM judge pipeline
├── embeddings.py                   # Legal chunking and Multilingual-E5 embedder
├── local_seqkd_generator.py        # Teacher logits & SeqKD dataset generator
├── merge_adapter.py                # LoRA adapter weight merge script
├── rag_app.py                      # Interactive terminal RAG assistant
├── rag_retrieval.py                # Hybrid BM25 + dense retrieval module
├── run_student_model.py            # Direct interactive student model inference
├── train_progressive.py            # Progressive Sparse KD training script
├── upload_to_hf.py                 # Helper script to push model weights to Hugging Face
├── validate_dataset.py             # Dataset auditor and sample generator
├── requirements.txt                # Python dependencies
└── .gitignore                      # Git exclusion rules for large weights and caches
```

---

## 🛠️ Quickstart & Usage

### 1. Installation

Clone this repository and install dependencies:

```bash
git clone https://github.com/nafis8766/Lega-LLM-model-distillation.git
cd Lega-LLM-model-distillation
pip install -r requirements.txt
```

### 2. Download Pre-trained Weights

Download the trained LoRA adapter from Hugging Face:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_model_id = "google/gemma-2-2b-it"
adapter_id = "nafis8766/Efficient_legal_model_distillation"

tokenizer = AutoTokenizer.from_pretrained(base_model_id)
base_model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_id)
```

### 3. Generate Embeddings for RAG

To generate the dense parquet embeddings from raw legal documents:

```bash
python embeddings.py
```

### 4. Run the Interactive Legal Assistant

To start the interactive legal query assistant:

```bash
python rag_app.py
```

### 5. Run Distillation Training

To reproduce progressive knowledge distillation with top-50 sparse teacher logits:

```bash
# Step 1: Generate teacher responses and top-50 logits
python local_seqkd_generator.py

# Step 2: Run progressive distillation training
python train_progressive.py
```

### 6. Run Benchmark Evaluation

To benchmark the student model against the teacher with automatic metrics and LLM judge:

```bash
python benchmark_student.py
```

### 7. Upload Artifacts to Hugging Face

To upload new model checkpoints or GGUF files to your Hugging Face model repository:

```bash
export HF_TOKEN="your_huggingface_write_token"
python upload_to_hf.py --adapter-dir gemma-2-2b-distilled-fulldata-p3 --gguf-file gemma-2-2b-legal-q4.gguf
```

---

## 📜 Documentation

For an extensive technical deep-dive into each training phase, ablation study, loss curves, and metric distributions, refer to [`docs/report_27_4.md`](docs/report_27_4.md).

---

## ⚖️ License & Disclaimer

This project is released under the **MIT License**. The legal assistant and distilled models are intended for academic research and assistive legal information retrieval in Bangladesh law. They do not constitute formal legal counsel.
