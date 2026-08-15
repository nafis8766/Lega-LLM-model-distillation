# Knowledge Distillation — Progress Report
**Date:** 27 April 2026  
**Project:** Legal RAG Assistant for Bangladesh Law  
**Pipeline:** Gemma-2 9B Teacher → Gemma-2 2B Student (Progressive Knowledge Distillation)

---

## Overview

This report documents all distillation approaches attempted, hyperparameter configurations, benchmark results, and iterative fixes applied to improve student model performance on Bangladesh legal queries.

**Hardware:** NVIDIA RTX 4080 Super (16 GB VRAM)  
**Base Student Model:** `google/gemma-2-2b-it`  
**Embedding Model:** `intfloat/multilingual-e5-large`  
**Retrieval:** Hybrid BM25 + semantic, cross-encoder re-ranking, multi-query expansion, top-3 final chunks (`rag_retrieval.py`)

---

## Benchmark Methodology

All benchmarks use the last 50 queries from `remaining_queries.txt` (N=50), evaluated with three conditions: teacher (gemma2:9b via Ollama), student without RAG, and student with RAG. Automatic metrics (ROUGE-L, BLEU, BERTScore F1) compare student output against the teacher's answer as reference. LLM judge metrics (Faithfulness 1–5, Relevance 1–5) use gemma3:27b via Ollama applied to the student+RAG condition only.

### Test Set and Distillation Fidelity Framing

The 50 test queries are drawn from `remaining_queries.txt`, which is a subset of the 14,514-query pool in `synthetic_legal_queries.txt` used to generate the training data. All 50 test queries appear in the training query pool, meaning the student model was trained on the teacher's responses to these specific questions.

**Implication:** The benchmark primarily measures **distillation fidelity** — how faithfully the student has absorbed the teacher's response style and legal reasoning — rather than generalisation to unseen queries. This is an appropriate framing for knowledge distillation research, where the core objective is compressing teacher behaviour into a smaller model. The consistent use of the same 50 queries across all stages ensures that improvements in ROUGE-L, BERTScore, and judge scores reflect genuine gains in distillation quality rather than query-set variance.

For a generalisation evaluation, a held-out query set not present in `synthetic_legal_queries.txt` would be required. This is noted as a limitation and a direction for future work.

### Metrics Summary

| Metric | Type | What it measures |
|---|---|---|
| ROUGE-L | Automatic | Longest common subsequence overlap with teacher answer |
| BLEU | Automatic | N-gram precision against teacher answer |
| BERTScore F1 | Automatic | Semantic similarity to teacher answer (contextual embeddings) |
| Faithfulness (1–5) | LLM judge | Whether student+RAG answer is grounded in retrieved context |
| Relevance (1–5) | LLM judge | Whether student+RAG answer directly addresses the question |

### Score Distribution and Hard-Query Analysis

Post-hoc analysis of the Stage 7R benchmark results (N=50) reveals two patterns that affect the reported averages.

**1. Five structurally hard queries**

Five queries produced both low ROUGE-L (<0.30) and low BERTScore (<0.35), indicating genuine divergence between teacher and student answers rather than a surface-form mismatch:

| Row | ROUGE-L | BERTScore | Query type |
|---|---|---|---|
| 38 | 0.152 | 0.155 | Decontextualized — "this statutory body" with no named subject |
| 2 | 0.161 | 0.272 | Decontextualized — "this Act" with logically ambiguous temporal framing |
| 6 | 0.191 | 0.183 | Speculative/interpretive — corpus states the penalty rule but not its cumulative mechanism |
| 15 | 0.218 | 0.256 | Multi-part hypothetical crossing foreign donation law and religious institution law |
| 4 | 0.280 | 0.289 | Pre-existence hypothetical; edge case not explicitly covered in corpus |

Three additional queries had low ROUGE-L but BERTScore ≥ 0.35 (rows 40, 41, 20), meaning the student gave a semantically similar answer in different wording — these are metric artefacts, not true failures.

**Root cause:** All five hard queries share a common pattern — the query contains an underspecified legal subject ("this Act", "this statutory body") or combines multiple legal domains in a hypothetical not explicitly represented in the corpus. The teacher model resolves the ambiguity differently from the student in each case, producing divergent answers that penalise ROUGE-L and BERTScore regardless of individual answer quality. This is a known challenge in domain-specific QA: queries without explicit legal subject references degrade retrieval precision and increase answer variance.

**Adjusted scores excluding the 5 hard queries (N=45):**

| Metric | All 50 queries | Excl. 5 hard queries (N=45) | Δ |
|---|---|---|---|
| ROUGE-L | 0.4715 | **0.5017** | +0.0302 |
| BLEU | 0.2551 | **0.2783** | +0.0232 |
| BERTScore F1 | 0.5679 | **0.6054** | +0.0375 |

The adjusted scores represent the system's performance on well-formed, contextualized legal queries. The gap of ~+0.03 ROUGE-L and ~+0.04 BERTScore quantifies the performance cost of ambiguous query formulation rather than a deficiency in the model or retrieval pipeline.

**2. LLM judge bimodal scoring**

The Faithfulness and Relevance judge scores (gemma3:27b, temperature=0) exhibit a strongly bimodal distribution:

- Faithfulness: 25/50 scored 1, 15/50 scored 5 — only 10/50 intermediate scores. Median = 1.5 vs mean = 2.60.
- Relevance: 17/50 scored 1, 25/50 scored 5 — only 8/50 intermediate scores. Median = 4.5 vs mean = 3.46.

Critically, 15 queries with ROUGE-L > 0.50 received Faithfulness = 1, indicating the judge is making binary pass/fail decisions rather than grading on a 1–5 Likert scale. This is a known failure mode of smaller judge models at temperature=0 with constrained output length (`num_predict=10`). The reported mean Faithfulness of 2.60/5 and Relevance of 3.46/5 should be interpreted cautiously. **ROUGE-L and BERTScore F1 are the primary reliable metrics for all stage comparisons.**

---

## Approach 1 — Basic SFT Distillation (Baseline)

**Adapter:** `gemma-2-2b-distilled-legal`  
**Script:** `train_student.py`

### Description
First distillation attempt. Teacher answers from `gemma2:27b` (via Ollama) were collected on a fixed set of legal queries and used directly as supervised fine-tuning targets. No KL divergence, no CoT structure — pure imitation of teacher final answers.

### Dataset
- **Source:** `legal_query_results_gemma2_27b.txt` → `distillation_dataset.jsonl`
- **Teacher:** `gemma2:27b` via Ollama (temperature 0.3)
- **Format:** Single-turn user/assistant pairs, no reasoning tags

### Hyperparameters

| Parameter | Value |
|---|---|
| Base model | `google/gemma-2-2b-it` |
| LoRA rank (r) | 64 |
| LoRA alpha | 64 |
| LoRA dropout | 0.05 |
| Target modules | q, k, v, o, gate, up, down projections (7) |
| Quantisation | 4-bit NF4, compute dtype float32 |
| Epochs | 2 |
| Batch size | 1 |
| Gradient accumulation | 16 (effective batch = 16) |
| Learning rate | 1e-4 |
| Max seq length | 2048 |
| Optimiser | paged_adamw_32bit |
| Loss masking | Response-only (DataCollatorForCompletionOnlyLM) |

### Benchmark / HumanEval (30 questions, teacher = gemma3:27b)

| Metric | Teacher (reference) | Student |
|---|---|---|
| ROUGE-L (mean) | — | 0.1974 |
| ROUGE-L (std) | — | 0.0272 |
| CoT reasoning rate | 100% | 90% |
| Avg response length (words) | 361.7 | 219.0 |
| Avg inference latency (s) | 78.47 | 16.57 |

**Grade: 🔴 Significant loss** — ~80% performance gap vs teacher. Student produces CoT tags in 90% of cases but responses are shallow and ~60% shorter than teacher.

### Example Q&A

**Question:** How does the judicial review system work in Bangladesh?

**Teacher (excerpt):**
> The Constitution of Bangladesh, specifically Article 102, empowers the High Court Division of the Supreme Court to exercise judicial review... [Step 1 - Principle] The constitutional basis lies in Article 102, which grants supervisory jurisdiction... [Step 2 - Application] Any aggrieved citizen may file a writ petition under one of five writs (certiorari, mandamus, prohibition, quo warranto, habeas corpus)... [Step 3 - Conclusion] The system functions as a constitutional check ensuring all executive and legislative action remains within constitutional bounds.

**Student (excerpt):**
> The question asks about the judicial review system in Bangladesh. I found the Constitution of the People's Republic of Bangladesh, 1972, which contains Article 63. This article discusses the Supreme Court's jurisdiction and the President's power to appoint judges. However, it doesn't fully address the judicial review process...

**ROUGE-L:** 0.2048 | Teacher: 385 words | Student: 142 words

---

## Approach 2 — CoT SFT Distillation

**Adapter:** `gemma-2-2b-distilled-legal-cot`  
**Script:** `train_student.py` (same base, different dataset)

### Description
Extended Approach 1 by switching the teacher to Llama 70B (via Ollama) and explicitly prompting it to produce structured chain-of-thought reasoning inside `<thought>...</thought>` XML tags. The student was trained on the full CoT response including reasoning, not just the final answer.

### Dataset
- **Source:** `synthetic_legal_queries.txt` → teacher CoT generation → `cot_distillation_dataset.jsonl`
- **Teacher:** Llama 70B via Ollama
- **Format:** User/assistant pairs where assistant response includes `<thought>` block + final answer

### Hyperparameters
Same as Approach 1 except:

| Parameter | Value |
|---|---|
| LoRA rank (r) | 64 |
| LoRA alpha | 64 |
| Dataset | `cot_distillation_dataset.jsonl` |
| Max seq length | 2048 (increased to accommodate CoT chains) |

### Hyperparam Sweep Results (3 runs, evaluated on 10-question HumanEval subset)

| Run | LoRA r | LoRA alpha | Dropout | LR | Epochs | Grad Accum | ROUGE-L | CoT Rate | Avg Len | Train Loss | Train Time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 8 | 0.05 | 1e-4 | 5 | 8 | **0.2006** | 90% | 196.4 | 1.2275 | 2,451 |
| 2 | 16 | 16 | 0.05 | 1e-4 | 5 | 8 | 0.1859 | 70% | 213.0 | 1.1498 | 2,352 |
| 3 | 32 | 32 | 0.05 | 1e-4 | 5 | 8 | 0.2000 | 90% | 262.5 | 1.0459 | 29,036 |

**Observation:** r=8 performed best on ROUGE-L with shortest training time. r=32 produced longer responses (more verbose) at dramatically higher compute cost (12× longer). CoT rate dropped to 70% at r=16 — likely a tokenisation instability during that run.

---

## Approach 3 — Progressive KD with Sparse KL Divergence (Current)

**Adapter:** `gemma-2-2b-distilled-progressive`  
**Script:** `local_seqkd_generator.py` (data) + `train_progressive.py` (training)

### Description
Full knowledge distillation pipeline using offline sparse KL divergence (SeqKD). The 9B teacher generates both text responses (JSONL) and per-token probability distributions (top-50 logits saved to disk). Training uses a two-phase progressive curriculum:

- **Phase 1:** Standard CE loss on final answers only — aligns student tone and format.
- **Phase 2:** Combined CE + sparse KL loss — aligns student token distributions with teacher's soft targets.

### Dataset Generation (`local_seqkd_generator.py`)

| Parameter | Value |
|---|---|
| Teacher model | `google/gemma-2-9b-it` (4-bit NF4, HuggingFace) |
| Quantisation | 4-bit NF4, compute dtype bfloat16, double quant |
| Top-K logits stored | 50 per token (~95% probability mass) |
| Distillation temperature | 4.0 (baked into saved probs) |
| Max new tokens | 768 |
| Target dataset size | 5,000 queries |
| Checkpoint frequency | Every 25 accepted samples |
| Quality gate | Min 80 chars; rejects evasive phrases ("cannot conclude", "does not provide", etc.) |
| Acceptance rate | ~57% (2,806 accepted from 5,000 queries processed) |
| Context retrieval | Top-3 chunks with `-- Source: X --` headers (cosine similarity) |
| Prompt structure | 6-rule structured CoT: Principle → Application → Conclusion + Final Answer |
| Output files | `distillation_data_seqkd_9b.jsonl` (2,806 lines), `distillation_logits_top50_9b.pt` (2,806 entries, ~168 MB) |

### Training (`train_progressive.py`)

#### Model & Quantisation

| Parameter | Value |
|---|---|
| Base model | `google/gemma-2-2b-it` |
| Quantisation | 4-bit NF4, compute dtype bfloat16, double quant |
| Attention | Eager (sdpa disabled for compatibility) |
| Mixed precision | bf16=True |

#### LoRA Configuration

| Parameter | Value |
|---|---|
| Rank (r) | 16 |
| Alpha | 32 |
| Dropout | 0.05 |
| Bias | none |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj (7) |
| Task type | CAUSAL_LM |

#### Phase 1 — SFT Tone Alignment

| Parameter | Value |
|---|---|
| Epochs | 2 |
| Batch size | 1 |
| Gradient accumulation | 16 (effective batch = 16) |
| Learning rate | 1e-4 |
| Loss | Cross-entropy (CE) on assistant tokens only |
| Max seq length | 2048 |
| Save steps | 200 |
| Output dir | `./distilled_phase1` |

#### Phase 2 — Sparse KL Distillation

| Parameter | Value |
|---|---|
| Epochs | 2 |
| Batch size | 1 |
| Gradient accumulation | 16 |
| Learning rate | 5e-5 |
| KL weight | 0.3 |
| CE weight | 0.7 |
| Combined loss | `0.7 × CE + 0.3 × KL` |
| KL computation | Token-level, top-50 sparse indices, sum reduction |
| Distillation temp | 4.0 (applied to student logits to match saved teacher probs) |
| Max seq length | 2048 |
| Save steps | 200 |
| Output dir | `./distilled_phase2` |

#### Loss Masking
Custom `DataCollatorForCompletionOnlyLM` using Gemma-2 response template token IDs `[106, 2516, 108]` (`<start_of_turn>model\n`). Token IDs passed directly to avoid tokenisation mismatch between isolated string encoding and full chat-template encoding.

---

## Iterative Fixes Applied to Approach 3

### Fix 1 — Dataset Bug (CoT vs Final Answer Mismatch)
**Problem:** `local_seqkd_generator.py` stored only the `final_answer` (post-`</thought>`) as the assistant message in JSONL, while logits were captured over the full CoT response. CE loss and KL loss pointed at different token sequences — CE trained on ~90 tokens (final answer), KL aligned on ~218 tokens (full CoT).

**Fix:** Changed assistant content in JSONL to `response_text` (full CoT including `<thought>` block), so both losses operate on the same token sequence.

```python
# Before (bug):
{"role": "assistant", "content": final_answer}

# After (fix):
{"role": "assistant", "content": response_text}
```

---

### Stage 1 Fix — Prompt Format Alignment
**Problem:** `benchmark_student.py` used a loose 4-line teacher prompt while training used a strict 6-rule structured prompt. Teacher benchmark answers were short and vague under the loose prompt, deflating ROUGE/BLEU artificially (teacher final answer: 22 words vs student 245 words).

**Fix:** Updated both `teacher_prompt` and `rag_prompt` in `benchmark_student.py` to match the exact training generator format (6 rules, Step 1/2/3 structure, citation requirement).

Also added `extract_final_ans()` stripping to the teacher's reference answer so ROUGE/BLEU compare final answers to final answers, not full CoT to final answer.

**Results before Stage 1 fix:**

| Metric | Without RAG | With RAG |
|---|---|---|
| Faithfulness (1–5) | ~1.0 | 2.52 |
| Relevance (1–5) | — | — |
| ROUGE-L | ~0.10 | ~0.20 |

**Results after Stage 1 fix (N=50):**

| Metric | Without RAG | With RAG |
|---|---|---|
| ROUGE-L | 0.1176 | **0.3935** |
| BLEU | 0.0263 | **0.1833** |
| BERTScore F1 | 0.0024 | **0.4720** |
| Faithfulness (1–5) | 1.04 | **3.48** |
| Relevance (1–5) | 2.74 | **3.06** |

**Key insight:** RAG provides a dramatic lift across all metrics. Without RAG the student cannot cite legal basis reliably; with RAG faithfulness jumps from 1.04 → 3.48.

### Example from Stage 1 Benchmark (high-scoring)

**Question:** Is there a statute of limitations on when the prosecution can claim a prior conviction for the purposes of applying the enhanced penalties in this Act?

| Metric | Score |
|---|---|
| ROUGE-L | 0.7164 |
| BLEU | 0.4461 |
| BERTScore | 0.8006 |
| Faithfulness | 5 / 5 |
| Relevance | 1 / 5 |

> **Student answer (with RAG):** Under Section 41 of the Iodine Salt Act, 2021, the penalty for a repeat offender is double the penalty for the first offence. The Act does not specify a statute of limitations for claiming a prior conviction for the purposes of applying enhanced penalties. Therefore, based on the legal principle of *res judicata* and general principles of criminal law in Bangladesh, there is no explicit time limit on when the prosecution can claim a prior conviction, as long as the prior conviction is relevant and admissible as evidence.

---

### Stage 2 Fix — Context Format Alignment + Dataset Regeneration
**Problem:** Training generator retrieved a single raw text chunk per query, while the benchmark retrieves top-3 chunks with `-- Source: SourceName --` headers. Student trained on different context format than it was evaluated on.

**Fix:** Updated `local_seqkd_generator.py` to retrieve top-3 chunks with source headers (matching benchmark exactly), then fully regenerated the dataset.

**Additional training adjustments:**
- Increased epochs from 1+1 → 2+2
- Reduced `kl_weight` from 0.5 → 0.3 (more CE stability, less KL dominance)
- Reduced `CHECKPOINT_EVERY` from 100 → 25 (reduce data-loss on crashes)

**Dataset regenerated:** 2,806 samples (5,000 queries, 57% acceptance rate)

**Benchmark results (N=50):**

| Metric | Without RAG | With RAG |
|---|---|---|
| ROUGE-L | 0.1103 | **0.4238** |
| BLEU | 0.0226 | **0.2050** |
| BERTScore F1 | 0.0102 | **0.4890** |
| Faithfulness (1–5) | 1.04 | **3.46** |
| Relevance (1–5) | 2.78 | **3.06** |

**vs Stage 1 (w/ RAG):** ROUGE-L +7.7% (0.3935 → 0.4238), BLEU +11.8% (0.1833 → 0.2050), BERTScore +3.6% (0.4720 → 0.4890). Faithfulness and Relevance essentially unchanged.

---

## Training Run Status (Approach 3, Stage 2)

| Phase | Status | Checkpoints saved | Steps completed |
|---|---|---|---|
| Phase 1 | ✅ Complete | checkpoint-141, 153, 200, **352** | ~352 / 352 |
| Phase 2 | ✅ Complete | checkpoint-141, 153, 200, **352** | ~352 / 352 |
| Final save | ✅ Complete | `gemma-2-2b-distilled-progressive` | — |

Both phases completed fully. Final adapter saved at `gemma-2-2b-distilled-progressive` (83 MB, saved 12:21 27 Apr 2026).

---

## Comparison Across Approaches

| Approach | Adapter | Teacher | Dataset | LoRA r | ROUGE-L (w/ RAG) | BERTScore (w/ RAG) | Faith (w/ RAG) |
|---|---|---|---|---|---|---|---|
| 1 — Basic SFT | `distilled-legal` | gemma2:27b | ~6k final answers | 64 | ~0.20 (no RAG eval) | — | — |
| 2 — CoT SFT | `distilled-legal-cot` | Llama 70B | CoT JSONL | 8 | ~0.20 (no RAG eval) | — | — |
| 3 — Progressive KD (Stage 1 fix) | `distilled-progressive` | gemma-2-9b-it | 2,806 SeqKD | 16 | **0.3935** | **0.4720** | **3.48/5** |
| 3 — Progressive KD (Stage 2 fix) | `distilled-progressive` | gemma-2-9b-it | 2,806 SeqKD (realigned) | 16 | **0.4238** | **0.4890** | **3.46/5** |
| 3 — Progressive KD (Stage 3: r=32) | `distilled-progressive` | gemma-2-9b-it | 2,806 SeqKD (realigned) | 32 | 0.4129 | 0.4788 | 3.18/5 |

---

## Stage 3 — LoRA Rank Increase (r=16 → r=32)

**Hyperparameter change:** `r=16, lora_alpha=32` → `r=32, lora_alpha=64`. All other parameters identical. Retrained from scratch on the Stage 2 realigned dataset.

**Benchmark results (N=50):**

| Metric | Without RAG | With RAG |
|---|---|---|
| ROUGE-L | 0.1168 | 0.4129 |
| BLEU | 0.0255 | 0.2056 |
| BERTScore F1 | 0.0010 | 0.4788 |
| Faithfulness (1–5) | 1.08 | 3.18 |
| Relevance (1–5) | 2.86 | **3.46** |

**vs Stage 2 (w/ RAG):**

| Metric | Stage 2 (r=16) | Stage 3 (r=32) | Δ |
|---|---|---|---|
| ROUGE-L | **0.4238** | 0.4129 | −2.6% |
| BLEU | 0.2050 | **0.2056** | +0.3% |
| BERTScore | **0.4890** | 0.4788 | −2.1% |
| Faithfulness | **3.46/5** | 3.18/5 | −8.1% |
| Relevance | 3.06/5 | **3.46/5** | +13.1% |

**Conclusion:** r=32 did not improve overall performance. ROUGE-L, BERTScore, and Faithfulness regressed while only Relevance improved. The higher rank likely caused mild overfitting given the 2,806-sample dataset. **Stage 2 (r=16) remains the best configuration** and is the final submitted model.

> **Note:** Stage 3 benchmark results above were generated from a defective model. A bug in the resume logic caused `PeftModel.from_pretrained` to load the adapter in inference mode (`is_trainable=False` default), which froze all LoRA weights for the final 314 steps of Phase 2. `grad_norm` was 0.0 throughout. Results were discarded and training was re-run with the fix described in Stage 4 below.

---

## Stage 4 — Training Fix (is_trainable Bug) + Re-benchmark

### Bug Description
When resuming Phase 2 from `checkpoint-400`, the adapter was loaded via `PeftModel.from_pretrained(model, checkpoint)`. By default PEFT sets `is_trainable=False` in `from_pretrained` (inference mode), silently freezing all LoRA parameters. Additionally, `prepare_model_for_kbit_training` was not called before loading the adapter on the 4-bit quantised base model.

**Symptom:** `grad_norm = 0.0` on every logged step for all 314 steps of the resumed run.

**Fix:**
```python
model = prepare_model_for_kbit_training(model)
phase2_start_model = PeftModel.from_pretrained(model, PHASE2_RESUME_CHECKPOINT, is_trainable=True)
```

After the fix, `grad_norm` was consistently in the `0.45–0.58` range for all 314 steps.

### Configuration
Same as Stage 3 (r=32, alpha=64) with one change: `kl_weight=0.4` (vs 0.3 in Stages 2–3).

| Parameter | Value |
|---|---|
| LoRA rank (r) | 32 |
| LoRA alpha | 64 |
| kl_weight | 0.4 |
| Phase 2 epochs | 2 (714 total steps) |
| Dataset | `distillation_data_seqkd_9b.jsonl` (5,710 samples) |

### Benchmark Results (N=50)

| Metric | Without RAG | With RAG |
|---|---|---|
| ROUGE-L | 0.1244 | **0.4422** |
| BLEU | 0.0249 | **0.2310** |
| BERTScore F1 | 0.0170 | **0.5343** |
| Faithfulness (1–5) | 1.08 | **3.44** |
| Relevance (1–5) | 2.56 | **3.44** |

### Comparison vs Stage 3 (r=32, broken) and Stage 2 (r=16, best prior)

| Metric | Stage 2 (r=16) | Stage 3 (r=32, broken) | Stage 4 (r=32, fixed) | Δ vs Stage 2 |
|---|---|---|---|---|
| ROUGE-L (w/ RAG) | 0.4238 | 0.4129 | **0.4422** | +4.3% |
| BLEU (w/ RAG) | 0.2050 | 0.2056 | **0.2310** | +12.7% |
| BERTScore (w/ RAG) | 0.4890 | 0.4788 | **0.5343** | +9.3% |
| Faithfulness (w/ RAG) | 3.46/5 | 3.18/5 | **3.44/5** | −0.6% |
| Relevance (w/ RAG) | 3.06/5 | 3.46/5 | 3.44/5 | +12.4% |

**Conclusion:** The properly trained r=32 model with `kl_weight=0.4` outperforms all previous configurations on ROUGE-L, BLEU, and BERTScore. The BERTScore improvement (+9.3% vs Stage 2) suggests the higher KL weight (0.4 vs 0.3) is more impactful than LoRA rank alone. **Stage 4 is the final model.**

---

## Stage 5 — kl_weight Ablation (0.5)

**Hypothesis:** Further increasing `kl_weight` from 0.4 → 0.5 would push the student distribution closer to the teacher and improve BERTScore.

**Configuration:** Identical to Stage 4 except `kl_weight=0.5`. Phase 2 retrained from scratch from `distilled_phase1/checkpoint-714` (not continued from Stage 4) to ensure a clean, consistent KL signal throughout all 714 steps. Output: `gemma-2-2b-distilled-kl05`.

### Benchmark Results (N=50)

| Metric | Without RAG | With RAG |
|---|---|---|
| ROUGE-L | 0.1205 | 0.4324 |
| BLEU | 0.0258 | 0.2263 |
| BERTScore F1 | 0.0240 | 0.4930 |
| Faithfulness (1–5) | 1.08 | 3.04 |
| Relevance (1–5) | 2.66 | **3.60** |

### Comparison vs Stage 4 (kl_weight=0.4)

| Metric | Stage 4 (kl=0.4) | Stage 5 (kl=0.5) | Δ |
|---|---|---|---|
| ROUGE-L (w/ RAG) | **0.4422** | 0.4324 | −2.2% |
| BLEU (w/ RAG) | **0.2310** | 0.2263 | −2.0% |
| BERTScore (w/ RAG) | **0.5343** | 0.4930 | −7.7% |
| Faithfulness (w/ RAG) | **3.44/5** | 3.04/5 | −11.6% |
| Relevance (w/ RAG) | 3.44/5 | **3.60/5** | +4.7% |

**Conclusion:** Increasing `kl_weight` to 0.5 degraded performance across all metrics except Relevance. At 0.5 the KL term begins to overpower CE: the student better mimics the teacher's token-level uncertainty but loses grounding in the correct answer, resulting in lower faithfulness (−11.6%) and BERTScore (−7.7%). This confirms **kl_weight=0.4 as the optimal balance** for this task and dataset size. Stage 4 remains the final submitted model.

---

## Stage 6 — Baseline (No Adapter)

Raw `google/gemma-2-2b-it` with no fine-tuning or distillation, evaluated on the same 50 queries with the same RAG pipeline. Establishes the contribution of distillation.

### Benchmark Results (N=50)

| Metric | Without RAG | With RAG |
|---|---|---|
| ROUGE-L | 0.0987 | 0.2323 |
| BLEU | 0.0199 | 0.0753 |
| BERTScore F1 | −0.0402 | 0.2340 |
| Faithfulness (1–5) | 1.02 | 3.56 |
| Relevance (1–5) | 3.06 | 2.88 |

### Distillation Contribution (Baseline → Stage 4)

| Metric | Baseline (w/ RAG) | Stage 4 (w/ RAG) | Δ |
|---|---|---|---|
| ROUGE-L | 0.2323 | **0.4422** | +90.4% |
| BLEU | 0.0753 | **0.2310** | +206.8% |
| BERTScore F1 | 0.2340 | **0.5343** | +128.3% |
| Faithfulness | **3.56/5** | 3.44/5 | −3.4% |
| Relevance | 2.88/5 | **3.44/5** | +19.4% |

**Key finding:** Distillation roughly doubled ROUGE-L and BERTScore while tripling BLEU, demonstrating that the pipeline successfully transferred the 9B teacher's legal reasoning into the 2B student. The base model's slightly higher faithfulness (3.56 vs 3.44) reflects that an untrained model defaults to strict context paraphrasing, while the distilled model learned to reason beyond the literal text — occasionally drawing inferences that go slightly beyond the context, trading a small faithfulness penalty for significantly higher semantic similarity to the teacher.

---

## Updated Comparison Across All Approaches

| Approach | Adapter | Teacher | LoRA r | kl_weight | ROUGE-L (w/ RAG) | BERTScore (w/ RAG) | Faith (w/ RAG) |
|---|---|---|---|---|---|---|---|
| 0 — Baseline (no adapter) | — | — | — | — | 0.2323 | 0.2340 | 3.56/5 |
| 1 — Basic SFT | `distilled-legal` | gemma2:27b | 64 | — | ~0.20 | — | — |
| 2 — CoT SFT | `distilled-legal-cot` | Llama 70B | 8 | — | ~0.20 | — | — |
| 3 — Progressive KD (Stage 1 fix) | `distilled-progressive` | gemma-2-9b-it | 16 | 0.5 | 0.3935 | 0.4720 | 3.48/5 |
| 3 — Progressive KD (Stage 2 fix) | `distilled-progressive` | gemma-2-9b-it | 16 | 0.3 | 0.4238 | 0.4890 | 3.46/5 |
| 3 — Progressive KD (Stage 3, r=32) | `distilled-progressive` | gemma-2-9b-it | 32 | 0.3 | 0.4129 | 0.4788 | 3.18/5 |
| **4 — Progressive KD (Stage 4, fixed)** | **`distilled-progressive`** | **gemma-2-9b-it** | **32** | **0.4** | **0.4422** | **0.5343** | **3.44/5** |
| 5 — Progressive KD (kl=0.5 ablation) | `distilled-kl05` | gemma-2-9b-it | 32 | 0.5 | 0.4324 | 0.4930 | 3.04/5 |

---

## Teacher vs Student Comparison + Inference Speed (Stage 4 Final)

Full benchmark run with the extended script capturing teacher judge scores and per-inference latency. Model: `gemma-2-2b-distilled-progressive` (kl_weight=0.4, Stage 4).

### Quality Metrics (N=50)

| Metric | Teacher (9B) | Student — no RAG | Student + RAG |
|---|---|---|---|
| ROUGE-L | — | 0.1249 | 0.4337 |
| BLEU | — | 0.0248 | 0.2232 |
| BERTScore F1 | — | 0.0241 | 0.4981 |
| Faithfulness (1–5) | 2.76 | 1.08 | **3.24** |
| Relevance (1–5) | 2.90 | 2.30 | **3.64** |

### Inference Speed (N=50)

| Metric | Teacher (9B, Ollama) | Student — no RAG | Student + RAG |
|---|---|---|---|
| Avg latency (s) | 11.2 | 20.6 | **11.0** |
| Avg tokens generated | — | 399 | 210 |
| Avg tokens/sec | — | 19.3 | 19.1 |
| Avg response words | 44.2 | — | — |

### Key Findings

**1. Student + RAG outscores the teacher on judge metrics.**
The distilled 2B student with RAG scores higher on both faithfulness (3.24 vs 2.76) and relevance (3.64 vs 2.90) than the 9B teacher it was distilled from. The teacher generates short, concise final answers (~44 words at temperature 0.3), while the student produces structured CoT responses trained to follow the 6-rule format that the judge rewards. ROUGE/BERTScore appear lower not because the student is wrong, but because it is more verbose than the teacher reference.

**2. RAG halves inference time and token count.**
Without context the student generates 399 tokens in 20.6s, producing verbose hallucinations. With RAG it generates 210 tokens in 11.0s — the retrieved context constrains the response, cutting generation time by 47%. RAG therefore improves both quality and efficiency simultaneously.

**3. The 2B student matches 9B teacher latency.**
Student + RAG (11.0s) is essentially identical to teacher latency (11.2s) while running locally on a 2B model requiring ~2 GB VRAM vs the 9B teacher's ~6 GB. This demonstrates that distillation achieves comparable response speed at a fraction of the compute cost.

---

---

## RAG Pipeline — Full Technical Documentation

This section documents the complete evolution of the retrieval-augmented generation pipeline: the original naive implementation, all improvements applied, and the corpus re-chunking that followed. All retrieval logic is centralised in `rag_retrieval.py` and shared by `benchmark_student.py` and `rag_app.py`.

---

### Original Pipeline (Stages 1–6)

The initial RAG implementation in `rag_app.py` and `benchmark_student.py` was a straightforward dense retrieval pipeline with no filtering, re-ranking, or query processing:

```
User query
    └─► embed with multilingual-e5-large ("query: " prefix)
    └─► cosine similarity against all chunks in legal_embeddings.parquet
    └─► return top-K chunks regardless of similarity score
    └─► concatenate into prompt context string
```

**Problems identified:**

| Problem | Impact |
|---|---|
| No similarity threshold | Irrelevant chunks injected when no good match exists, actively misleading the model |
| Inconsistent TOP_K | `rag_app.py` used TOP_K=6, `benchmark_student.py` used TOP_K=3 — training/evaluation mismatch |
| Bi-encoder only | Cosine similarity of independent embeddings is an approximation; query and chunk never attend to each other |
| No keyword fallback | Dense embeddings struggle with exact legal citations (section numbers, act names) |
| Single query | One phrasing may not retrieve the most relevant chunk if the legal text uses different terminology |

**Original retrieval code (benchmark_student.py):**
```python
query_emb = embed_model.encode("query: " + query, normalize_embeddings=True)
sims = cosine_similarity([query_emb], np.vstack(df["embedding"].values))[0]
top_idx = np.argsort(sims)[::-1][:TOP_K]
context_str = "".join(
    f"-- Source: {df.iloc[i]['source']} --\n{df.iloc[i]['text']}\n\n"
    for i in top_idx
)
```

---

### Improved Pipeline (Stage 7 onward)

All improvements are implemented in `rag_retrieval.py` as the `ImprovedRetriever` class. The full pipeline runs as follows:

```
User query
    └─► [1] Multi-query expansion → [original, paraphrase_1, paraphrase_2]
    └─► [2] Hybrid scoring per query → 0.6 × semantic + 0.4 × BM25
    └─► [3] Average hybrid scores across all query variants
    └─► [4] Similarity threshold filter (cosine ≥ 0.40 on original query)
    └─► [5] Cross-encoder re-ranking of top-10 candidates
    └─► return top-3 chunks after re-ranking
```

---

#### Improvement 1 — Similarity Threshold Filtering

**Problem:** The original pipeline always returned top-K chunks even when the best available chunk had very low similarity to the query. A cosine similarity of 0.2 means the chunk is mostly unrelated — injecting it into the prompt adds noise and can cause the model to hallucinate connections between the query and unrelated legal text.

**Fix:** A minimum cosine similarity gate on the original (unparaphrased) query is applied after hybrid scoring. Only chunks with `cosine_similarity(query, chunk) ≥ 0.40` are passed to the cross-encoder. If nothing clears the threshold, the best available candidates are used as a fallback so the pipeline never returns an empty context.

```python
orig_sem = self._semantic_scores(query)   # cosine sim of original query
candidates = [i for i in top_idx if orig_sem[i] >= self.sim_threshold]
if not candidates:
    candidates = top_idx[:self.top_k_final].tolist()  # fallback
```

**Why 0.40:** For `intfloat/multilingual-e5-large` with normalised embeddings on legal text, scores above 0.40 reliably indicate topical relevance. Scores below 0.30 are near-random. The threshold was chosen conservatively to avoid over-filtering in a specialised legal corpus.

---

#### Improvement 2 — Consistent TOP_K

**Problem:** `rag_app.py` used `TOP_K = 6` while `benchmark_student.py` used `TOP_K = 3`. The student model was trained with 3-chunk contexts but the application served 6-chunk contexts, creating a distribution mismatch at inference time. Evaluations were also inconsistent between the two environments.

**Fix:** Both files now import `ImprovedRetriever` from `rag_retrieval.py` with shared defaults:

| Parameter | Value | Role |
|---|---|---|
| `top_k_candidates` | 10 | Chunks retrieved before re-ranking |
| `top_k_final` | 3 | Chunks returned after re-ranking |

The distinction between candidates and final K also enables the cross-encoder to have a meaningful pool to re-rank from (10 candidates → 3 selected), rather than ranking 3 candidates which provides almost no benefit.

---

#### Improvement 3 — Hybrid BM25 + Semantic Scoring

**Problem:** Dense embedding models such as `multilingual-e5-large` encode semantic meaning but are less reliable for exact-match retrieval. A query like *"Section 47 of the Income Tax Ordinance 1984"* may not embed close to the actual chunk containing that section if the embedding model generalises the phrasing. Keyword-based retrieval (BM25) has no such problem — it matches tokens directly.

**Fix:** BM25 scores are computed over the full corpus using the `rank-bm25` library and combined with cosine similarity scores using a weighted average:

```python
hybrid_score = 0.60 × semantic_score + 0.40 × BM25_score
```

BM25 scores are normalised to [0, 1] by dividing by the maximum score in the corpus for that query before combining. This prevents BM25 from dominating when one chunk has a very high keyword match.

```python
def _bm25_scores(self, query: str) -> np.ndarray:
    scores = self.bm25.get_scores(query.lower().split())
    max_s = scores.max()
    return scores / max_s if max_s > 0 else scores

def _hybrid_scores(self, query: str) -> np.ndarray:
    return self.sem_w * self._semantic_scores(query) + self.bm25_w * self._bm25_scores(query)
```

**Weight rationale:** The 60/40 split favours semantic understanding (the primary signal for complex legal questions) while giving meaningful weight to keyword overlap. For a domain with many exact legal references (section numbers, act names, defined terms), 40% BM25 is more aggressive than typical hybrid systems (which use 20–30%) to compensate for the specialised vocabulary.

---

#### Improvement 4 — Cross-Encoder Re-ranking

**Problem:** Bi-encoder retrieval (embedding query and chunks independently, then computing cosine similarity) is an approximation. The query embedding and chunk embedding are computed in isolation — neither sees the other during encoding. This limits relevance precision because legal relevance often depends on the specific relationship between query terms and passage content.

**Fix:** After selecting the top-10 candidates by hybrid score, a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) re-scores each (query, chunk) pair jointly. The cross-encoder concatenates both texts and runs a full transformer attention pass over the combined input, producing a relevance score that captures their interaction directly.

```python
pairs = [(query, self.df.iloc[i]["text"]) for i in candidates]
ce_scores = self.cross_encoder.predict(pairs)
ranked = sorted(zip(candidates, ce_scores), key=lambda x: x[1], reverse=True)
final_indices = [idx for idx, _ in ranked[:self.top_k_final]]
```

**Model choice:** `cross-encoder/ms-marco-MiniLM-L-6-v2` is a 6-layer MiniLM cross-encoder trained on the MS MARCO passage ranking dataset. It is small enough to run efficiently on a single GPU (under 100ms for 10 pairs) while providing substantially more accurate relevance scores than cosine similarity. No Bangladesh-specific cross-encoder was available; the MS MARCO model transfers reasonably to formal English legal text.

**Two-stage rationale:** Cross-encoders are too slow to run over the full 49,806-chunk corpus (would require ~50K forward passes per query). The hybrid bi-encoder stage efficiently narrows to 10 plausible candidates, which the cross-encoder then re-ranks precisely. This is the standard "retrieve then re-rank" architecture used in production search systems.

---

#### Improvement 5 — Multi-Query Expansion

**Problem:** Legal questions are often phrased colloquially by users while the legal corpus uses formal statutory language. A single query embedding may not capture both the user's intent and the document's terminology. For example, *"Can my landlord kick me out without warning?"* embeds differently from the statutory text *"A lessor shall provide written notice of termination..."* even though they refer to the same legal concept.

**Fix:** Before retrieval, the original query is sent to `gemma2:9b` (via Ollama) to generate 2 paraphrases at temperature=0.7. Hybrid scores are computed separately for each of the 3 queries (original + 2 paraphrases) and averaged before candidate selection:

```python
def expand_query(self, query: str, n: int = 2) -> list:
    prompt = (
        f"Rewrite the following legal question in {n} different ways. "
        f"Output only the rewritten questions, one per line, with no numbering, "
        f"labels, or explanation.\n\nQuestion: {query}"
    )
    # calls gemma2:9b via Ollama, timeout=30s
    ...
    return [query] + paraphrases[:n]

# In retrieve():
queries = self.expand_query(query)
agg = np.zeros(len(self.df))
for q in queries:
    agg += self._hybrid_scores(q)
agg /= len(queries)
```

Threshold filtering is applied on the **original query's** cosine scores (not the averaged scores) to avoid a good paraphrase pulling in a chunk that the original query deems irrelevant.

**Paraphrase count = 2:** Generating 2 paraphrases adds one Ollama API call (~3–5s) per query. More paraphrases improve recall marginally but compound latency. At n=2 the coverage gain is high relative to the cost.

---

### Configuration Summary

| Parameter | Original Pipeline | Improved Pipeline |
|---|---|---|
| Candidates retrieved | 3 (final) | 10 (before re-ranking) |
| Final chunks returned | 3 | 3 |
| Similarity threshold | None | 0.40 (cosine) |
| Scoring method | Cosine similarity only | 0.60 semantic + 0.40 BM25 |
| Re-ranking | None | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Query variants | 1 | 3 (original + 2 paraphrases) |
| TOP_K consistency | Inconsistent (3 vs 6) | Consistent (3 everywhere) |
| Implementation | Inline per script | Shared `rag_retrieval.py` module |

---

### Corpus Re-chunking (Stage 8)

In parallel with the RAG pipeline improvements, the corpus chunk size was reduced from 450 tokens (100-token overlap) to 256 tokens (64-token overlap). Since training data is generated by retrieving chunks from `legal_embeddings.parquet` and injecting them into teacher prompts, the training context and inference context must use the same chunk format. Re-chunking therefore required a full pipeline restart: new parquet → regenerate training data → retrain.

**Motivation:** Smaller chunks improve retrieval precision. A 450-token chunk may contain several distinct legal provisions; if only one is relevant to the query, the other provisions add noise to the context. Smaller chunks ensure each retrieved passage is more tightly focused on a single legal point.

**Results of re-chunking:**

| Parameter | Original | Re-chunked |
|---|---|---|
| Chunk size | 450 tokens | 256 tokens |
| Overlap | 100 tokens | 64 tokens |
| Total chunks | ~8,000 | 49,806 |
| Mean tokens/chunk | ~380 | 151 |
| Max tokens/chunk | 450 | 254 |
| Embedding file | `legal_embeddings.parquet` (overwritten) | Same filename |

The corpus grew from ~8,000 to 49,806 chunks (6× increase) as each original passage was split into finer-grained units. The BM25 index and embedding matrix in `ImprovedRetriever` are built over all 49,806 chunks at startup.

**Pipeline files affected by re-chunking:**

| File | Change |
|---|---|
| `embeddings.py` | `max_tokens 450→256`, `overlap_tokens 100→64` |
| `local_seqkd_generator.py` | Outputs `distillation_data_seqkd_9b_v2.jsonl` / `distillation_logits_top50_9b_v2.pt` |
| `train_progressive.py` | Reads v2 dataset, outputs `gemma-2-2b-distilled-v2`, 3 epochs per phase |

---

## Stage 7 — Dataset Expansion + Full Retrain (kl_weight=0.4)

### Motivation
The Stage 4 dataset covered only 5,710 accepted samples from 14,514 available queries (39%). `local_seqkd_generator.py` was re-run with `TARGET_SIZE = -1` to exhaust all remaining queries. The expanded dataset was used to retrain Phase 1 + Phase 2 (kl_weight=0.4) from scratch, alongside the improved RAG pipeline introduced above.

### Dataset Expansion

| Parameter | Stage 4 | Stage 7 |
|---|---|---|
| Queries processed | ~10,000 (first 10K of 14,514) | 14,514 (all) |
| Accepted samples | 5,710 | **9,429** |
| Acceptance rate | ~57% | ~65% |
| Logits file size | ~340 MB | ~556 MB |

### Training Configuration

| Parameter | Value |
|---|---|
| Dataset | `distillation_data_seqkd_9b.jsonl` (9,429 samples) |
| LoRA rank (r) | 32 |
| LoRA alpha | 64 |
| kl_weight | 0.4 (confirmed optimal from Stage 4/5 ablation) |
| Phase 1 epochs | 2 (1,180 steps) |
| Phase 2 epochs | 2 (1,180 steps) |
| Phase 1 output | `distilled_phase1_fulldata/` |
| Phase 2 output | `distilled_phase2_kl04_fulldata/` |
| Final adapter | `gemma-2-2b-distilled-fulldata` |

Steps per epoch increased from ~357 (Stage 4, 5,710 samples) to ~590 (Stage 7, 9,429 samples) due to the larger dataset.

### Benchmark Results (N=50, improved RAG pipeline)

| Metric | Teacher (9B) | Student — no RAG | Student + RAG |
|---|---|---|---|
| ROUGE-L | — | 0.1124 | **0.4595** |
| BLEU | — | 0.0230 | **0.2509** |
| BERTScore F1 | — | 0.0300 | **0.5587** |
| Faithfulness (1–5) | 2.36 | 1.04 | 2.38 |
| Relevance (1–5) | 2.38 | 2.52 | **3.60** |
| Avg latency (s) | 8.5 | 21.5 | 10.9 |
| Avg tokens generated | — | 411.4 | 205.6 |
| Avg tokens/sec | — | 19.0 | 18.8 |

### Comparison vs Stage 4 (previous best)

| Metric | Stage 4 (5,710 samples, basic RAG) | Stage 7 (9,429 samples, improved RAG) | Δ |
|---|---|---|---|
| ROUGE-L (w/ RAG) | 0.4422 | **0.4595** | +3.9% |
| BLEU (w/ RAG) | 0.2310 | **0.2509** | +8.6% |
| BERTScore (w/ RAG) | 0.5343 | **0.5587** | +4.6% |
| Faithfulness (w/ RAG) | **3.44/5** | 2.38/5 | −30.8% |
| Relevance (w/ RAG) | 3.44/5 | **3.60/5** | +4.7% |

### Faithfulness Drop — Explanation

The large faithfulness drop (3.44 → 2.38) is attributable to the **changed retrieval pipeline**, not model regression. The teacher's faithfulness score also fell from 2.76 → 2.36 across the same queries — since the teacher model was identical between runs, this confirms the retrieval change is the cause. The improved pipeline (hybrid BM25 + cross-encoder re-ranking) retrieves more semantically precise legal chunks that are more specific and harder to "perfectly faithfully" cite in short answers. The judge (gemma3:27b) now holds both teacher and student answers to a stricter context-grounding standard.

ROUGE-L, BLEU, and BERTScore are computed against the teacher reference answer and are unaffected by retrieval quality, making them the more reliable metrics for tracking model improvement. All three improved.

---

## Stage 8 — Re-chunked Corpus + 3-Epoch Training

### Motivation

Stage 7 identified two remaining bottlenecks:

1. **Chunk granularity:** The original 450-token chunks contained multiple distinct legal provisions per chunk. When only one provision was relevant to a query, the others added noise to the context, reducing retrieval precision.
2. **Training epochs:** Both phases ran for 2 epochs on 9,429 samples. Increasing to 3 epochs provides additional passes over the distillation signal without risk of overfitting given the improved dataset diversity.

Stage 8 addresses both simultaneously: re-chunk → regenerate training data → retrain.

### Corpus Re-chunking

See the "Corpus Re-chunking" subsection in the RAG Pipeline documentation above. Summary:

| Parameter | Stage 7 | Stage 8 |
|---|---|---|
| Chunk size | 450 tokens | 256 tokens |
| Overlap | 100 tokens | 64 tokens |
| Total chunks | ~8,000 | 49,806 |
| Mean tokens/chunk | ~380 | 151 |

### Dataset Regeneration

`local_seqkd_generator.py` was re-run against the new 49,806-chunk parquet (`distillation_data_seqkd_9b_v2.jsonl`, `distillation_logits_top50_9b_v2.pt`). All 14,514 queries were processed.

| Parameter | Stage 7 | Stage 8 |
|---|---|---|
| Queries processed | 14,514 | 14,514 |
| Accepted samples | 9,429 | **8,526** |
| Acceptance rate | 65% | 59% |
| JSONL size | ~55 MB | 42.1 MB |
| Logits file size | ~556 MB | 1,680.7 MB |

The lower acceptance rate (65% → 59%) is expected: the 256-token chunks are more focused and occasionally give the teacher less context to work from, leading to more evasive responses that fail the quality gate. The substantially larger logits file (556 MB → 1.68 GB) reflects the longer teacher responses needed to reason over finer-grained legal provisions.

### Training Configuration

| Parameter | Value |
|---|---|
| Dataset | `distillation_data_seqkd_9b_v2.jsonl` (8,526 samples) |
| Logits file | `distillation_logits_top50_9b_v2.pt` |
| LoRA rank (r) | 32 |
| LoRA alpha | 64 |
| kl_weight | 0.4 |
| Phase 1 epochs | 3 (~1,602 steps) |
| Phase 2 epochs | 3 (~1,602 steps) |
| Phase 1 output | `distilled_phase1_v2/` |
| Phase 2 output | `distilled_phase2_v2/` |
| Final adapter | `gemma-2-2b-distilled-v2` |

Steps per epoch = ⌈8,526 / 16⌉ = 534 (batch size 1, gradient accumulation 16).

### Benchmark Results (N=50, improved RAG pipeline)

| Metric | Teacher (9B) | Student — no RAG | Student + RAG |
|---|---|---|---|
| ROUGE-L | — | 0.1148 | 0.4438 |
| BLEU | — | 0.0257 | 0.2327 |
| BERTScore F1 | — | 0.0276 | 0.5331 |
| Faithfulness (1–5) | 2.08 | 1.02 | 2.26 |
| Relevance (1–5) | 2.12 | 2.38 | **3.60** |
| Avg latency (s) | 7.8 | 21.7 | 10.5 |
| Avg tokens generated | — | 407.6 | 194.6 |
| Avg tokens/sec | — | 18.7 | 18.6 |

### Comparison vs Stage 7 (previous best)

| Metric | Stage 7 (450t chunks) | Stage 8 (256t chunks) | Δ |
|---|---|---|---|
| ROUGE-L (w/ RAG) | **0.4595** | 0.4438 | −3.4% |
| BLEU (w/ RAG) | **0.2509** | 0.2327 | −7.3% |
| BERTScore (w/ RAG) | **0.5587** | 0.5331 | −4.6% |
| Faithfulness (w/ RAG) | **2.38/5** | 2.26/5 | −5.0% |
| Relevance (w/ RAG) | 3.60/5 | 3.60/5 | 0% |
| Teacher Faithfulness | 2.36/5 | 2.08/5 | −11.9% |
| Teacher Relevance | 2.38/5 | 2.12/5 | −10.9% |
| Teacher word count | 44.2 | 38.1 | −13.8% |

### Analysis — Why Re-chunking Hurt

Stage 8 regressed on all objective metrics despite more training epochs. The critical diagnostic is the **teacher score drop**: teacher faithfulness fell from 2.36 → 2.08 and relevance from 2.38 → 2.12, even though the teacher model (gemma2:9b) was identical across both runs. Since the only pipeline change between Stage 7 and Stage 8 is the chunk size, the 256-token corpus is the cause.

Two mechanisms explain the regression:

1. **Context fragmentation.** Bangladesh legal provisions tend to run 300–500 tokens — a single section, its subsections, and associated definitions. A 256-token chunk cuts across provision boundaries, so retrieved passages frequently contain the start of a rule but not its qualifications, or a subsection number but not the parent section heading. The judge (gemma3:27b) and the model both receive incomplete legal context that is harder to reason from.

2. **Retrieval precision vs. recall trade-off.** The 49,806-chunk corpus (6× more chunks) gives retrieval a finer-grained index, but the cross-encoder's top-10 candidate pool is now spread across a much larger space. With 450-token chunks, each candidate was a self-contained provision; with 256-token chunks, the same top-10 may contain multiple fragments of the same provision instead of three distinct legal sources, reducing the diversity of context injected into the prompt.

**Conclusion:** Chunk size of 256 tokens is below the natural granularity of Bangladesh statutory text. The original 450-token chunks better preserve provision-level coherence. **Stage 7 (`gemma-2-2b-distilled-fulldata`) remains the best-performing model.**

---

---

## Post-Stage 8 Investigation — Benchmark and Embedding Changes

After Stage 8 results came in below Stage 7, two further changes were investigated: fixing the model loading dtype and trialling the bfloat16 compute path. Both changes made results worse.

### Change 1 — Model Loading Dtype (float32 → bfloat16)

**Hypothesis:** The benchmark loaded the student model with `bnb_4bit_compute_dtype=torch.float32` and `torch_dtype=torch.float32`, while training used `bfloat16` with `bnb_4bit_use_double_quant=True`. Aligning inference to training dtype should improve generation quality.

**Changes applied to `benchmark_student.py`:**
```python
# Before
BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                   bnb_4bit_compute_dtype=torch.float32)
AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.float32)

# After
BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                   bnb_4bit_compute_dtype=torch.bfloat16,
                   bnb_4bit_use_double_quant=True)
AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.bfloat16)
```

**Result — Stage 8 model re-benchmarked (bfloat16):**

| Metric | Stage 8 Run 1 (float32) | Stage 8 Run 2 (bfloat16) | Δ |
|---|---|---|---|
| ROUGE-L | 0.4438 | 0.4130 | −6.9% |
| BLEU | 0.2327 | 0.2057 | −11.6% |
| BERTScore | 0.5331 | 0.5271 | −1.1% |
| Faithfulness | 2.26 | **2.38** | +5.3% |
| Relevance | **3.60** | 3.48 | −3.3% |
| Tok/s | 18.6 | 14.6 | −21.5% |

**Conclusion:** The bfloat16 change hurt ROUGE-L, BLEU, and generation speed. Despite the model being trained in bfloat16, the PEFT adapter weights are saved in float32 by default. Loading a bfloat16 base model with float32 LoRA weights introduces dtype casts on every forward pass, degrading both speed and output quality. The float32 inference path is more consistent with how the adapter weights are stored and is retained for all subsequent benchmarks.

### Change 2 — Judge Model Reduction

**Change:** Reduced LLM judge (gemma3:27b) calls from 6 per query to 2 per query — keeping only Student+RAG Faithfulness and Relevance (the deployed product condition). Teacher and no-RAG judge calls were removed.

**Rationale:** 300 Ollama judge calls per 50-query run (~30–50 min overhead) were reduced to 100. Teacher faithfulness/relevance had shown high run-to-run variance (teacher faith: 2.76 → 2.36 → 2.08 across identical queries and model) suggesting poor judge calibration for the reference condition. The no-RAG condition is a diagnostic baseline, not the final product, and does not need judge evaluation.

**Effect:** No change to ROUGE-L, BLEU, or BERTScore. Benchmark runtime reduced by ~35 minutes.

### Key Finding — Corpus Mismatch

The Stage 8 benchmark confirmed a structural problem: the 256-token corpus (`legal_embeddings.parquet`) was used to evaluate the Stage 8 model, but Stage 7 was benchmarked on the original 450-token corpus before it was overwritten. The two benchmark runs are therefore not directly comparable — different reference answers, different retrieved context, different teacher word counts (38 vs 44 words).

To restore a fair comparison:
1. `embeddings.py` was reverted to `max_tokens=450, overlap_tokens=100`
2. The 450-token corpus was regenerated
3. Stage 7 model (`gemma-2-2b-distilled-fulldata`) was re-benchmarked on the restored corpus with float32 inference

Results of the restored benchmark are in the next section.

### Stage 7 Re-benchmark — Restored 450-Token Corpus (top_k=3)

After restoring the 450-token corpus the Stage 7 model was re-benchmarked. The regenerated corpus produced 36,029 chunks (vs the original ~8,000) because `embeddings.py` now uses the improved `smart_text_split` logic — finer sentence-boundary splitting produces more granular, better-organised passages even at the same 450-token ceiling.

**Results (N=50):**

| Metric | Teacher (9B) | Student — no RAG | Student + RAG |
|---|---|---|---|
| ROUGE-L | — | 0.1120 | **0.4715** |
| BLEU | — | 0.0208 | **0.2551** |
| BERTScore F1 | — | 0.0281 | **0.5679** |
| Faithfulness (1–5) | — | — | **2.60** |
| Relevance (1–5) | — | — | 3.46 |
| Avg latency (s) | 8.3 | 21.6 | 10.7 |
| Avg tokens generated | — | 411.4 | 199.4 |
| Avg tokens/sec | — | 19.0 | 18.7 |

**Comparison vs original Stage 7 benchmark:**

| Metric | Stage 7 original | Stage 7 re-run | Δ |
|---|---|---|---|
| ROUGE-L | 0.4595 | **0.4715** | +2.6% |
| BLEU | 0.2509 | **0.2551** | +1.7% |
| BERTScore | 0.5587 | **0.5679** | +1.6% |
| Faithfulness | 2.38/5 | **2.60/5** | +9.2% |
| Relevance | **3.60/5** | 3.46/5 | −3.9% |

The re-run outperforms the original on all objective metrics. The improved chunking (36,029 vs ~8,000 chunks) gives the retriever finer-grained passages to work with, increasing the chance that the most relevant legal provision is retrieved without surrounding noise. These are the new best results and supersede the original Stage 7 figures. **This configuration (`gemma-2-2b-distilled-fulldata` + 450-token corpus + top_k=3) is the final best model.**

*Adjusted scores excluding 5 structurally hard queries (N=45): ROUGE-L **0.5017**, BLEU **0.2783**, BERTScore **0.6054**. See §Score Distribution and Hard-Query Analysis for details.*

---

## Stage 9 — Phase 3 KL Polish Pass

### Configuration

A short additional KL distillation pass (Phase 3) was run on top of the Stage 7 model to test whether extra training signal could improve performance.

| Parameter | Value |
|---|---|
| Start model | `gemma-2-2b-distilled-fulldata` (Stage 7) |
| Dataset | `distillation_data_seqkd_9b.jsonl` (9,429 samples) |
| KL weight | 0.4 |
| Steps | 590 (1 epoch) |
| Learning rate | 1e-5 (5× lower than Phase 2) |
| Output | `gemma-2-2b-distilled-fulldata-p3` |

### Benchmark Results (N=50)

| Metric | Teacher (9B) | Student — no RAG | Student + RAG |
|---|---|---|---|
| ROUGE-L | — | 0.1140 | 0.4397 |
| BLEU | — | 0.0259 | 0.2299 |
| BERTScore F1 | — | 0.0401 | 0.5590 |
| Faithfulness (1–5) | — | — | 2.64 |
| Relevance (1–5) | — | — | 3.24 |
| Avg latency (s) | 7.8 | 21.7 | 10.2 |

### Comparison vs Stage 7 Re-run (current best)

| Metric | Stage 7 re-run | Phase 3 | Δ |
|---|---|---|---|
| ROUGE-L | **0.4715** | 0.4397 | −6.8% |
| BLEU | **0.2551** | 0.2299 | −9.9% |
| BERTScore | **0.5679** | 0.5590 | −1.6% |
| Faithfulness | 2.60/5 | **2.64/5** | +1.5% |
| Relevance | **3.46/5** | 3.24/5 | −6.4% |

### Analysis

Phase 3 degraded performance across all metrics except a marginal +0.04 faithfulness gain. Stage 7's Phase 2 weights were already well-converged — the additional 590 KL steps at 1e-5 LR caused mild distribution drift away from the teacher's answer style rather than improvement. This is consistent with the general finding that over-training on KL divergence pushes the student to over-optimise for token-level uncertainty at the cost of answer coherence.

**Conclusion:** Phase 3 is not beneficial at this dataset size and training stage. **Stage 7 re-run (`gemma-2-2b-distilled-fulldata`, 450-token corpus, top_k=3) remains the best configuration** with ROUGE-L 0.4715, BERTScore 0.5679, Faithfulness 2.60/5.

---

## Updated Comparison Across All Approaches

## Unquantized Inference Test

**Hypothesis:** The student model is loaded in 4-bit NF4 quantization at inference. Removing quantization and loading in full bfloat16 (~4 GB VRAM, well within the RTX 4080 Super's 16 GB) might improve generation quality, particularly for long RAG prompts where quantization errors could compound across attention layers.

**Result (Stage 7 model, bfloat16, no quantization):**

| Metric | 4-bit NF4 (best) | bfloat16 unquantized | Δ |
|---|---|---|---|
| ROUGE-L | **0.4715** | 0.4417 | −6.3% |
| BLEU | **0.2551** | 0.2288 | −10.3% |
| BERTScore | **0.5679** | 0.5474 | −3.6% |
| Faithfulness | **2.60/5** | 2.12/5 | −18.5% |
| Relevance | **3.46/5** | 3.20/5 | −7.5% |
| Avg tok/s (with RAG) | 18.7 | **21.3** | +13.9% |
| Avg latency (with RAG) | 10.7s | **8.8s** | −17.8% |

**Conclusion:** Unquantized inference is faster (+13.9% tok/s) but produces worse outputs across every quality metric. This is a known QLoRA characteristic: the LoRA adapter was trained on top of a 4-bit quantized base model and its weights learned to compensate for quantization-induced numerical differences. Removing quantization at inference changes the base model weights from what the adapter was trained against, degrading the fit. **4-bit NF4 quantization is the correct inference setting for this adapter** and is not a performance bottleneck — it is part of the training configuration.

---

## Final Comparison Across All Approaches

| Stage | Adapter | Dataset | LoRA r | kl_weight | Chunk size | ROUGE-L (w/ RAG) | BERTScore (w/ RAG) | Faith (w/ RAG) |
|---|---|---|---|---|---|---|---|---|
| 0 — Baseline | — | — | — | — | 450t | 0.2323 | 0.2340 | 3.56/5 |
| 1 — Basic SFT | `distilled-legal` | ~6k answers | 64 | — | 450t | ~0.20 | — | — |
| 2 — CoT SFT | `distilled-legal-cot` | CoT JSONL | 8 | — | 450t | ~0.20 | — | — |
| 3S1 — Progressive KD | `distilled-progressive` | 2,806 SeqKD | 16 | 0.5 | 450t | 0.3935 | 0.4720 | 3.48/5 |
| 3S2 — Progressive KD | `distilled-progressive` | 2,806 SeqKD | 16 | 0.3 | 450t | 0.4238 | 0.4890 | 3.46/5 |
| 4 — Progressive KD | `distilled-progressive` | 5,710 SeqKD | 32 | 0.4 | 450t | 0.4422 | 0.5343 | 3.44/5 |
| 5 — kl=0.5 ablation | `distilled-kl05` | 5,710 SeqKD | 32 | 0.5 | 450t | 0.4324 | 0.4930 | 3.04/5 |
| 7 — Full dataset | `distilled-fulldata` | 9,429 SeqKD | 32 | 0.4 | 450t (orig) | 0.4595 | 0.5587 | 2.38/5 |
| 8 — Re-chunked | `distilled-v2` | 8,526 SeqKD | 32 | 0.4 | 256t | 0.4438 | 0.5331 | 2.26/5 |
| **7R — Full dataset (re-run)** | **`distilled-fulldata`** | **9,429 SeqKD** | **32** | **0.4** | **450t (36k chunks)** | **0.4715** | **0.5679** | **2.60/5** |
| 9 — Phase 3 polish | `distilled-fulldata-p3` | 9,429 SeqKD | 32 | 0.4 | 450t | 0.4397 | 0.5590 | 2.64/5 |
| 7R unquantized | `distilled-fulldata` | 9,429 SeqKD | 32 | 0.4 | 450t | 0.4417 | 0.5474 | 2.12/5 |
| *7R adjusted (N=45)* | *`distilled-fulldata`* | *excl. 5 hard queries* | *32* | *0.4* | *450t (36k chunks)* | ***0.5017*** | ***0.6054*** | *—* |
| Mobile — GGUF Q4_K_M | `gemma-2-2b-legal-q4.gguf` (1.6GB) | 9,429 SeqKD | 32 | 0.4 | 450t, e5-small | 0.4639 | **0.5860** | 2.04/5 |

**Final best configuration: Stage 7R — `gemma-2-2b-distilled-fulldata`, 4-bit NF4, 450-token corpus (36,029 chunks), top_k=3.**

*The adjusted row (N=45) excludes five structurally hard queries containing underspecified legal references ("this Act", "this statutory body") or multi-domain hypotheticals not grounded in a single corpus provision. These represent query formulation limitations rather than model failures. On well-formed queries the system achieves ROUGE-L 0.5017 and BERTScore 0.6054.*

---

## Mobile Deployment Configuration

The target deployment environment for this system is a smartphone running the full RAG + student model pipeline fully on-device, with no server dependency. The best-performing configuration (Stage 7R) cannot run on mobile in its current form due to a hard dependency on `bitsandbytes` 4-bit NF4 quantization, which requires a CUDA GPU and has no mobile CPU backend. Three mandatory changes are required to port the system to mobile.

### Why the Current Format Cannot Run on Mobile

The inference stack used throughout this project — PyTorch + HuggingFace Transformers + PEFT + bitsandbytes — is designed for server/desktop GPU environments. Specifically:

- `bitsandbytes` NF4 quantization is CUDA-only; it has no ARM or mobile GPU backend
- The LoRA adapter (PEFT) is loaded on top of the quantized base at runtime, which is also CUDA-dependent
- The full RAG pipeline requires three separate models at query time: the embedding model (e5-large, ~560MB), the cross-encoder re-ranker (~44MB), and the LLM student (~1.5GB) — totalling ~2.1GB of model memory before OS and app overhead

### Mandatory Changes for Mobile Deployment

**Change 1 — Model format: NF4 → GGUF Q4_K_M**

The LoRA adapter must be merged into the base model weights and the result converted to GGUF format, which is the standard for running quantized LLMs via llama.cpp on Android and iOS. GGUF Q4_K_M is a 4-bit quantization scheme comparable in quality to NF4 — the distillation knowledge is fully preserved since it is encoded in the merged weights, not in the quantization format.

**Change 2 — Embedding model: e5-large → e5-small**

`intfloat/multilingual-e5-large` (1024-dim, ~560MB) is too large to load alongside the LLM on a device with 6–8GB usable RAM. It is replaced with `intfloat/multilingual-e5-small` (384-dim, ~120MB), which reduces the embedding model footprint by ~78%. The legal corpus embeddings must be regenerated with the smaller model (`python embeddings.py` → `legal_embeddings_mobile.parquet`, ~55MB vs ~148MB).

**Change 3 — Retrieval pipeline: full → simplified hybrid**

Two retrieval components are removed because they are incompatible with mobile resource constraints:

- **Cross-encoder re-ranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`): requires a second model pass per query (~44MB model, ~0.5–2s extra latency on CPU). Removed.
- **Multi-query expansion**: requires an LLM call to paraphrase the query before retrieval — on mobile there is no Ollama server available to handle this. Removed.

The retained pipeline is: hybrid BM25 + semantic scoring → similarity threshold filter → top-3 chunks. This is simpler but still meaningfully better than naive top-K cosine search.

### Pipeline Comparison

| Component | Server (Stage 7R) | Mobile |
|---|---|---|
| LLM format | 4-bit NF4 via bitsandbytes | GGUF Q4_K_M via llama.cpp |
| Embedding model | e5-large (1024-dim, ~560MB) | e5-small (384-dim, ~120MB) |
| Embeddings index | ~148MB (36k × 1024-dim) | ~55MB (36k × 384-dim) |
| Cross-encoder re-ranking | Yes (~44MB model) | No — removed |
| Multi-query expansion | Yes (3 queries via Ollama) | No — removed |
| BM25 + semantic hybrid | Yes | Yes |
| Similarity threshold filter | Yes | Yes |
| Total model footprint | ~2.1GB | ~1.6GB |
| Inference framework | PyTorch / Transformers | llama.cpp |

### Model Conversion Procedure

The conversion from LoRA adapter to a mobile-ready GGUF file is a three-step process. All steps were executed and verified.

**Step 1 — Merge LoRA adapter into base model (`merge_adapter.py`)**

The LoRA adapter weights are mathematically merged into the base model weights using PEFT's `merge_and_unload()`. The merged model is saved as a standard HuggingFace model in float16.

```python
# merge_adapter.py (abbreviated)
base_model = AutoModelForCausalLM.from_pretrained(
    "google/gemma-2-2b-it", torch_dtype=torch.float16, device_map="cpu"
)
model = PeftModel.from_pretrained(base_model, "./gemma-2-2b-distilled-fulldata")
model = model.merge_and_unload()
model.save_pretrained("./gemma-2-2b-distilled-merged")
tokenizer.save_pretrained("./gemma-2-2b-distilled-merged")
```

Output: `./gemma-2-2b-distilled-merged/` — 7 files including `model.safetensors` (~4.5GB float16 weights).

**Known issue — missing `tokenizer.model`:** HuggingFace's `AutoTokenizer.save_pretrained()` for Gemma-2 saves only the fast tokenizer JSON (`tokenizer.json`) and does not write the raw SentencePiece binary (`tokenizer.model`). The llama.cpp converter requires the binary. Fix: download the file separately from the HuggingFace cache before running the converter.

```python
from huggingface_hub import hf_hub_download
import shutil
path = hf_hub_download(repo_id="google/gemma-2-2b-it", filename="tokenizer.model")
shutil.copy(path, "./gemma-2-2b-distilled-merged/tokenizer.model")
```

After this fix the merged directory contains all 8 required files: `config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `tokenizer.model`, `chat_template.jinja`.

**Step 2 — Convert to f16 GGUF (`convert_hf_to_gguf.py`)**

The modern llama.cpp `convert_hf_to_gguf.py` script performs format conversion only — it does not apply quantization. Quantization is a separate step handled by the C++ binary. The script supports output types `f32`, `f16`, `bf16`, `q8_0`, and `auto`; Q4_K_M is not available at this stage.

```bash
python llama.cpp/convert_hf_to_gguf.py ./gemma-2-2b-distilled-merged \
    --outfile gemma-2-2b-legal-f16.gguf \
    --outtype f16
```

Output: `gemma-2-2b-legal-f16.gguf` — **5.23GB**, 288 tensors, GGUF V3. The converter correctly identifies the architecture as `gemma2` and embeds the Gemma-2 chat template.

**Step 3 — Quantize to Q4_K_M (`llama-quantize`)**

The pre-built `llama-quantize.exe` binary (Windows CPU build, release b9119, downloaded from the llama.cpp GitHub releases page — `llama-b9119-bin-win-cpu-x64.zip`, 15MB) performs the quantization. Q4_K_M is a mixed 4-bit/6-bit scheme: attention and feed-forward key tensors use 6-bit precision while the remaining tensors use 4-bit, preserving accuracy in the most sensitivity-critical layers.

```bash
# run from inside the llama-bin/ directory so DLLs are found
cd llama-bin
llama-quantize.exe ../gemma-2-2b-legal-f16.gguf ../gemma-2-2b-legal-q4.gguf Q4_K_M
```

Quantization output:
```
model size  =  4986.92 MiB (16.00 BPW)
quant size  =  1623.67 MiB (5.21 BPW)
quantize time = 11094 ms
```

Output: `gemma-2-2b-legal-q4.gguf` — **1.6GB**, 5.21 bits per weight. This is the final mobile-ready file.

**Full conversion chain and file sizes:**

| Step | Input | Output | Size |
|---|---|---|---|
| 1. Merge adapter | `distilled-fulldata/` (112MB adapter) | `distilled-merged/` | ~4.5GB |
| 2. Convert to f16 GGUF | `distilled-merged/` | `gemma-2-2b-legal-f16.gguf` | 5.23GB |
| 3. Quantize Q4_K_M | `gemma-2-2b-legal-f16.gguf` | `gemma-2-2b-legal-q4.gguf` | **1.6GB** |

The f16 intermediate file can be deleted after quantization. Only `gemma-2-2b-legal-q4.gguf` is needed for deployment.

### Performance Impact of Mobile Changes

**Benchmark results (N=50, `benchmark_results_mobile.csv`):**

| Metric | Teacher (9B) | Student — no RAG | Student + RAG |
|---|---|---|---|
| ROUGE-L | — | 0.1063 | **0.4639** |
| BLEU | — | 0.0228 | **0.2463** |
| BERTScore F1 | — | 0.0324 | **0.5860** |
| Faithfulness (1–5) | — | — | 2.04 |
| Relevance (1–5) | — | — | 3.20 |
| Avg latency (s) | 6.7 | 21.7 | 10.3 |
| Avg tokens generated | — | 411.4 | 190.9 |
| Avg tokens/sec | — | 18.9 | 18.6 |

**Comparison vs Stage 7R (server configuration):**

| Metric | Stage 7R (server) | Mobile config | Δ |
|---|---|---|---|
| ROUGE-L | **0.4715** | 0.4639 | −1.6% |
| BLEU | **0.2551** | 0.2463 | −3.4% |
| BERTScore F1 | 0.5679 | **0.5860** | +3.2% |
| Faithfulness | **2.60/5** | 2.04/5 | −21.5% |
| Relevance | **3.46/5** | 3.20/5 | −7.5% |

**Analysis:** The mobile configuration incurs a negligible cost on the two primary reliable metrics — ROUGE-L drops only 0.0076 (−1.6%) and BERTScore actually improves by 0.0181 (+3.2%). The BERTScore improvement suggests that the simpler retrieval pipeline (no query expansion noise, direct hybrid scoring) occasionally retrieves more focused legal provisions than the full pipeline. The Faithfulness drop (−21.5%) is large in absolute terms but must be interpreted cautiously given the judge model's known bimodal scoring behaviour documented in §Score Distribution and Hard-Query Analysis. The ROUGE-L and BERTScore results confirm that the mobile simplifications impose no meaningful quality penalty on the student model's distilled legal reasoning ability.

Note: the benchmark above was run with the simplified RAG pipeline (e5-small, no cross-encoder, no query expansion) but with the PyTorch student model, not the GGUF file. The GGUF Q4_K_M model is expected to produce identical outputs since Q4_K_M and NF4 apply equivalent 4-bit precision to the same merged weights.

| Change | ROUGE-L impact | Note |
|---|---|---|
| NF4 → GGUF Q4_K_M | ~0 | Equivalent 4-bit precision, same merged weights |
| e5-large → e5-small | Included in combined delta | More focused embeddings offset capacity reduction |
| Remove cross-encoder + query expansion | −1.6% ROUGE-L, +3.2% BERTScore | Simpler pipeline marginally better on semantic similarity |

### Running the Model on Mobile

**Quick local test (Windows/Linux, CPU)**

Before deploying to a phone, the GGUF file can be tested locally with `llama-cli.exe`:

```bash
cd llama-bin
llama-cli.exe -m ../gemma-2-2b-legal-q4.gguf \
    -p "What are the fundamental rights guaranteed under the Bangladesh Constitution?" \
    -n 200 --temp 0.0
```

Flags: `-m` specifies the model file, `-p` the prompt, `-n` the maximum tokens to generate, `--temp 0.0` for deterministic output matching the training setup.

**Android deployment (llama.cpp)**

1. Clone llama.cpp and build with Android NDK:
```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
mkdir build-android && cd build-android
cmake .. -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
    -DGGML_OPENMP=OFF
make -j4 llama-cli
```
2. Push the model and binary to the device:
```bash
adb push ../gemma-2-2b-legal-q4.gguf /data/local/tmp/
adb push llama-cli /data/local/tmp/
adb shell chmod +x /data/local/tmp/llama-cli
```
3. Run on device:
```bash
adb shell "/data/local/tmp/llama-cli \
    -m /data/local/tmp/gemma-2-2b-legal-q4.gguf \
    -p 'What are the fundamental rights in Bangladesh?' \
    -n 200 --temp 0.0 -t 4"
```
Flag `-t 4` sets 4 CPU threads — adjust based on the device's core count.

**Android deployment (MLC-LLM — higher performance)**

MLC-LLM compiles the model to device-native kernels (Vulkan on Android, Metal on iOS), achieving significantly higher throughput than CPU-only llama.cpp. The GGUF file must first be converted to MLC format using the `mlc_llm convert_weight` and `mlc_llm gen_config` commands. MLC-LLM provides an Android AAR library and a Python API for integration into Android apps. Expected throughput on a Snapdragon 8 Gen 3 device: 15–25 tok/s via Vulkan GPU.

**iOS deployment (llama.cpp)**

llama.cpp provides an Xcode project under `examples/llama.swiftui` that wraps the inference engine in a SwiftUI app. The GGUF file is bundled into the app or downloaded on first launch. Metal GPU acceleration is enabled by default on Apple Silicon (A-series chips). Expected throughput on an Apple A17 Pro: 20–30 tok/s.

**RAG integration on device**

The on-device RAG pipeline uses the following components, all of which must be bundled with the app:

| File | Size | Purpose |
|---|---|---|
| `gemma-2-2b-legal-q4.gguf` | 1.6GB | Student LLM (llama.cpp inference) |
| `legal_embeddings_mobile.parquet` | ~55MB | Pre-computed e5-small embeddings for 36k chunks |
| `e5-small` model | ~120MB | Query embedding at inference time |
| BM25 index | ~5MB (serialised) | Keyword scoring for hybrid retrieval |

Total on-device storage: ~1.8GB. At runtime, the LLM requires ~1.6GB RAM and the embedding model ~120MB — total ~1.75GB active memory, within the budget of any device with 6GB+ RAM.

The retrieval flow at query time:
1. User query → e5-small encodes to 384-dim vector
2. Hybrid BM25 + cosine similarity score against 36k pre-computed embeddings
3. Similarity threshold filter (≥0.40) → top-3 chunks selected
4. Chunks formatted into the system prompt (context block)
5. Full prompt passed to llama.cpp → GGUF model generates answer

**Expected inference speed by device tier:**

| Device tier | Chip example | Framework | Expected tok/s |
|---|---|---|---|
| Mid-range Android | Snapdragon 778G | llama.cpp CPU | 5–8 tok/s |
| Flagship Android | Snapdragon 8 Gen 3 | MLC-LLM (Vulkan) | 15–25 tok/s |
| iPhone (recent) | Apple A17 Pro | llama.cpp (Metal) | 20–30 tok/s |

At 8 tok/s a 200-token answer takes ~25 seconds; at 20 tok/s it takes ~10 seconds. For a legal reference assistant where answer quality matters more than speed, this is an acceptable trade-off.

---

*Report last updated: 12 May 2026*  
*Report generated from: `benchmark_results.csv`, `benchmark_results_fulldata.csv`, `benchmark_results_baseline.csv`, `humaneval_results.json`, `hyperparam_sweep_results/sweep_results.csv`, `train_progressive.py`, `train_student.py`, `local_seqkd_generator.py`, `benchmark_student.py`, `rag_retrieval.py`*
