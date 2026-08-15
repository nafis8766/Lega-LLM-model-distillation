import os
import re
import requests
import torch
import pandas as pd
import numpy as np
import time
import traceback
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import BERTScorer
from rag_retrieval import ImprovedRetriever

# ==========================================
# CONFIGURATION
# ==========================================
PARQUET_FILE = "legal_embeddings_mobile.parquet"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
BASE_MODEL_ID = "google/gemma-2-2b-it"
ADAPTER_PATH = "./gemma-2-2b-distilled-fulldata"  # Stage 7: best model
TEACHER_MODEL = "gemma2:9b"
JUDGE_MODEL   = "gemma3:27b"
OLLAMA_URL = "http://localhost:11434/api/generate"
QUERIES_FILE = "remaining_queries.txt"
N_SAMPLES = 50
USE_QUERY_EXPANSION = False  # disabled for mobile deployment
OUTPUT_CSV = "benchmark_results_mobile.csv"


# ==========================================
# HELPERS
# ==========================================

def compute_rouge_l(hypothesis, reference):
    s = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    return round(s.score(reference, hypothesis)["rougeL"].fmeasure, 4)

def compute_bleu(hypothesis, reference):
    smooth = SmoothingFunction().method1
    return sentence_bleu([reference.split()], hypothesis.split(), smoothing_function=smooth)

def get_judge_score(prompt):
    payload = {"model": JUDGE_MODEL, "prompt": prompt, "stream": False,
               "options": {"temperature": 0.0, "num_predict": 10}}
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
        for word in resp.json().get("response", "").split():
            m = re.search(r'\d+', word)
            if m:
                score = int(m.group())
                if 1 <= score <= 5:
                    return score
        return 1
    except Exception as e:
        print(f"  Judge error: {e}")
        return 1

def extract_final_ans(text):
    if "</thought>" in text:
        text = text.split("</thought>")[-1].strip()
    for prefix in ("Final Answer:", "Final answer:", "FINAL ANSWER:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
            break
    return text.strip()

def call_teacher(prompt):
    """Returns (answer_text, latency_seconds)."""
    payload = {"model": TEACHER_MODEL, "prompt": prompt, "stream": False,
               "options": {"temperature": 0.3}}
    t0 = time.time()
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=600)
        text = resp.json().get("response", "").strip()
    except Exception as e:
        text = f"Error: {e}"
    return text, round(time.time() - t0, 2)

def run_student(model, inputs):
    """Returns (decoded_text, tokens_generated, latency_seconds)."""
    terminators = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")]
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=768, do_sample=False, temperature=0.0,
            eos_token_id=terminators, pad_token_id=tokenizer.eos_token_id
        )
    latency = round(time.time() - t0, 2)
    n_new = out[0].shape[-1] - inputs["input_ids"].shape[-1]
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
    return text, n_new, latency


# ==========================================
# MAIN
# ==========================================

def main():
    global tokenizer
    print(f"========== EVALUATION BENCHMARK (N={N_SAMPLES}) ==========")
    label = ADAPTER_PATH if ADAPTER_PATH else "base model (no adapter)"
    print(f"Model: {label}")

    if not os.path.exists(QUERIES_FILE):
        print(f"Queries file not found: {QUERIES_FILE}")
        return

    with open(QUERIES_FILE, "r", encoding="utf-8") as f:
        all_queries = [line.strip() for line in f if line.strip()]
    test_queries = all_queries[-N_SAMPLES:]

    df = pd.read_parquet(PARQUET_FILE)
    df["embedding"] = df["embedding"].apply(lambda x: np.array(x, dtype=np.float32))

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading Embedding Model...")
    embed_model = SentenceTransformer(EMBEDDING_MODEL, device=device)

    print("Building improved retriever (cross-encoder + BM25)...")
    retriever = ImprovedRetriever(df, embed_model, device=device)

    print("Loading BERTScorer...")
    bert_scorer = BERTScorer(lang="en", rescale_with_baseline=True, device=device)

    print(f"Loading student model ({label})...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32
    ) if device == "cuda" else None
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, quantization_config=bnb_config,
        device_map="auto" if device == "cuda" else {"": "cpu"},
        torch_dtype=torch.float32, attn_implementation="eager"
    )
    student_model = PeftModel.from_pretrained(base_model, ADAPTER_PATH) if ADAPTER_PATH else base_model

    results = []

    print("\nStarting benchmark loop...\n")
    try:
        for idx, query in enumerate(test_queries, 1):
            t_total = time.time()
            print(f"[{idx}/{N_SAMPLES}] {query[:70]}...")

            # --- CONTEXT RETRIEVAL ---
            context_str = retriever.retrieve(query, use_query_expansion=USE_QUERY_EXPANSION)

            # shared prompt template
            sys_prompt = (
                "You are an expert legal assistant specialising in Bangladesh Law.\n"
                "Use ONLY the provided Context to answer the Question.\n\n"
                "RULES:\n"
                "1. Write all internal reasoning inside <thought> and </thought> tags.\n"
                "2. Do NOT summarise the text — reason through it step by step.\n"
                "3. Inside the tags, follow this exact structure:\n"
                "   Step 1 - Principle: Identify the specific governing legal principle.\n"
                "   Step 2 - Application: Apply that principle to the facts of the question.\n"
                "   Step 3 - Conclusion: State the final legal conclusion.\n"
                "4. After </thought>, write the Final Answer.\n"
                "5. The Final Answer MUST cite a legal basis and be at least 2 sentences.\n"
                "6. If the context genuinely does not cover the question, state this clearly "
                "in Step 1 and do not fabricate an answer.\n\n"
                f"CONTEXT:\n{context_str}\n\nQUESTION:\n{query}"
            )

            # --- A. TEACHER (with RAG via Ollama) ---
            teacher_raw, teacher_latency = call_teacher(sys_prompt)
            clean_teacher = extract_final_ans(teacher_raw)
            teacher_words = len(clean_teacher.split())

            # --- B. STUDENT (NO RAG) ---
            no_rag_inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": query}],
                return_tensors="pt", add_generation_prompt=True, return_dict=True
            ).to(student_model.device)
            student_no_rag_raw, tokens_no_rag, lat_no_rag = run_student(student_model, no_rag_inputs)
            tps_no_rag = round(tokens_no_rag / lat_no_rag, 1) if lat_no_rag > 0 else 0.0
            clean_no_rag = extract_final_ans(student_no_rag_raw)

            # --- C. STUDENT (WITH RAG) ---
            rag_inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": sys_prompt}],
                return_tensors="pt", add_generation_prompt=True, return_dict=True
            ).to(student_model.device)
            student_rag_raw, tokens_rag, lat_rag = run_student(student_model, rag_inputs)
            tps_rag = round(tokens_rag / lat_rag, 1) if lat_rag > 0 else 0.0
            clean_with_rag = extract_final_ans(student_rag_raw)

            # --- METRICS: NO RAG ---
            rouge_no  = compute_rouge_l(clean_no_rag, clean_teacher)
            bleu_no   = compute_bleu(clean_no_rag, clean_teacher)
            try:
                _, _, t = bert_scorer.score([clean_no_rag], [clean_teacher])
                bert_no = t.item()
            except: bert_no = 0.0

            # --- METRICS: WITH RAG ---
            rouge_with = compute_rouge_l(clean_with_rag, clean_teacher)
            bleu_with  = compute_bleu(clean_with_rag, clean_teacher)
            try:
                _, _, t = bert_scorer.score([clean_with_rag], [clean_teacher])
                bert_with = t.item()
            except: bert_with = 0.0
            faith_with = get_judge_score(
                f"Evaluate if the Answer is completely faithful to the Context. "
                f"Output ONLY a single number from 1 to 5. No other text.\n"
                f"Context: {context_str}\nAnswer: {clean_with_rag}"
            )
            rel_with = get_judge_score(
                f"Evaluate if the Answer directly answers the Question. "
                f"Output ONLY a single number from 1 to 5. No other text.\n"
                f"Question: {query}\nAnswer: {clean_with_rag}"
            )

            r = {
                "Query": query,
                # teacher
                "Teacher - Latency(s)": teacher_latency,
                "Teacher - Words": teacher_words,
                # student no-RAG
                "No RAG - RougeL": rouge_no, "No RAG - BLEU": bleu_no, "No RAG - BERTScore": bert_no,
                "No RAG - Latency(s)": lat_no_rag, "No RAG - Tokens": tokens_no_rag, "No RAG - Tok/s": tps_no_rag,
                # student with-RAG
                "With RAG - RougeL": rouge_with, "With RAG - BLEU": bleu_with, "With RAG - BERTScore": bert_with,
                "With RAG - Faith": faith_with, "With RAG - Rel": rel_with,
                "With RAG - Latency(s)": lat_rag, "With RAG - Tokens": tokens_rag, "With RAG - Tok/s": tps_rag,
            }
            results.append(r)
            pd.DataFrame([r]).to_csv(OUTPUT_CSV, mode='a', header=not os.path.exists(OUTPUT_CSV), index=False)

            print(f"  Teacher: {teacher_latency}s | Student no-RAG: {lat_no_rag}s ({tps_no_rag} tok/s) | Student+RAG: {lat_rag}s ({tps_rag} tok/s)")

    except KeyboardInterrupt:
        print("\nInterrupted. Progress saved.")
    except Exception as e:
        print("\nError:", e)
        traceback.print_exc()

    if not results:
        return

    df_res = pd.DataFrame(results)
    sep = "=" * 90

    print(f"\n\n{sep}")
    print(f"  FINAL BENCHMARK AVERAGES (N={len(results)})  —  {label}")
    print(sep)
    print(f"{'Metric':<30} | {'Teacher':^12} | {'Student (no RAG)':^16} | {'Student + RAG':^14}")
    print("-" * 90)
    print(f"{'ROUGE-L':<30} | {'—':^12} | {df_res['No RAG - RougeL'].mean():^16.4f} | {df_res['With RAG - RougeL'].mean():^14.4f}")
    print(f"{'BLEU':<30} | {'—':^12} | {df_res['No RAG - BLEU'].mean():^16.4f} | {df_res['With RAG - BLEU'].mean():^14.4f}")
    print(f"{'BERTScore (F1)':<30} | {'—':^12} | {df_res['No RAG - BERTScore'].mean():^16.4f} | {df_res['With RAG - BERTScore'].mean():^14.4f}")
    print(f"{'Faithfulness (1-5)':<30} | {'—':^12} | {'—':^16} | {df_res['With RAG - Faith'].mean():^14.2f}")
    print(f"{'Relevance (1-5)':<30} | {'—':^12} | {'—':^16} | {df_res['With RAG - Rel'].mean():^14.2f}")
    print("-" * 90)
    print(f"{'Avg Latency (s)':<30} | {df_res['Teacher - Latency(s)'].mean():^12.1f} | {df_res['No RAG - Latency(s)'].mean():^16.1f} | {df_res['With RAG - Latency(s)'].mean():^14.1f}")
    print(f"{'Avg Tokens generated':<30} | {'—':^12} | {df_res['No RAG - Tokens'].mean():^16.1f} | {df_res['With RAG - Tokens'].mean():^14.1f}")
    print(f"{'Avg Tokens/sec':<30} | {'—':^12} | {df_res['No RAG - Tok/s'].mean():^16.1f} | {df_res['With RAG - Tok/s'].mean():^14.1f}")
    print(f"{'Avg Teacher word count':<30} | {df_res['Teacher - Words'].mean():^12.1f} | {'—':^16} | {'—':^14}")
    print(sep)
    print(f"Saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
