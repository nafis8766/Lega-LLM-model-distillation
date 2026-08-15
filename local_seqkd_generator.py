import os
import re
import json
import torch
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ── Auth ───────────────────────────────────────────────────────────────────────
#Set your token via environment variable before running:
#   export HF_TOKEN=hf_your_token_here
import huggingface_hub
HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    raise EnvironmentError(
        "HF_TOKEN not set. Run: export HF_TOKEN=hf_your_token_here"
    )
huggingface_hub.login(token=HF_TOKEN)

# ── Config ─────────────────────────────────────────────────────────────────────
CORPUS_FILE      = "legal_embeddings.parquet"
QUERIES_FILE     = "synthetic_legal_queries.txt"
CHUNK_MAP_FILE   = "query_chunk_map.json"
OUTPUT_JSONL     = "distillation_data_seqkd_9b.jsonl"
OUTPUT_LOGITS    = "distillation_logits_top50_9b.pt"
TEACHER_MODEL    = "google/gemma-2-9b-it"

TOP_K            = 50      # logits stored per token (~95% of probability mass)
DISTILL_TEMP     = 4.0     # soft-target temperature — must match train_progressive.py
MAX_NEW_TOKENS   = 768
TARGET_SIZE      = -1      # process all queries
CHECKPOINT_EVERY = 25      # save logits to disk every N accepted samples

# Phrases that signal the teacher is evading rather than reasoning
EVASION_PHRASES = [
    "does not provide",
    "cannot conclude",
    "not explicitly mentioned",
    "no specific mention",
    "cannot be determined",
    "the provided text",
    "the provided context",
    "does not mention",
    "no clear answer",
    "based on the given information, we cannot",
]


# ── Helpers ────────────────────────────────────────────────────────────────────

def parse_response(response_text: str):
    """
    Splits teacher output into (reasoning, final_answer).
    Strips <thought>...</thought> from the final answer column.
    Falls back gracefully when tags are absent.
    """
    thought_match = re.search(r'<thought>(.*?)</thought>', response_text, re.DOTALL)
    reasoning = thought_match.group(1).strip() if thought_match else ""

    final_answer = re.sub(
        r'<thought>.*?</thought>', '', response_text, flags=re.DOTALL
    ).strip()

    # If no tags were used at all, treat full response as the answer
    if not final_answer:
        final_answer = response_text.strip()

    return reasoning, final_answer


def is_quality_answer(answer: str) -> bool:
    """
    Rejects answers that are too short or evasive.
    Filters the ~35-40% noise found in dataset validation.
    """
    if len(answer) < 80:
        return False
    answer_lower = answer.lower()
    if any(phrase in answer_lower for phrase in EVASION_PHRASES):
        return False
    return True


def load_checkpoint(logits_path: str):
    """
    Loads existing logit dict from disk for resume-safe operation.
    Returns (all_sparse_logits dict, start_idx based on processed count).
    """
    if os.path.exists(logits_path):
        print("  Found existing logits — loading checkpoint...")
        all_sparse_logits = torch.load(logits_path, weights_only=False)
        # Keys are processed count (0-indexed), so start = current length
        start_idx = len(all_sparse_logits)
        print(f"  Resuming from processed sample {start_idx}")
    else:
        all_sparse_logits = {}
        start_idx = 0
    return all_sparse_logits, start_idx


def save_logits(all_sparse_logits, path):
    """Atomically saves logit checkpoint to avoid partial writes."""
    tmp = path + ".tmp"
    torch.save(all_sparse_logits, tmp)
    os.replace(tmp, path)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():

    # ── 1. Load corpus ─────────────────────────────────────────────────────────
    print("1. Loading RAG corpus...")
    if not os.path.exists(CORPUS_FILE):
        raise FileNotFoundError(f"Missing: {CORPUS_FILE}")

    df = pd.read_parquet(CORPUS_FILE)
    df["embedding"] = df["embedding"].apply(
        lambda x: np.array(x, dtype=np.float32)
    )
    print(f"   {len(df)} chunks loaded.")

    # ── 2. Load embedding model (CPU) ──────────────────────────────────────────
    # CPU keeps ~1.2GB VRAM free for the 9B teacher.
    # Retrieval fallback is the only use — generation is the real bottleneck.
    print("2. Loading embedding model on CPU (fallback retrieval)...")
    embed_model = SentenceTransformer(
        "intfloat/multilingual-e5-large", device='cpu'
    )
    corpus_embeddings = torch.tensor(np.stack(df["embedding"].values))
    corpus_embeddings = torch.nn.functional.normalize(
        corpus_embeddings, p=2, dim=1
    )  # stays on CPU

    # ── 3. Load teacher ────────────────────────────────────────────────────────
    print(f"3. Loading {TEACHER_MODEL} in 4-bit NF4...")
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL, token=HF_TOKEN)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,   # matches Gemma-2 training dtype
        bnb_4bit_use_double_quant=True,           # saves ~0.4GB extra VRAM
    )
    model = AutoModelForCausalLM.from_pretrained(
        TEACHER_MODEL,
        quantization_config=bnb_config,
        device_map="cuda:0",
        token=HF_TOKEN,
    )
    model.eval()
    print("   Teacher ready.")

    # ── 4. Load queries and chunk map ──────────────────────────────────────────
    print("4. Loading queries...")
    with open(QUERIES_FILE, "r", encoding="utf-8") as f:
        all_queries = [q.strip() for q in f if q.strip()]

    # query_chunk_map: maps query string → source chunk index
    # Generated by generate_synthetic_queries.py — enables deterministic context
    query_chunk_map = {}
    if os.path.exists(CHUNK_MAP_FILE):
        with open(CHUNK_MAP_FILE, "r", encoding="utf-8") as f:
            query_chunk_map = json.load(f)
        print(f"   Loaded chunk map: {len(query_chunk_map)} entries.")
        map_coverage = sum(1 for q in all_queries if q in query_chunk_map)
        print(f"   Map covers {map_coverage}/{len(all_queries)} queries "
              f"({100*map_coverage/max(len(all_queries),1):.1f}%)")
    else:
        print("   No chunk map found — all context via semantic retrieval (fallback).")

    # ── 5. Resume-safe checkpoint ──────────────────────────────────────────────
    # FIX: logit keys are now keyed by `processed` count (JSONL line number),
    # not by global query index. This ensures logits align with JSONL exactly
    # even when samples are skipped by the quality gate.
    all_sparse_logits, processed_start = load_checkpoint(OUTPUT_LOGITS)

    effective_target = len(all_queries) if TARGET_SIZE == -1 else TARGET_SIZE
    # Skip queries already reflected in JSONL (one entry per processed sample)
    queries_to_process = all_queries[:effective_target]

    # Count JSONL lines to know which query index to start from
    jsonl_done = 0
    if os.path.exists(OUTPUT_JSONL):
        with open(OUTPUT_JSONL, "r", encoding="utf-8") as f:
            jsonl_done = sum(1 for line in f if line.strip())
    print(f"   JSONL lines already written: {jsonl_done}")

    # We need to re-walk from the beginning to find the right query offset,
    # accounting for skipped samples — track via a processed counter
    print(f"5. Processing up to {effective_target} queries "
          f"({len(all_sparse_logits)} logit entries already saved)...")

    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<end_of_turn>"),
    ]

    # processed = number of accepted samples written to JSONL + logits
    processed = len(all_sparse_logits)
    skipped   = 0
    query_cursor = 0   # index into all_queries

    # Fast-forward query cursor to skip already-processed queries
    # We replay skips by re-checking quality on already-generated responses
    # if JSONL exists — simplest safe approach: store query cursor in a sidecar
    cursor_file = OUTPUT_LOGITS + ".cursor"
    if os.path.exists(cursor_file):
        with open(cursor_file) as f:
            query_cursor = int(f.read().strip())
        print(f"   Restored query cursor: {query_cursor}")
    else:
        query_cursor = 0

    # ── 6. Generation loop ─────────────────────────────────────────────────────
    while processed < effective_target and query_cursor < len(queries_to_process):

        query = queries_to_process[query_cursor]
        query_cursor += 1

        print(f"\n[processed={processed}/{effective_target} | "
              f"cursor={query_cursor}] {query[:70]}...")

        # A. Retrieve top-3 chunks with source headers — matches benchmark context format exactly
        q_emb = embed_model.encode(
            [query], convert_to_tensor=True, normalize_embeddings=True
        )
        scores = torch.matmul(q_emb, corpus_embeddings.T).squeeze(0)
        top_docs = scores.topk(3).indices.tolist()
        context_str = ""
        for idx in top_docs:
            row = df.iloc[idx]
            context_str += f"-- Source: {row.get('source', 'Unknown Source')} --\n{row['text']}\n\n"

        # B. Strict 3-step legal CoT prompt
        prompt = (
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
            "   in Step 1 and do not fabricate an answer.\n\n"
            f"CONTEXT:\n{context_str}\n\n"
            f"QUESTION:\n{query}"
        )

        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True,
            return_dict=True,
        ).to(model.device)

        # C. Generate with scores for logit extraction
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                eos_token_id=terminators,
                pad_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )

        # D. Decode
        generated_ids = outputs.sequences[0][inputs["input_ids"].shape[-1]:]
        response_text = tokenizer.decode(
            generated_ids, skip_special_tokens=True
        ).strip()

        # E. Parse <thought> tags — reasoning stored separately, never in training
        reasoning, final_answer = parse_response(response_text)

        # F. Quality gate
        if not is_quality_answer(final_answer):
            print(f"  ⚠ Skipped (low quality): {final_answer[:80]}...")
            skipped += 1
            continue

        # G. Extract sparse logits with distillation temperature applied.
        #    DISTILL_TEMP is baked in here — do NOT re-apply in train_progressive.py.
        sequence_logits = []
        for step_scores in outputs.scores:
            tempered = step_scores[0] / DISTILL_TEMP
            probs = torch.nn.functional.softmax(tempered, dim=-1)
            top_k_probs, top_k_indices = torch.topk(probs, TOP_K, dim=-1)
            sequence_logits.append({
                "indices": top_k_indices.cpu().to(torch.int32),
                "probs":   top_k_probs.cpu().to(torch.float16),
            })

        # H. Build dataset entry
        # Store full CoT response (including <thought> block) so the JSONL text
        # covers the same tokens as the saved logits — CE and KL align on the
        # same sequence. reasoning is kept separately for audit only.
        dataset_entry = {
            "messages": messages + [
                {"role": "assistant", "content": response_text}
            ],
            "reasoning": reasoning,  # for auditing only, not used in training
        }

        # I. Stream to JSONL (append-safe)
        with open(OUTPUT_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(dataset_entry, ensure_ascii=False) + "\n")

        # FIX: Key logits by `processed` count, not global query index.
        # This ensures logit key N always aligns with JSONL line N,
        # even when earlier queries were skipped by the quality gate.
        all_sparse_logits[str(processed)] = sequence_logits
        processed += 1

        # J. Periodic checkpoint
        if processed % CHECKPOINT_EVERY == 0:
            save_logits(all_sparse_logits, OUTPUT_LOGITS)
            # Save cursor so resume knows where to re-enter the query list
            with open(cursor_file, "w") as f:
                f.write(str(query_cursor))
            print(f"  💾 Checkpoint: processed={processed}, "
                  f"skipped={skipped}, cursor={query_cursor}")

    # ── 7. Final save ──────────────────────────────────────────────────────────
    save_logits(all_sparse_logits, OUTPUT_LOGITS)
    with open(cursor_file, "w") as f:
        f.write(str(query_cursor))

    print(f"\n✅ Generation complete.")
    print(f"   Accepted  : {processed}")
    print(f"   Skipped   : {skipped}  (low-quality / evasive)")
    print(f"   JSONL     : {OUTPUT_JSONL}")
    print(f"   Logits    : {OUTPUT_LOGITS}")
    print(f"\n   ⚠  DISTILL_TEMP={DISTILL_TEMP} is baked into saved logits.")
    print(f"      Use the same value in train_progressive.py.")
    print(f"      Do NOT re-apply temperature during training KL loss.")


if __name__ == "__main__":
    main()