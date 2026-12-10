"""Paths and fixed settings. Every script reads its settings from here.

Outputs go to ./outputs by default. Set the environment variable RK_OUT to
use another folder (the smoke test uses ./outputs_smoke).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

_out = Path(os.environ.get("RK_OUT", "outputs"))
OUT = _out if _out.is_absolute() else ROOT / _out

# ---------------------------------------------------------------- input data
TRAIN_JSONL = DATA / "datasets" / "distillation_data_seqkd_9b.jsonl"      # 9,429 teacher answers
TEACHER_LOGITS = DATA / "datasets" / "distillation_logits_top50_9b.pt"    # top-50 teacher probs, tau=4
REMAINING_QUERIES = DATA / "datasets" / "remaining_queries.txt"           # old 50 = last 50 lines
INDEX_PARQUET = DATA / "embeddings" / "legal_embeddings.parquet"          # 36,029 passages, e5-large
FINAL_ADAPTER = DATA / "models" / "gemma-2-2b-distilled-fulldata"         # adapter reported in the paper
REAL_QUESTIONS_CSV = DATA / "testsets" / "real_questions.csv"             # filled in by the team (optional)

# Expected file sizes in bytes (checked by step0_check_setup.py)
EXPECTED_SIZES = {
    "data/datasets/distillation_data_seqkd_9b.jsonl": 53072021,
    "data/datasets/distillation_logits_top50_9b.pt": 1972006707,
    "data/datasets/remaining_queries.txt": 1486463,
    "data/embeddings/legal_embeddings.parquet": 163109646,
    "data/models/gemma-2-2b-distilled-fulldata/adapter_model.safetensors": 83115616,
}
EXPECTED_TRAIN_ROWS = 9429
EXPECTED_INDEX_ROWS = 36029

# ---------------------------------------------------------------- models
STUDENT_BASE = "google/gemma-2-2b-it"
TEACHER_HF = "google/gemma-2-9b-it"
EMBED_MODEL = "intfloat/multilingual-e5-large"

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
TEACHER_OLLAMA = os.environ.get("RK_TEACHER_OLLAMA", "gemma2:9b")   # reference answers (as in the paper)
QGEN_OLLAMA = os.environ.get("RK_QGEN_OLLAMA", "gemma3:27b")        # held-out question writer

# ---------------------------------------------------------------- retrieval
# Same numbers as rag_retrieval.py in the project.
TOP_K_CANDIDATES = 10
TOP_K_FINAL = 3
SIM_THRESHOLD = 0.40
SEMANTIC_WEIGHT = 0.60
BM25_WEIGHT = 0.40
RETRIEVERS = ("hybrid", "dense", "bm25")
REFERENCE_RETRIEVER = "hybrid"   # teacher references are made with this context

# ---------------------------------------------------------------- training (final adapter settings)
DISTILL_TEMP = 4.0                       # baked into the stored teacher probabilities
RESPONSE_TEMPLATE_IDS = [106, 2516, 108]  # "<start_of_turn>model\n" in the Gemma-2 tokenizer
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MAX_LENGTH = 2048
GRAD_ACCUM = 16
EPOCHS_PER_PHASE = 2
LR_PHASE1 = 1e-4
LR_PHASE2 = 5e-5
KL_WEIGHT_KD = 0.4
MAX_GRAD_NORM = 1.0

# ---------------------------------------------------------------- generation
STUDENT_MAX_NEW_TOKENS = 768
TEACHER_MAX_NEW_TOKENS = 1024
OLLAMA_NUM_CTX = 8192
DEFAULT_SEED = 42


def out_dir(*parts):
    """Return OUT/<parts>, creating it if needed."""
    p = OUT.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def r2_run_dir(kind, seed=DEFAULT_SEED):
    """kind: 'phase1', 'kd', 'ce' or 'kd_renorm'."""
    name = "phase1" if kind == "phase1" else f"phase2_{kind}"
    return OUT / "r2" / f"{name}_s{seed}"


def build_prompt(context_str, question):
    """The exact prompt used by benchmark_student.py for both teacher and student."""
    return (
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
        f"CONTEXT:\n{context_str}\n\nQUESTION:\n{question}"
    )
