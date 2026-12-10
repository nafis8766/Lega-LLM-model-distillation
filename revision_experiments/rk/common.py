"""Small helpers used by every script. Standard library only at import time."""
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from . import config as C


def setup_console():
    """Make printing Bangla text safe on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + str(msg), flush=True)


def die(msg):
    print("\nERROR: " + msg, file=sys.stderr, flush=True)
    sys.exit(1)


# ---------------------------------------------------------------- files
def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(clean_json(row), ensure_ascii=False) + "\n")


def write_jsonl(path, rows):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(clean_json(r), ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(clean_json(obj), f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def clean_json(obj):
    """Replace NaN/inf with None so the output is valid JSON."""
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    return obj


def write_csv(path, rows, fieldnames):
    """UTF-8 with BOM so Excel shows Bangla text correctly."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})
    os.replace(tmp, path)


def read_csv(path):
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    except UnicodeDecodeError:
        die(f"{path} is not UTF-8. In Excel use 'Save As' > 'CSV UTF-8 (Comma delimited)' and run again.")


def write_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# ---------------------------------------------------------------- test sets
def testset_path(name):
    return C.OUT / "testsets" / f"{name}.jsonl"


def load_testset(name, limit=None):
    p = testset_path(name)
    if not p.exists():
        die(f"Test set '{name}' not found at {p}. Run r6_3_build_testsets.py first.")
    rows = read_jsonl(p)
    return rows[:limit] if limit else rows


def available_sets(requested):
    """Keep only the requested sets that exist (the 'real' set is optional)."""
    out = []
    for s in requested:
        if testset_path(s).exists():
            out.append(s)
        else:
            log(f"  (skipping set '{s}': {testset_path(s)} does not exist)")
    return out


def contexts_path(set_name, retriever):
    return C.OUT / "contexts" / f"{set_name}__{retriever}.jsonl"


def refs_path(set_name):
    return C.OUT / "references" / f"{set_name}.jsonl"


def answers_path(set_name, system, retriever):
    return C.OUT / "answers" / f"{set_name}__{system}__{retriever}.jsonl"


def done_ids(path, key="qid"):
    if not Path(path).exists():
        return set()
    return {r[key] for r in read_jsonl(path)}


# ---------------------------------------------------------------- text
def extract_final_ans(text):
    """Same as benchmark_student.py: keep the text after </thought>."""
    if "</thought>" in text:
        text = text.split("</thought>")[-1].strip()
    for prefix in ("Final Answer:", "Final answer:", "FINAL ANSWER:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
            break
    return text.strip()


_BN = re.compile(r"[ঀ-৿]")


def has_bangla(text):
    return bool(_BN.search(text or ""))


def training_questions(rows=None):
    """Questions of the 9,429 training samples, in file order."""
    if rows is None:
        rows = read_jsonl(C.TRAIN_JSONL)
    return [split_training_prompt(r["messages"][0]["content"])[1] for r in rows]


def split_training_prompt(user_content):
    """Return (context, question) from a training prompt."""
    body = user_content.split("CONTEXT:\n", 1)[-1]
    if "\n\nQUESTION:\n" in body:
        ctx, q = body.rsplit("\n\nQUESTION:\n", 1)
    else:
        ctx, q = body, ""
    return ctx, q.strip()


# ---------------------------------------------------------------- misc
def seed_everything(seed):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def lib_versions():
    names = ["torch", "transformers", "peft", "bitsandbytes", "accelerate", "safetensors",
             "sentence_transformers", "rank_bm25", "pandas", "pyarrow", "numpy", "scipy",
             "rouge_score", "bert_score", "nltk", "matplotlib", "requests"]
    out = {"python": sys.version.split()[0]}
    for n in names:
        try:
            m = __import__(n)
            out[n] = getattr(m, "__version__", "installed")
        except Exception:
            out[n] = None
    return out


def need_cuda():
    import torch
    if not torch.cuda.is_available():
        die("No CUDA GPU found. This step needs an NVIDIA GPU with a CUDA build of PyTorch.")
    return torch.device("cuda:0")
