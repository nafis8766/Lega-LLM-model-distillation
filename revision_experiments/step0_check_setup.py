"""Step 0: check that this machine can run everything. Prints PASS / WARN / FAIL.

  python step0_check_setup.py            # quick checks (a few minutes the first time: downloads the tokenizer)
  python step0_check_setup.py --hash     # also verify SHA-256 of the data files (slow for the 2 GB file)

Writes OUT/setup_report.json. Exit code 1 if anything FAILs.
"""
import argparse
import hashlib
import sys

from rk import config as C
from rk.common import setup_console, write_json, lib_versions, read_jsonl

results = []


def report(level, what, detail=""):
    results.append({"level": level, "check": what, "detail": detail})
    print(f"[{level:4}] {what}{(': ' + detail) if detail else ''}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hash", action="store_true")
    ap.add_argument("--skip-ollama", action="store_true")
    args = ap.parse_args()

    # ---- python and packages
    v = sys.version_info
    report("PASS" if v >= (3, 9) else "FAIL", "Python version", sys.version.split()[0])
    vers = lib_versions()
    required = ["torch", "transformers", "peft", "bitsandbytes", "accelerate", "safetensors", "sentence_transformers",
                "rank_bm25", "pandas", "pyarrow", "numpy", "scipy", "rouge_score", "bert_score", "nltk",
                "requests"]
    for name in required:
        report("PASS" if vers.get(name) else "FAIL", f"package {name}", str(vers.get(name)))
    report("PASS" if vers.get("matplotlib") else "WARN", "package matplotlib (histograms only)", str(vers.get("matplotlib")))

    # ---- GPU
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            gb = p.total_memory / 2 ** 30
            report("PASS", "CUDA GPU", f"{p.name}, {gb:.1f} GB, torch CUDA {torch.version.cuda}")
            report("PASS" if torch.cuda.is_bf16_supported() else "FAIL", "bfloat16 support")
            report("PASS" if gb >= 15 else "WARN", "GPU memory >= 16 GB (training)",
                   f"{gb:.1f} GB" + ("" if gb >= 15 else "; training may run out of memory"))
        else:
            report("FAIL", "CUDA GPU", "torch.cuda.is_available() is False. Install the CUDA build of PyTorch.")
    except Exception as e:
        report("FAIL", "torch import", repr(e))

    # ---- data files
    for rel, size in C.EXPECTED_SIZES.items():
        p = C.ROOT / rel
        if not p.exists():
            report("FAIL", f"file {rel}", "missing")
            continue
        real = p.stat().st_size
        report("PASS" if real == size else "FAIL", f"file {rel}", f"{real:,} bytes" + ("" if real == size else f" (expected {size:,})"))
    if args.hash:
        manifest = C.ROOT / "MANIFEST.sha256"
        if manifest.exists():
            for line in open(manifest, encoding="utf-8"):
                if not line.strip():
                    continue
                digest, rel = line.strip().split(None, 1)
                rel = rel.lstrip("*")
                p = C.ROOT / rel
                if p.exists():
                    ok = sha256(p) == digest
                    report("PASS" if ok else "FAIL", f"sha256 {rel}")
        else:
            report("WARN", "MANIFEST.sha256 not found")

    # ---- training data and index
    try:
        rows = read_jsonl(C.TRAIN_JSONL)
        report("PASS" if len(rows) == C.EXPECTED_TRAIN_ROWS else "FAIL", "training samples", str(len(rows)))
    except Exception as e:
        rows = []
        report("FAIL", "read training JSONL", repr(e))
    try:
        import pandas as pd
        df = pd.read_parquet(C.INDEX_PARQUET, columns=["text", "embedding", "source", "act_title", "act_index",
                                                       "topic", "topic_index", "chunk_index"])
        dim = len(df["embedding"].iloc[0])
        ok = len(df) == C.EXPECTED_INDEX_ROWS and dim == 1024
        report("PASS" if ok else "FAIL", "passage index", f"{len(df)} rows, embedding dim {dim} (expected 36,029 / 1024)")
        leg = df[df["source"] == "legislation.json"]
        n_titles = leg.groupby("act_index")["act_title"].nunique().max()
        report("PASS" if n_titles == 1 else "FAIL", "one title per act_index in the index")
    except Exception as e:
        report("FAIL", "read passage index", repr(e))

    # ---- tokenizer and chat template (needs Hugging Face access to google/gemma-2-2b-it)
    try:
        from rk.llm import load_tokenizer
        tok = load_tokenizer(C.STUDENT_BASE)
        report("PASS", "Gemma-2 tokenizer download (HF access OK)")
        if rows:
            text = tok.apply_chat_template(rows[0]["messages"], tokenize=False, add_generation_prompt=False)
            ids = tok(text, add_special_tokens=False)["input_ids"]
            tpl = C.RESPONSE_TEMPLATE_IDS
            found = any(ids[i:i + 3] == tpl for i in range(len(ids) - 2))
            report("PASS" if found else "FAIL", "response template <start_of_turn>model\\n = [106, 2516, 108]")
            report("PASS" if ids[0] == tok.bos_token_id and ids[1] != tok.bos_token_id else "WARN",
                   "exactly one <bos> at the start", f"first ids {ids[:3]}")
            report("PASS", "first training sample length", f"{len(ids)} tokens")
    except Exception as e:
        report("FAIL", "Gemma-2 tokenizer", f"{e!r}. Accept the Gemma licence on huggingface.co and run 'huggingface-cli login'.")

    # ---- final adapter
    try:
        import json
        cfg = json.load(open(C.FINAL_ADAPTER / "adapter_config.json", encoding="utf-8"))
        ok = cfg.get("r") == 32 and cfg.get("lora_alpha") == 64
        report("PASS" if ok else "FAIL", "paper's final adapter config", f"r={cfg.get('r')}, alpha={cfg.get('lora_alpha')}")
    except Exception as e:
        report("FAIL", "paper's final adapter", repr(e))

    # ---- Ollama
    if not args.skip_ollama:
        try:
            from rk.llm import ollama_models
            names = ollama_models()
            report("PASS", "Ollama reachable", C.OLLAMA_URL)
            for m in (C.TEACHER_OLLAMA, C.QGEN_OLLAMA):
                has = any(n == m or n == m + ":latest" for n in names)
                report("PASS" if has else "FAIL", f"Ollama model {m}", "installed" if has else f"run: ollama pull {m}")
        except Exception as e:
            report("FAIL", "Ollama", f"not reachable at {C.OLLAMA_URL} ({e}). Install/start Ollama.")

    C.OUT.mkdir(parents=True, exist_ok=True)
    write_json(C.OUT / "setup_report.json", {"results": results, "versions": vers})
    n_fail = sum(r["level"] == "FAIL" for r in results)
    n_warn = sum(r["level"] == "WARN" for r in results)
    print(f"\n{n_fail} FAIL, {n_warn} WARN. Report: {C.OUT / 'setup_report.json'}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
