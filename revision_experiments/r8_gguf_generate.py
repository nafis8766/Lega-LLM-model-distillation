"""R8: answer the test questions with the phone model file (GGUF) using llama.cpp on a PC.

What is held fixed, so that only the model file changes compared with system "final":
  - the same prompt (rk.config.build_prompt) inside the Gemma chat template
  - the same retrieved passages (contexts/<set>__hybrid.jsonl from the GPU run)
  - greedy decoding, at most 768 new tokens, final answer = text after </thought>
What changes: the model is gemma-2-2b-legal-q4.gguf (final adapter merged into the base
model, then quantised to Q4_K_M), run by llama.cpp on the CPU, instead of the adapter on
the 4-bit NF4 base model in PyTorch.

Timing fields are from this PC's CPU, not from a phone.

Output: <out>/answers/<set>__gguf__hybrid.jsonl, same fields as eval_generate.py plus
prompt_tokens, prompt_ms, gen_ms, stop. Resumable: questions already in the file are skipped.
Standard library only. Starts llama-server itself and stops it at the end.

Run:  python r8_gguf_generate.py                 (old50 and heldout)
      python r8_gguf_generate.py --limit 3       (quick test)
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from rk.common import setup_console, log, die, read_jsonl, append_jsonl, done_ids, extract_final_ans, write_json
from rk.config import build_prompt, STUDENT_MAX_NEW_TOKENS, DEFAULT_SEED

ROOT = Path(__file__).resolve().parent
GPU_OUT = ROOT / "outputs"
DEFAULT_OUT = ROOT / "outputs" / "r8_gguf"
GGUF = Path(os.environ.get("RK_GGUF", str(ROOT / "gemma-2-2b-legal-q4.gguf")))
LLAMA_BIN = Path(os.environ.get("RK_LLAMA_BIN", str(ROOT / "llama-bin")))
SYSTEM = "gguf"
RETRIEVER = "hybrid"


def http(url, payload=None, timeout=900):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def tok(base, text):
    toks = http(base + "/tokenize", {"content": text, "add_special": False, "parse_special": False})["tokens"]
    return [t["id"] if isinstance(t, dict) else t for t in toks]


BOS, START, END = 2, 106, 107   # <bos>, <start_of_turn>, <end_of_turn> in the Gemma-2 vocabulary


def prompt_ids(base, user_content):
    """Token ids of the Gemma chat prompt, built the way the Hugging Face tokenizer builds it.

    This GGUF stores <start_of_turn> (106) and <end_of_turn> (107) as normal tokens (the tokenizer
    was copied by hand during conversion), so llama.cpp splits the text "<start_of_turn>" into
    characters. The turn markers are therefore inserted as ids and only the text between them is
    tokenized: <bos><start_of_turn>user\\n{prompt}<end_of_turn>\\n<start_of_turn>model\\n
    """
    nl, model_nl = tok(base, "\n"), tok(base, "model\n")
    if nl != [108] or model_nl != [2516, 108]:
        die(f"Unexpected tokenizer: '\\n' -> {nl}, 'model\\n' -> {model_nl}")
    return [BOS, START] + tok(base, "user\n" + user_content) + [END] + nl + [START] + model_nl


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def start_server(port, threads, ctx, log_path):
    exe = LLAMA_BIN / "llama-server.exe"
    if not exe.exists():
        die(f"{exe} not found")
    cmd = [str(exe), "-m", str(GGUF), "-c", str(ctx), "-t", str(threads), "-np", "1",
           "--host", "127.0.0.1", "--port", str(port)]
    logf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=str(LLAMA_BIN))
    base = f"http://127.0.0.1:{port}"
    for _ in range(240):
        if proc.poll() is not None:
            die(f"llama-server stopped while starting; see {log_path}")
        try:
            if http(base + "/health", timeout=5).get("status") == "ok":
                return proc, base, cmd
        except Exception:
            pass
        time.sleep(0.5)
    proc.terminate()
    die(f"llama-server did not become ready; see {log_path}")


def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["old50", "heldout"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=8192)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "answers").mkdir(parents=True, exist_ok=True)
    if not GGUF.exists():
        die(f"{GGUF} not found")
    jobs = []
    for s in args.sets:
        cp = GPU_OUT / "contexts" / f"{s}__{RETRIEVER}.jsonl"
        if not cp.exists():
            die(f"{cp} not found")
        ctx = read_jsonl(cp)[:args.limit or None]
        ap_ = out / "answers" / f"{s}__{SYSTEM}__{RETRIEVER}.jsonl"
        todo = [x for x in ctx if x["qid"] not in done_ids(ap_)]
        log(f"{s}: {len(ctx)} questions, {len(todo)} to do")
        if todo:
            jobs.append((s, ap_, todo))
    if not jobs:
        log("Nothing to do.")
        return

    info_path = out / "run_info.json"
    if not info_path.exists():
        log("Hashing the GGUF file (once) ...")
        write_json(info_path, {"gguf": str(GGUF), "gguf_bytes": GGUF.stat().st_size, "gguf_sha256": sha256(GGUF),
                               "started": time.strftime("%Y-%m-%d %H:%M:%S")})

    proc, base, cmd = start_server(args.port, args.threads, args.ctx, out / "llama_server.log")
    try:
        props = http(base + "/props")
        info = json.load(open(info_path, encoding="utf-8"))
        info.update({"server_cmd": cmd, "build": props.get("build_info"), "n_ctx": props.get("default_generation_settings", {}).get("n_ctx"),
                     "threads": args.threads, "seed": DEFAULT_SEED, "max_new_tokens": STUDENT_MAX_NEW_TOKENS,
                     "sampling": "greedy (temperature 0, top_k 1, repeat_penalty 1.0)", "prompt": "rk.config.build_prompt in the Gemma chat template",
                     "contexts": str(GPU_OUT / "contexts"), "device": "CPU (this PC), not a phone"})
        write_json(info_path, info)
        log(f"llama-server ready ({props.get('build_info')})")
        for s, path, todo in jobs:
            log(f"{s}: generating {len(todo)} answers")
            t_set = time.time()
            for k, x in enumerate(todo, 1):
                ids = prompt_ids(base, build_prompt(x["context"], x["question"]))
                t0 = time.time()
                r = http(base + "/completion", {
                    "prompt": ids, "n_predict": STUDENT_MAX_NEW_TOKENS, "temperature": 0, "top_k": 1,
                    "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "seed": DEFAULT_SEED,
                    "cache_prompt": False, "stream": False})
                secs = round(time.time() - t0, 2)
                if r.get("tokens_evaluated") != len(ids):
                    die(f"{x['qid']}: model read {r.get('tokens_evaluated')} prompt tokens, sent {len(ids)}")
                raw = r["content"].strip()
                tm = r.get("timings", {})
                n_tok = r.get("tokens_predicted")
                append_jsonl(path, {"qid": x["qid"], "system": SYSTEM, "adapter": GGUF.name, "retriever": RETRIEVER,
                                    "context_ids": x["final_ids"], "raw": raw, "answer": extract_final_ans(raw),
                                    "n_tokens": n_tok, "latency_s": secs,
                                    "tok_s": round(tm["predicted_per_second"], 2) if tm.get("predicted_per_second") else None,
                                    "prompt_tokens": r.get("tokens_evaluated"), "prompt_ms": round(tm.get("prompt_ms", 0), 1),
                                    "gen_ms": round(tm.get("predicted_ms", 0), 1),
                                    "stop": r.get("stop_type") or ("eos" if r.get("stopped_eos") else "limit" if r.get("stopped_limit") else "")})
                if k % 10 == 0 or k == len(todo):
                    rate = (time.time() - t_set) / k
                    log(f"  [{k}/{len(todo)}] last: {n_tok} tokens in {secs}s; about {rate * (len(todo) - k) / 60:.0f} min left")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
    log("Done.")


if __name__ == "__main__":
    sys.exit(main())
