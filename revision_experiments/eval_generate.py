"""Generate student answers for the test sets (used by R2, R5 and R6).

Systems:
  base       google/gemma-2-2b-it without adapter (the undistilled model)
  final      the paper's final adapter (data/models/gemma-2-2b-distilled-fulldata)
  p1         the new Phase 1 adapter (CE only, 2 epochs)          [after r2_train.py]
  kd         the new Phase 2 adapter with the KL term             [after r2_train.py]
  ce         the new Phase 2 adapter, cross-entropy only          [after r2_train.py]
  kd_renorm  optional R3 branch                                   [after r2_train.py --branches kd_renorm]
  Add _s<seed> for other seeds, e.g. kd_s43.

Same setup as benchmark_student.py: 4-bit NF4 with float32 compute, greedy decoding,
up to 768 new tokens, the same prompt, final answer = text after </thought>.
The passages come from OUT/contexts/<set>__<retriever>.jsonl (made by retrieve.py).

Output: OUT/answers/<set>__<system>__<retriever>.jsonl (resumable)
Examples:
  python eval_generate.py --systems base final kd ce --sets old50 heldout real
  python eval_generate.py --systems final --retrievers dense bm25 --sets old50 heldout real
"""
import argparse
import gc
import re

from rk import config as C
from rk.common import (setup_console, log, die, read_jsonl, append_jsonl, available_sets, contexts_path,
                       answers_path, done_ids, extract_final_ans, need_cuda)


def resolve_system(name):
    if name == "base":
        return None
    if name == "final":
        if not (C.FINAL_ADAPTER / "adapter_model.safetensors").exists():
            die(f"Final adapter not found in {C.FINAL_ADAPTER}")
        return C.FINAL_ADAPTER
    m = re.fullmatch(r"(p1|kd|ce|kd_renorm)(?:_s(\d+))?", name)
    if not m:
        die(f"Unknown system '{name}'. Use base, final, p1, kd, ce, kd_renorm (optionally with _s<seed>).")
    kind = "phase1" if m.group(1) == "p1" else m.group(1)
    seed = int(m.group(2) or C.DEFAULT_SEED)
    d = C.r2_run_dir(kind, seed)
    if not (d / "DONE.json").exists():
        die(f"System '{name}' is not trained yet ({d} has no DONE.json). Run r2_train.py first.")
    return d / "adapter"


def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=["old50", "heldout", "real"])
    ap.add_argument("--retrievers", nargs="+", default=["hybrid"], choices=list(C.RETRIEVERS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=C.STUDENT_MAX_NEW_TOKENS)
    args = ap.parse_args()

    need_cuda()
    sets = available_sets(args.sets)
    if not sets:
        die("No test sets found. Run r6_3_build_testsets.py first.")
    jobs = [(s, r) for s in sets for r in args.retrievers]
    for s, r in jobs:
        if not contexts_path(s, r).exists():
            die(f"{contexts_path(s, r)} not found. Run: python retrieve.py --sets {s}")
    adapters = {name: resolve_system(name) for name in args.systems}   # fail early

    import torch
    from rk.llm import load_tokenizer, load_causal_lm_4bit, chat_generate
    from rk.config import build_prompt
    tok = load_tokenizer(C.STUDENT_BASE)
    (C.OUT / "answers").mkdir(parents=True, exist_ok=True)

    for name in args.systems:
        adapter = adapters[name]
        todo_jobs = []
        for s, r in jobs:
            ctx = read_jsonl(contexts_path(s, r))
            if args.limit:
                ctx = ctx[:args.limit]
            done = done_ids(answers_path(s, name, r))
            todo = [x for x in ctx if x["qid"] not in done]
            if todo:
                todo_jobs.append((s, r, todo))
            else:
                log(f"[{name}] {s}/{r}: already complete")
        if not todo_jobs:
            continue
        log(f"[{name}] loading student (adapter: {adapter or 'none'}) ...")
        model = load_causal_lm_4bit(C.STUDENT_BASE, compute_dtype="float32", double_quant=False, adapter=adapter)
        for s, r, todo in todo_jobs:
            out = answers_path(s, name, r)
            log(f"[{name}] {s}/{r}: {len(todo)} questions")
            for k, x in enumerate(todo, 1):
                prompt = build_prompt(x["context"], x["question"])
                raw, n_tok, secs = chat_generate(model, tok, prompt, max_new_tokens=args.max_new_tokens)
                append_jsonl(out, {"qid": x["qid"], "system": name, "adapter": str(adapter) if adapter else None,
                                   "retriever": r, "context_ids": x["final_ids"], "raw": raw,
                                   "answer": extract_final_ans(raw), "n_tokens": n_tok, "latency_s": secs,
                                   "tok_s": round(n_tok / secs, 2) if secs > 0 else None})
                if k % 10 == 0 or k == len(todo):
                    log(f"  [{k}/{len(todo)}] last: {n_tok} tokens in {secs}s")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    log("Done.")


if __name__ == "__main__":
    main()
