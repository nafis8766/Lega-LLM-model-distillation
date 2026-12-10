"""E0: generate the teacher reference answers ONCE and save them.

In the paper the teacher answer was regenerated (temperature 0.3) in every
benchmark run and never saved. Here it is generated once, greedily, with a fixed
seed, from the hybrid-retrieval context, and saved with the prompt's passage ids.
Every system is then scored against these same texts.

Default teacher: Ollama gemma2:9b (as in the paper's benchmark).
Alternative: --backend hf uses google/gemma-2-9b-it in 4-bit (the model that wrote the training data).

Output: OUT/references/<set>.jsonl (resumable)
"""
import argparse

from rk import config as C
from rk.common import (setup_console, log, die, read_jsonl, append_jsonl, available_sets, contexts_path,
                       refs_path, done_ids, extract_final_ans)
from rk.llm import ollama_generate, ollama_has, ollama_unload, HFTeacher


def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["old50", "heldout", "real"])
    ap.add_argument("--backend", choices=["ollama", "hf"], default="ollama")
    ap.add_argument("--model", default=C.TEACHER_OLLAMA, help="Ollama model name (ollama backend)")
    ap.add_argument("--seed", type=int, default=C.DEFAULT_SEED)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    sets = available_sets(args.sets)
    if not sets:
        die("No test sets found. Run r6_3_build_testsets.py first.")
    for s in sets:
        if not contexts_path(s, C.REFERENCE_RETRIEVER).exists():
            die(f"{contexts_path(s, C.REFERENCE_RETRIEVER)} not found. Run retrieve.py first.")

    teacher = None
    if args.backend == "ollama":
        try:
            if not ollama_has(args.model):
                die(f"Ollama model '{args.model}' is not installed. Run: ollama pull {args.model}")
        except SystemExit:
            raise
        except Exception as e:
            die(f"Cannot reach Ollama at {C.OLLAMA_URL} ({e}). Start Ollama first.")
        model_name = args.model
        options = {"temperature": 0.0, "seed": args.seed, "num_ctx": C.OLLAMA_NUM_CTX,
                   "num_predict": C.TEACHER_MAX_NEW_TOKENS}
    else:
        teacher = HFTeacher()
        model_name = C.TEACHER_HF
        options = {"greedy": True, "max_new_tokens": 768, "quant": "nf4 double, bf16 compute"}

    from rk.config import build_prompt
    (C.OUT / "references").mkdir(parents=True, exist_ok=True)
    for s in sets:
        ctx = read_jsonl(contexts_path(s, C.REFERENCE_RETRIEVER))
        if args.limit:
            ctx = ctx[:args.limit]
        out = refs_path(s)
        done = done_ids(out)
        if done:
            prev = read_jsonl(out)
            if prev and (prev[0].get("teacher_model") != model_name):
                die(f"{out} was made with {prev[0].get('teacher_model')}, not {model_name}. "
                    "Use the same teacher or delete the file.")
        todo = [x for x in ctx if x["qid"] not in done]
        log(f"{s}: {len(done)} references exist, {len(todo)} to generate with {model_name}")
        for k, x in enumerate(todo, 1):
            prompt = build_prompt(x["context"], x["question"])
            if teacher is None:
                raw, info = ollama_generate(prompt, args.model, temperature=0.0, seed=args.seed)
            else:
                raw, info = teacher.generate(prompt)
            ref = extract_final_ans(raw)
            ok = len(ref.split()) >= 5
            append_jsonl(out, {"qid": x["qid"], "question": x["question"], "retriever": C.REFERENCE_RETRIEVER,
                               "context_ids": x["final_ids"], "teacher_backend": args.backend,
                               "teacher_model": model_name, "options": options, "teacher_raw": raw,
                               "reference": ref, "ref_words": len(ref.split()), "ref_ok": ok, **info})
            log(f"  [{k}/{len(todo)}] {x['qid']}: {len(ref.split())} words{'' if ok else '  <-- EMPTY/SHORT'}")
        rows = read_jsonl(out)
        bad = [r["qid"] for r in rows if not r["ref_ok"]]
        log(f"{s}: {len(rows)} references; {len(bad)} empty or very short {bad[:10] if bad else ''}")
    if teacher is None:
        ollama_unload(args.model)


if __name__ == "__main__":
    main()
