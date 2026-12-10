"""R6 step 2: write one English test question per selected passage (Ollama).

Acts are drawn at random (fixed seed) from the eligible list of step 1; up to
--per-act passages are drawn from each Act until --target questions are planned.
Each question records its source passage (gold passage for R5).

Needs Ollama running with the question-writer model (default gemma3:27b;
use --model gemma2:9b if the 27B model is too slow on this GPU).
Resumable. Outputs in OUT/heldout/: heldout_draft.jsonl and heldout_review.csv.

After this step, a team member opens heldout_review.csv in Excel, reads each
question next to its passage, sets keep=0 for bad ones (or fixes the wording),
saves as "CSV UTF-8", and then runs r6_3_build_testsets.py.
"""
import argparse
import random

from rk import config as C
from rk.common import (setup_console, log, die, read_json, read_jsonl, append_jsonl, write_csv,
                       has_bangla)
from rk.heldout import QGEN_PROMPT, clean_question, question_problems
from rk.llm import ollama_generate, ollama_has, ollama_unload


def make_plan(eligible, target, per_act, min_per_act, max_acts, seed):
    rng = random.Random(seed)
    acts = [a for a in eligible.values() if len(a["usable"]) >= min_per_act]
    acts.sort(key=lambda a: a["act_index"])
    rng.shuffle(acts)
    plan, used_acts = [], 0
    for a in acts:
        if len(plan) >= target or used_acts >= max_acts:
            break
        picks = rng.sample(a["usable"], min(per_act, len(a["usable"])))
        picks.sort(key=lambda c: c["chunk_id"])
        for c in picks:
            plan.append({**c, "act_index": a["act_index"], "act_title": a["act_title"]})
        used_acts += 1
    return plan[:target] if len(plan) > target else plan


def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=int, default=130, help="number of questions to write")
    ap.add_argument("--per-act", type=int, default=6)
    ap.add_argument("--min-per-act", type=int, default=3)
    ap.add_argument("--max-acts", type=int, default=25)
    ap.add_argument("--model", default=C.QGEN_OLLAMA)
    ap.add_argument("--seed", type=int, default=C.DEFAULT_SEED)
    args = ap.parse_args()

    out = C.OUT / "heldout"
    elig_path = out / "eligible_acts.json"
    if not elig_path.exists():
        die(f"{elig_path} not found. Run r6_1_select_heldout_acts.py first.")
    eligible = read_json(elig_path)["acts"]
    plan = make_plan(eligible, args.target, args.per_act, args.min_per_act, args.max_acts, args.seed)
    n_acts = len({p["act_index"] for p in plan})
    log(f"Plan: {len(plan)} passages from {n_acts} Acts (seed {args.seed})")
    if len(plan) < args.target:
        log(f"WARNING: only {len(plan)} passages available for a target of {args.target}. "
            "Lower --min-per-act or raise --max-acts / --per-act.")
    if not plan:
        die("Nothing to do.")

    try:
        if not ollama_has(args.model):
            die(f"Ollama model '{args.model}' is not installed. Run: ollama pull {args.model}")
    except Exception as e:
        die(f"Cannot reach Ollama at {C.OLLAMA_URL} ({e}). Start Ollama first.")

    draft = out / "heldout_draft.jsonl"
    done = {r["chunk_id"]: r for r in read_jsonl(draft)} if draft.exists() else {}
    seen_q = {r["question"].lower() for r in done.values()}
    for k, c in enumerate(plan, 1):
        if c["chunk_id"] in done:
            continue
        prompt = QGEN_PROMPT.format(act_title=c["act_title"], topic=c["topic"], passage=c["text"])
        q, probs, attempts = "", ["not_generated"], 0
        for attempt in range(3):
            attempts = attempt + 1
            raw, _ = ollama_generate(prompt, args.model, temperature=0.3 if attempt == 0 else 0.7,
                                     seed=args.seed + attempt, num_predict=120, num_ctx=4096)
            cand = clean_question(raw)
            cand_probs = question_problems(cand)
            if cand.lower() in seen_q:
                cand_probs.append("duplicate")
            if attempt == 0 or len(cand_probs) < len(probs):   # keep the best attempt
                q, probs = cand, cand_probs
            if not probs:
                break
        seen_q.add(q.lower())
        row = {"chunk_id": c["chunk_id"], "act_index": c["act_index"], "act_title": c["act_title"],
               "topic": c["topic"], "topic_index": c["topic_index"], "passage": c["text"],
               "passage_lang": "bn" if has_bangla(c["text"]) else "en", "question": q,
               "problems": ";".join(probs), "attempts": attempts, "model": args.model}
        append_jsonl(draft, row)
        done[c["chunk_id"]] = row
        log(f"[{k}/{len(plan)}] {q[:100]}{'  <-- ' + row['problems'] if probs else ''}")
    ollama_unload(args.model)

    # Assign ids in plan order and write the review sheet.
    review = []
    for k, c in enumerate(plan, 1):
        r = done[c["chunk_id"]]
        review.append({**r, "qid": f"heldout_{k:03d}", "keep": 0 if r["problems"] else 1, "reviewer_note": ""})
    sheet = out / "heldout_review.csv"
    if sheet.exists():
        backup = out / "heldout_review.previous.csv"
        sheet.replace(backup)
        log(f"Existing review sheet moved to {backup} (your edits are kept there).")
    write_csv(sheet, review, ["qid", "keep", "question", "problems", "act_title", "topic", "passage",
                              "passage_lang", "chunk_id", "act_index", "topic_index", "reviewer_note"])
    n_bad = sum(1 for r in review if r["problems"])
    log(f"Wrote {sheet}: {len(review)} questions, {n_bad} flagged (keep=0).")
    log("Next: review the sheet (keep=1/0, fix wording if needed), save as CSV UTF-8, then run r6_3_build_testsets.py")


if __name__ == "__main__":
    main()
