"""R6 step 3: build the test sets used by every later step.

  old50   : the 50 questions of the paper (last 50 lines of remaining_queries.txt),
            kept as the secondary "in-domain" set; in_train marks the 31 seen in training.
  heldout : the reviewed questions from OUT/heldout/heldout_review.csv (keep=1),
            each with its gold passage.
  real    : optional, from data/testsets/real_questions.csv (see the template next to it).

Outputs: OUT/testsets/<set>.jsonl
"""
import argparse

from rk import config as C
from rk.common import (setup_console, log, die, read_csv, write_jsonl, training_questions, has_bangla,
                       testset_path)
from rk.heldout import question_problems

TRUE = {"1", "y", "yes", "true", "keep", "x"}


def build_old50(train_q):
    lines = [l.strip() for l in open(C.REMAINING_QUERIES, encoding="utf-8") if l.strip()]
    qs = lines[-50:]
    return [{"qid": f"old50_{i:02d}", "set": "old50", "question": q, "in_train": q in train_q,
             "gold_chunk_ids": [], "gold_sections": [], "gold_act_index": None} for i, q in enumerate(qs, 1)]


def build_heldout(train_q):
    sheet = C.OUT / "heldout" / "heldout_review.csv"
    if not sheet.exists():
        log(f"  {sheet} not found; skipping the held-out set (run r6_2_generate_questions.py).")
        return None
    rows = read_csv(sheet)
    need = {"qid", "keep", "question", "chunk_id", "act_index", "topic_index"}
    if not rows or not need.issubset(rows[0].keys()):
        die(f"{sheet} is missing columns {sorted(need)}.")
    out, seen = [], set()
    for r in rows:
        if str(r["keep"]).strip().lower() not in TRUE:
            continue
        q = " ".join(r["question"].split())
        if not q:
            continue
        probs = question_problems(q)
        if probs:
            log(f"  note: {r['qid']} kept although it has: {';'.join(probs)}")
        if q.lower() in seen:
            log(f"  dropping duplicate question {r['qid']}")
            continue
        seen.add(q.lower())
        ai, ti, cid = int(float(r["act_index"])), int(float(r["topic_index"])), int(float(r["chunk_id"]))
        out.append({"qid": r["qid"], "set": "heldout", "question": q, "in_train": q in train_q,
                    "gold_chunk_ids": [cid], "gold_sections": [[ai, ti]], "gold_act_index": ai,
                    "act_title": r.get("act_title", ""), "topic": r.get("topic", ""),
                    "passage_lang": r.get("passage_lang", "")})
    return out


def build_real(train_q):
    p = C.REAL_QUESTIONS_CSV
    if not p.exists():
        log(f"  {p} not found; skipping the real-question set (optional).")
        return None
    out = []
    for r in read_csv(p):
        q = " ".join((r.get("question") or "").split())
        if not q:
            continue
        if has_bangla(q):
            log(f"  WARNING: real question in Bangla script; scores are English-only, please add an English version: {q[:60]}")
        out.append({"qid": f"real_{len(out) + 1:03d}", "set": "real", "question": q, "in_train": q in train_q,
                    "source_type": r.get("source_type", ""), "note": r.get("note", ""),
                    "gold_chunk_ids": [], "gold_sections": [], "gold_act_index": None})
    return out


def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["old50", "heldout", "real"], choices=["old50", "heldout", "real"])
    args = ap.parse_args()

    train_q = set(training_questions())
    (C.OUT / "testsets").mkdir(parents=True, exist_ok=True)
    builders = {"old50": build_old50, "heldout": build_heldout, "real": build_real}
    for s in args.sets:
        rows = builders[s](train_q)
        if rows is None:
            continue
        if not rows:
            log(f"WARNING: set '{s}' has no questions (all keep=0 or empty file); not written.")
            continue
        write_jsonl(testset_path(s), rows)
        n_in = sum(r["in_train"] for r in rows)
        log(f"{s}: {len(rows)} questions written to {testset_path(s)} ({n_in} exactly in the training set)")
        if s == "old50" and n_in != 31:
            log(f"  WARNING: expected 31 of the old 50 in training, found {n_in}")
        if s == "heldout":
            acts = {r["gold_act_index"] for r in rows}
            log(f"  heldout covers {len(acts)} Acts")


if __name__ == "__main__":
    main()
