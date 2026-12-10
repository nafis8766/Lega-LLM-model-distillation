"""R5 step 1: make a labelling sheet for test questions without a known gold passage
(the old 50 and the real questions; held-out questions already have one).

For each question the top --depth passages of each retriever (dense, BM25, hybrid)
are pooled, duplicates removed and shuffled, so the labeller cannot tell which
retriever found which passage. The labeller writes 1 in the 'relevant' column if
the passage contains (part of) the answer, 0 if not. A second person can fill
'relevant_2' independently; r5_2 then reports Cohen's kappa.

Output: OUT/r5/gold_sheet_<set>.csv  (open in Excel, save as "CSV UTF-8")
"""
import argparse
import random

from rk import config as C
from rk.common import (setup_console, log, die, read_jsonl, read_csv, write_csv, available_sets, contexts_path,
                       load_testset)

FIELDS = ["qid", "question", "cand_no", "chunk_id", "act_title", "topic", "passage", "relevant", "relevant_2", "note"]


def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["old50", "real"])
    ap.add_argument("--depth", type=int, default=5, help="passages taken from each retriever's ranking")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true", help="replace a sheet that already has labels")
    args = ap.parse_args()

    sets = available_sets(args.sets)
    if not sets:
        die("No test sets found. Run r6_3_build_testsets.py first.")
    for s in sets:
        for r in C.RETRIEVERS:
            if not contexts_path(s, r).exists():
                die(f"{contexts_path(s, r)} not found. Run retrieve.py first.")

    from rk.retrieval import Retriever
    idx = Retriever(with_bm25=False, with_embedder=False)
    out_dir = C.OUT / "r5"
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in sets:
        path = out_dir / f"gold_sheet_{s}.csv"
        if path.exists() and not args.overwrite:
            labelled = [r for r in read_csv(path) if (r.get("relevant") or "").strip()]
            if labelled:
                log(f"{path} already has {len(labelled)} labels; not overwriting (use --overwrite).")
                continue
        qs = load_testset(s, args.limit or None)
        ctx = {r: {x["qid"]: x for x in read_jsonl(contexts_path(s, r))} for r in C.RETRIEVERS}
        rows = []
        for q in qs:
            pool = []
            for r in C.RETRIEVERS:
                x = ctx[r].get(q["qid"])
                if x is None:
                    continue
                for cid in x["candidate_ids"][:args.depth]:
                    if cid not in pool:
                        pool.append(cid)
            random.Random(f"{q['qid']}-{C.DEFAULT_SEED}").shuffle(pool)
            for k, cid in enumerate(pool, 1):
                rows.append({"qid": q["qid"], "question": q["question"], "cand_no": k, "chunk_id": cid,
                             "act_title": idx.act_title[cid], "topic": idx.topic[cid], "passage": idx.texts[cid],
                             "relevant": "", "relevant_2": "", "note": ""})
        write_csv(path, rows, FIELDS)
        log(f"{path}: {len(qs)} questions, {len(rows)} passages to label "
            f"({len(rows) / max(1, len(qs)):.1f} per question)")
    log("Label: relevant = 1 if the passage states (part of) the answer, else 0. Leave a question's rows all 0 "
        "if no passage answers it. Save as CSV UTF-8, then run r5_2_retrieval_eval.py.")


if __name__ == "__main__":
    main()
