"""Retrieve passages once for every test set and every retriever, and store them.

For each (set, retriever) this writes OUT/contexts/<set>__<retriever>.jsonl with the
top-10 ranking, the scores, the 3 passages given to the model and the context text.
Every later step (references, student answers, R5 retrieval metrics, gold-label
sheet) reads these files, so all of them use exactly the same passages.

Retrievers (R5): hybrid (the paper's 60/40 fusion with the 0.40 cosine rule),
dense (e5-large cosine only), bm25 (BM25 only).
"""
import argparse

from rk import config as C
from rk.common import (setup_console, log, die, write_jsonl, load_testset, available_sets, contexts_path,
                       refs_path, read_jsonl)
from rk.retrieval import Retriever


def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["old50", "heldout", "real"])
    ap.add_argument("--retrievers", nargs="+", default=list(C.RETRIEVERS), choices=list(C.RETRIEVERS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    sets = available_sets(args.sets)
    if not sets:
        die("No test sets found. Run r6_3_build_testsets.py first.")
    r = Retriever(device=args.device)
    (C.OUT / "contexts").mkdir(parents=True, exist_ok=True)
    for s in sets:
        rows = load_testset(s, args.limit or None)
        log(f"{s}: retrieving for {len(rows)} questions ...")
        embs = r.encode_queries([x["question"] for x in rows])
        per_mode = {m: [] for m in args.retrievers}
        for x, e in zip(rows, embs):
            res = r.search_all(x["question"], e)
            for m in args.retrievers:
                per_mode[m].append({"qid": x["qid"], "question": x["question"], "retriever": m, **res[m]})
        for m in args.retrievers:
            p = contexts_path(s, m)
            write_jsonl(p, per_mode[m])
            removed = sum(y["threshold_removed"] for y in per_mode[m])
            log(f"  wrote {p} (threshold removed {removed} candidates in total)")
        if C.REFERENCE_RETRIEVER in args.retrievers and refs_path(s).exists():
            old = {y["qid"]: y.get("context_ids") for y in read_jsonl(refs_path(s))}
            changed = [y["qid"] for y in per_mode[C.REFERENCE_RETRIEVER]
                       if y["qid"] in old and old[y["qid"]] != y["final_ids"]]
            if changed:
                log(f"  WARNING: {len(changed)} questions now get different passages than their saved reference "
                    f"({changed[:5]}). Delete {refs_path(s)} and rerun e0_make_references.py.")


if __name__ == "__main__":
    main()
