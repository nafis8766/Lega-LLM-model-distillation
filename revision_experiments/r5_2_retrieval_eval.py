"""R5 step 2: measure retrieval on its own (Reviewers A and C).

For each test set and retriever (dense, bm25, hybrid):
  Recall@1, Recall@3 (the 3 passages the model sees), Recall@10 and MRR@10, where a
  hit is a gold passage in the ranking. "Recall" here is the share of questions with
  at least one gold passage in the top K (one gold passage per held-out question).
  For held-out questions also: section-level Recall@3 (a passage of the same section,
  e.g. the overlapping neighbour chunk) and Act-level Recall@3.
Gold passages: held-out = the passage the question was written from (+ any passage
labelled relevant in OUT/r5/gold_sheet_heldout.csv, if made); old50/real = passages
labelled relevant in OUT/r5/gold_sheet_<set>.csv. Questions without gold are left out.

Also checks two method claims (Part 3, F3 of the review guide):
  - how many candidates the 0.40 cosine threshold removes, and what happens at higher thresholds;
  - whether the hybrid top 3 follows BM25 or the dense ranking.

Standard library only. Outputs in OUT/r5/: retrieval_summary.md/.csv,
retrieval_per_question.csv, threshold_sensitivity.csv
"""
import argparse

from rk import config as C
from rk.common import (setup_console, log, die, read_jsonl, read_csv, write_csv, write_text, available_sets,
                       contexts_path, load_testset)
from rk.stats import cohen_kappa, describe

TRUE = {"1", "y", "yes", "true", "x"}
FALSE = {"0", "n", "no", "false"}


def load_gold(set_name, qs):
    gold = {q["qid"]: {"chunks": set(q.get("gold_chunk_ids") or []),
                       "sections": {tuple(x) for x in (q.get("gold_sections") or [])},
                       "act": q.get("gold_act_index")} for q in qs}
    sheet = C.OUT / "r5" / f"gold_sheet_{set_name}.csv"
    kappa = None
    n_labels = 0
    if sheet.exists():
        rows = read_csv(sheet)
        pairs = []
        for r in rows:
            v = (r.get("relevant") or "").strip().lower()
            if v in TRUE or v in FALSE:
                n_labels += 1
            if v in TRUE and r["qid"] in gold:
                gold[r["qid"]]["chunks"].add(int(float(r["chunk_id"])))
            v2 = (r.get("relevant_2") or "").strip().lower()
            if (v in TRUE or v in FALSE) and (v2 in TRUE or v2 in FALSE):
                pairs.append((int(v in TRUE), int(v2 in TRUE)))
        if pairs:
            kappa = {"n_pairs": len(pairs), "kappa": cohen_kappa([a for a, _ in pairs], [b for _, b in pairs])}
    return gold, n_labels, kappa


def rank_of_first(ranking, gold_chunks):
    for k, cid in enumerate(ranking, 1):
        if cid in gold_chunks:
            return k
    return None


def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["old50", "heldout", "real"])
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.40, 0.75, 0.80, 0.82, 0.85])
    args = ap.parse_args()

    sets = available_sets(args.sets)
    if not sets:
        die("No test sets found.")
    out = C.OUT / "r5"
    out.mkdir(parents=True, exist_ok=True)
    per_q, summary, thr_rows, notes = [], [], [], []

    for s in sets:
        missing = [r for r in C.RETRIEVERS if not contexts_path(s, r).exists()]
        if missing:
            log(f"{s}: contexts missing for {missing}; run retrieve.py. Skipping.")
            continue
        qs = load_testset(s)
        gold, n_labels, kappa = load_gold(s, qs)
        with_gold = [q for q in qs if gold[q["qid"]]["chunks"]]
        note = f"- {s}: {len(qs)} questions, {len(with_gold)} with at least one gold passage"
        if n_labels:
            note += f" ({n_labels} passages labelled in the sheet)"
        if kappa:
            note += f"; Cohen's kappa between the two labellers = {kappa['kappa']:.2f} on {kappa['n_pairs']} passages"
        notes.append(note)
        if not with_gold:
            log(f"{s}: no gold passages yet (label OUT/r5/gold_sheet_{s}.csv first). Skipping metrics.")
            continue
        ctx = {r: {x["qid"]: x for x in read_jsonl(contexts_path(s, r))} for r in C.RETRIEVERS}

        for r in C.RETRIEVERS:
            hits = {1: 0, 3: 0, 10: 0}
            rr_sum, sec3, act3, n_sec, n_act, n = 0.0, 0, 0, 0, 0, 0
            for q in with_gold:
                x = ctx[r].get(q["qid"])
                if x is None:
                    continue
                n += 1
                g = gold[q["qid"]]
                ranking = x["candidate_ids"]
                k = rank_of_first(ranking, g["chunks"])
                for K in hits:
                    if k is not None and k <= K:
                        hits[K] += 1
                rr_sum += (1.0 / k) if k else 0.0
                meta = {cid: tuple(m) for cid, m in zip(x["ranked_ids"], x["ranked_meta"])}
                top3_meta = [meta.get(cid, (None, None)) for cid in x["final_ids"]]
                sec_hit = act_hit = None
                if g["sections"]:
                    n_sec += 1
                    sec_hit = any(m in g["sections"] for m in top3_meta)
                    sec3 += int(sec_hit)
                if g["act"] is not None:
                    n_act += 1
                    act_hit = any(m[0] == g["act"] for m in top3_meta)
                    act3 += int(act_hit)
                per_q.append({"set": s, "retriever": r, "qid": q["qid"], "question": q["question"],
                              "n_gold": len(g["chunks"]), "first_gold_rank": k or "",
                              "hit@1": int(bool(k and k <= 1)), "hit@3": int(bool(k and k <= 3)),
                              "hit@10": int(bool(k and k <= 10)),
                              "section_hit@3": "" if sec_hit is None else int(sec_hit),
                              "act_hit@3": "" if act_hit is None else int(act_hit),
                              "top1_cosine": x["ranked_sem"][0] if r != "bm25" else ""})
            summary.append({"set": s, "retriever": r, "n": n,
                            "recall@1": hits[1] / n, "recall@3": hits[3] / n, "recall@10": hits[10] / n,
                            "mrr@10": rr_sum / n,
                            "section_recall@3": (sec3 / n_sec) if n_sec else None,
                            "act_recall@3": (act3 / n_act) if n_act else None})

    # threshold check and BM25-dominance check use all questions (no gold needed)
    diag = []
    for s in sets:
        if not all(contexts_path(s, r).exists() for r in C.RETRIEVERS):
            continue
        qs = load_testset(s)
        gold, _, _ = load_gold(s, qs)
        ctx = {r: {x["qid"]: x for x in read_jsonl(contexts_path(s, r))} for r in C.RETRIEVERS}
        hyb = list(ctx["hybrid"].values())
        sems = [v for x in hyb for v in x["ranked_sem"]]
        removed = sum(x["threshold_removed"] for x in hyb)
        same_bm25 = [len(set(x["final_ids"]) & set(ctx["bm25"][x["qid"]]["final_ids"])) / 3 for x in hyb if x["qid"] in ctx["bm25"]]
        same_dense = [len(set(x["final_ids"]) & set(ctx["dense"][x["qid"]]["final_ids"])) / 3 for x in hyb if x["qid"] in ctx["dense"]]
        sem_spread = [max(x["ranked_sem"]) - min(x["ranked_sem"]) for x in hyb]
        bm_spread = [max(x["ranked_bm25n"]) - min(x["ranked_bm25n"]) for x in hyb]
        d_sem = describe(sems)
        diag.append(f"- {s}: cosine of the hybrid top-10 candidates ranges {d_sem['min']:.3f} to {d_sem['max']:.3f} "
                    f"(median {d_sem['median']:.3f}); the 0.40 threshold removed {removed} of {len(sems)} candidates. "
                    f"Within a question's top 10, cosine varies by {describe(sem_spread)['mean']:.3f} on average and "
                    f"normalised BM25 by {describe(bm_spread)['mean']:.3f}. The hybrid top 3 shares on average "
                    f"{describe(same_bm25)['mean']:.0%} of its passages with the BM25 top 3 and "
                    f"{describe(same_dense)['mean']:.0%} with the dense top 3.")
        for t in args.thresholds:
            fb, rem, hit3, ng = 0, 0, 0, 0
            for x in hyb:
                cands = [cid for cid, sv in zip(x["ranked_ids"], x["ranked_sem"]) if sv >= t]
                rem += len(x["ranked_ids"]) - len(cands)
                if not cands:
                    fb += 1
                    cands = x["ranked_ids"][:C.TOP_K_FINAL]
                final = cands[:C.TOP_K_FINAL]
                g = gold.get(x["qid"], {}).get("chunks") or set()
                if g:
                    ng += 1
                    hit3 += int(any(c in g for c in final))
            thr_rows.append({"set": s, "threshold": t, "questions": len(hyb),
                             "mean_removed_of_10": rem / max(1, len(hyb)), "fallback_share": fb / max(1, len(hyb)),
                             "questions_with_gold": ng, "recall@3": (hit3 / ng) if ng else None})

    if per_q:
        write_csv(out / "retrieval_per_question.csv", per_q, list(per_q[0].keys()))
    if summary:
        write_csv(out / "retrieval_summary.csv", summary, list(summary[0].keys()))
    if thr_rows:
        write_csv(out / "threshold_sensitivity.csv", thr_rows, list(thr_rows[0].keys()))

    fmt = lambda v: "-" if v is None else f"{v:.3f}"
    md = ["# R5: retrieval evaluation", "", "## Gold passages", ""] + notes
    md += ["", "## Retrieval metrics", "",
           "| Set | Retriever | N | Recall@1 | Recall@3 | Recall@10 | MRR@10 | Section Recall@3 | Act Recall@3 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        md.append(f"| {r['set']} | {r['retriever']} | {r['n']} | {fmt(r['recall@1'])} | {fmt(r['recall@3'])} | "
                  f"{fmt(r['recall@10'])} | {fmt(r['mrr@10'])} | {fmt(r['section_recall@3'])} | {fmt(r['act_recall@3'])} |")
    md += ["", "Recall@K = share of questions with a gold passage in the top K. The model sees the top 3.",
           "Dense and hybrid apply the 0.40 cosine rule; BM25 has no threshold.", "",
           "## Threshold and fusion checks", ""] + diag
    md += ["", "| Set | Threshold | Mean candidates removed (of 10) | Fallback share | Recall@3 |", "|---|---|---|---|---|"]
    for r in thr_rows:
        md.append(f"| {r['set']} | {r['threshold']:.2f} | {r['mean_removed_of_10']:.2f} | {r['fallback_share']:.0%} | "
                  f"{fmt(r['recall@3'])} |")
    write_text(out / "retrieval_summary.md", "\n".join(md) + "\n")
    print("\n".join(md))
    log(f"Saved {out / 'retrieval_summary.md'}")


if __name__ == "__main__":
    main()
