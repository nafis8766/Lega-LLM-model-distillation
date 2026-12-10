"""Score every answers file against the frozen references, and run the paired tests.

Metrics (as in the paper): ROUGE-L F1, sentence BLEU, BERTScore F1 (rescaled).
Paired tests (as in the paper): mean difference with 95% t-interval, number of
questions improved/worse/tied, Wilcoxon signed-rank (p and normal-approx z).
These metrics measure similarity to the teacher's answer, not legal correctness.

Default comparisons (computed when both answer files exist):
  R2: kd vs ce (the main test), kd vs base, ce vs base, kd vs p1, ce vs p1,
      kd_renorm vs kd (R3, optional), final vs base, final vs kd (reproduction check)
  R5: final hybrid vs dense, final hybrid vs bm25, final dense vs bm25
Add more with --pairs "setA@retr:setB@retr", e.g. --pairs kd_s43@hybrid:ce_s43@hybrid

Outputs in OUT/scores/: items/<set>__<system>__<retriever>.csv, summary.csv/.md,
paired.csv/.md, seen_vs_unseen.md (old 50 split by training overlap)
"""
import argparse
import glob
import os

from rk import config as C
from rk.common import (setup_console, log, die, read_jsonl, write_csv, write_text, refs_path, load_testset,
                       testset_path)
from rk.stats import paired, describe

DEFAULT_PAIRS = [
    ("kd@hybrid", "ce@hybrid"),
    ("kd@hybrid", "base@hybrid"),
    ("ce@hybrid", "base@hybrid"),
    ("kd@hybrid", "p1@hybrid"),
    ("ce@hybrid", "p1@hybrid"),
    ("kd_renorm@hybrid", "kd@hybrid"),
    ("final@hybrid", "base@hybrid"),
    ("final@hybrid", "kd@hybrid"),
    ("final@hybrid", "final@dense"),
    ("final@hybrid", "final@bm25"),
    ("final@dense", "final@bm25"),
]
METRICS = ["rougeL", "bertscore", "bleu"]


def parse_pair(text):
    a, b = text.split(":")
    return a.strip(), b.strip()


def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="*", default=[], help='extra pairs like "kd@hybrid:ce@hybrid"')
    ap.add_argument("--no-bertscore", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(str(C.OUT / "answers" / "*.jsonl")))
    if not files:
        die(f"No answer files in {C.OUT / 'answers'}. Run eval_generate.py first.")
    from rk.metrics import Scorer
    scorer = Scorer(device=args.device, with_bertscore=not args.no_bertscore)

    refs_cache, sets_cache = {}, {}
    scores = {}       # (set, system, retriever) -> {qid: {metric: value}}
    meta = {}
    items_dir = C.OUT / "scores" / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        base = os.path.basename(f)[:-len(".jsonl")]
        parts = base.split("__")
        if len(parts) != 3:
            continue
        s, system, retr = parts
        if s not in refs_cache:
            if not refs_path(s).exists():
                log(f"  no references for set '{s}'; skipping {base}")
                continue
            refs_cache[s] = {r["qid"]: r for r in read_jsonl(refs_path(s))}
            sets_cache[s] = {r["qid"]: r for r in load_testset(s)} if testset_path(s).exists() else {}
        refs = refs_cache[s]
        ans = [a for a in read_jsonl(f) if a["qid"] in refs and refs[a["qid"]].get("ref_ok", True)]
        if not ans:
            continue
        res = scorer.score_all([a["answer"] for a in ans], [refs[a["qid"]]["reference"] for a in ans])
        rows = []
        for a, m in zip(ans, res):
            q = sets_cache[s].get(a["qid"], {})
            rows.append({"qid": a["qid"], **m, "n_tokens": a.get("n_tokens"), "latency_s": a.get("latency_s"),
                         "tok_s": a.get("tok_s"), "in_train": q.get("in_train"),
                         "passage_lang": q.get("passage_lang", "")})
        write_csv(items_dir / f"{base}.csv", rows, list(rows[0].keys()))
        scores[(s, system, retr)] = {r["qid"]: r for r in rows}
        meta[(s, system, retr)] = len(rows)
        log(f"scored {base}: n={len(rows)}, ROUGE-L {sum(r['rougeL'] for r in rows) / len(rows):.4f}")

    if not scores:
        die("Nothing could be scored (missing references?). Run e0_make_references.py first.")

    # ---------------- summary
    summ = []
    for (s, system, retr), d in sorted(scores.items()):
        v = list(d.values())
        row = {"set": s, "system": system, "retriever": retr, "n": len(v)}
        for m in METRICS:
            ds = describe([x[m] for x in v])
            row[f"{m}_mean"] = ds.get("mean")
            row[f"{m}_sd"] = ds.get("sd")
        row["avg_tokens"] = describe([x["n_tokens"] for x in v if x["n_tokens"] is not None]).get("mean")
        row["avg_tok_s"] = describe([x["tok_s"] for x in v if x["tok_s"] is not None]).get("mean")
        summ.append(row)
    out = C.OUT / "scores"
    write_csv(out / "summary.csv", summ, list(summ[0].keys()))
    md = ["# Answer similarity to the frozen teacher references", "",
          "| Set | System | Retriever | N | ROUGE-L | BERTScore | BLEU | Avg tokens |", "|---|---|---|---|---|---|---|---|"]
    for r in summ:
        md.append(f"| {r['set']} | {r['system']} | {r['retriever']} | {r['n']} | {r['rougeL_mean']:.4f} | "
                  f"{(r['bertscore_mean'] if r['bertscore_mean'] is not None else float('nan')):.4f} | "
                  f"{r['bleu_mean']:.4f} | {(r['avg_tokens'] or 0):.0f} |")
    md += ["", "These scores measure similarity to the teacher's answer, not legal correctness."]
    write_text(out / "summary.md", "\n".join(md) + "\n")

    # ---------------- paired comparisons
    pairs = list(DEFAULT_PAIRS) + [parse_pair(p) for p in args.pairs]
    prs = []
    sets = sorted({k[0] for k in scores})
    for s in sets:
        for a, b in pairs:
            sa, ra = a.split("@")
            sb, rb = b.split("@")
            if (s, sa, ra) not in scores or (s, sb, rb) not in scores:
                continue
            A, B = scores[(s, sa, ra)], scores[(s, sb, rb)]
            common = sorted(set(A) & set(B))
            if len(common) < 2:
                continue
            for m in METRICS:
                va = [A[q][m] for q in common]
                vb = [B[q][m] for q in common]
                if any(x != x for x in va + vb):   # NaN (e.g. --no-bertscore)
                    continue
                st = paired(va, vb)
                prs.append({"set": s, "A": a, "B": b, "metric": m, **st})
    if prs:
        write_csv(out / "paired.csv", prs, list(prs[0].keys()))
        md = ["# Paired comparisons (A minus B, same questions, same references)", "",
              "| Set | A | B | Metric | N | Mean A | Mean B | Diff | 95% CI | A better / worse / tie | Wilcoxon p | z |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in prs:
            md.append(f"| {r['set']} | {r['A']} | {r['B']} | {r['metric']} | {r['n']} | {r['mean_a']:.4f} | "
                      f"{r['mean_b']:.4f} | {r['diff']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | "
                      f"{r['wins']} / {r['losses']} / {r['ties']} | {r['wilcoxon_p']:.4g} | {r['wilcoxon_z']:.2f} |")
        md += ["", "R2 reading guide: if the kd vs ce interval for ROUGE-L lies above zero, the KL term helped;",
               "if it includes zero, the KL term made no measurable difference at this scale."]
        write_text(out / "paired.md", "\n".join(md) + "\n")
        log(f"Paired comparisons: {out / 'paired.md'}")

    # ---------------- old 50: seen vs unseen in training (R6)
    lines = ["# Old 50 questions: seen vs not seen in training (ROUGE-L)", "",
             "| System | Retriever | Seen N | Seen mean | Unseen N | Unseen mean |", "|---|---|---|---|---|---|"]
    for (s, system, retr), d in sorted(scores.items()):
        if s != "old50":
            continue
        seen = [x["rougeL"] for x in d.values() if x["in_train"] is True]
        unseen = [x["rougeL"] for x in d.values() if x["in_train"] is False]
        if seen and unseen:
            lines.append(f"| {system} | {retr} | {len(seen)} | {sum(seen) / len(seen):.4f} | {len(unseen)} | "
                         f"{sum(unseen) / len(unseen):.4f} |")
    write_text(out / "seen_vs_unseen.md", "\n".join(lines) + "\n")

    # ---------------- held-out: English vs Bangla source passages (most never-seen Acts are Bangla)
    lines = ["# Held-out questions by language of the source passage (ROUGE-L)", "",
             "| System | Retriever | English N | English mean | Bangla N | Bangla mean |", "|---|---|---|---|---|---|"]
    for (s, system, retr), d in sorted(scores.items()):
        if s != "heldout":
            continue
        en = [x["rougeL"] for x in d.values() if x["passage_lang"] == "en"]
        bn = [x["rougeL"] for x in d.values() if x["passage_lang"] == "bn"]
        lines.append(f"| {system} | {retr} | {len(en)} | {(sum(en) / len(en)) if en else float('nan'):.4f} | "
                     f"{len(bn)} | {(sum(bn) / len(bn)) if bn else float('nan'):.4f} |")
    write_text(out / "heldout_by_language.md", "\n".join(lines) + "\n")
    print("\n".join(md if prs else []))
    log(f"Summary: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
