"""Held-out set: count declines and score the answerable subset (outputs/answerable_subset.md).

A question is in the answerable subset when hybrid retrieval put its source passage in the top 3
and the teacher reference does not decline to answer. Reads only files in ./outputs.
Standard library only:  python answerable_subset.py
"""
import csv
import json
import re
from pathlib import Path

from r8_score import paired

OUT = Path(__file__).resolve().parent / "outputs"
DEC = re.compile(r"(does not|do not|doesn't|did not)\s+(contain|provide|include|mention|specify|address|cover)|"
                 r"cannot (answer|provide|determine)|not (provided|mentioned|available|covered) in|"
                 r"no (information|mention)|unable to", re.I)


def jsonl(path):
    return {r["qid"]: r for r in (json.loads(l) for l in open(path, encoding="utf-8") if l.strip())}


def items(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["qid"]: r for r in csv.DictReader(f)}


ref = {q: r["reference"] for q, r in jsonl(OUT / "references" / "heldout.jsonl").items()}
fin = {q: r["answer"] for q, r in jsonl(OUT / "answers" / "heldout__final__hybrid.jsonl").items()}
with open(OUT / "r5" / "retrieval_per_question.csv", encoding="utf-8-sig", newline="") as f:
    hit = {r["qid"]: r["hit@3"] == "1" for r in csv.DictReader(f) if r["set"] == "heldout" and r["retriever"] == "hybrid"}

ref_dec = [q for q in ref if DEC.search(ref[q])]
miss = [q for q in ref if not hit[q]]
print(f"Teacher references that decline: {len(ref_dec)} of {len(ref)}; hybrid misses among them: "
      f"{sum(not hit[q] for q in ref_dec)}")
print(f"Final system declines on those: {sum(bool(DEC.search(fin[q])) for q in ref_dec)}")
print(f"Hybrid misses (source passage not in top 3): {len(miss)}; final system declines on them: "
      f"{sum(bool(DEC.search(fin[q])) for q in miss)}")
subset = [q for q in ref if hit[q] and not DEC.search(ref[q])]
print(f"Answerable subset: {len(subset)} questions")
A = items(OUT / "scores" / "items" / "heldout__final__hybrid.csv")
B = items(OUT / "scores" / "items" / "heldout__base__hybrid.csv")
r = paired([float(A[q]["rougeL"]) for q in subset], [float(B[q]["rougeL"]) for q in subset])
print(f"final vs base, ROUGE-L, N={r['n']}: {r['mean_a']:.4f} vs {r['mean_b']:.4f}, diff {r['diff']:+.4f} "
      f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}], better/worse/tie {r['wins']}/{r['losses']}/{r['ties']}, "
      f"Wilcoxon z {r['wilcoxon_z']:.2f}")
