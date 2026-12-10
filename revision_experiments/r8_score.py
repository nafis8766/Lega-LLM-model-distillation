"""R8: score the GGUF answers on this PC (standard library only) and compare them with the
server model ("final") and the untrained model ("base") on the same questions.

Metrics: ROUGE-L F1 and sentence BLEU, re-implemented to match rouge_score (no stemming) and
NLTK sentence_bleu (smoothing method 1) exactly. Before anything is scored, both are checked
against the GPU run's own per-question scores for final@hybrid; the script stops if they differ.
BERTScore needs PyTorch, so it comes from eval_score.py on the GPU PC (see README_R8.md).

Paired tests: mean difference with a 95% t-interval, better/worse/tie, Wilcoxon signed-rank z
with a normal-approximation p. eval_score.py on the GPU PC gives scipy's p-values.

Output: outputs/r8_gguf/scores/ (items/*.csv, r8_summary.md)
Run:  python r8_score.py
"""
import csv
import math
import re
import statistics
from collections import Counter
from pathlib import Path

from rk.common import setup_console, log, die, read_jsonl, write_csv, write_text
from rk.stats import wilcoxon_z, EPS

ROOT = Path(__file__).resolve().parent
GPU_OUT = ROOT / "outputs"
R8_OUT = ROOT / "outputs" / "r8_gguf"
SETS = ["old50", "heldout"]
DECLINE = re.compile(r"(does not|do not|doesn't|did not)\s+(contain|provide|include|mention|specify|address|cover)"
                     r"|cannot (answer|provide|determine)|not (provided|mentioned|available|covered) in"
                     r"|no (information|mention)|unable to", re.I)


# ---------------------------------------------------------------- metrics
def rouge_tokens(text):
    """rouge_score DefaultTokenizer without stemming: lower case, keep [a-z0-9] runs."""
    return [t for t in re.split(r"\s+", re.sub(r"[^a-z0-9]+", " ", text.lower())) if re.match(r"^[a-z0-9]+$", t)]


def lcs_len(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(hyp, ref):
    h, r = rouge_tokens(hyp), rouge_tokens(ref)
    if not h or not r:
        return 0.0
    lcs = lcs_len(r, h)
    p, rc = lcs / len(h), lcs / len(r)
    return 2 * p * rc / (p + rc) if p + rc > 0 else 0.0


def bleu(hyp, ref):
    """NLTK sentence_bleu([ref.split()], hyp.split(), smoothing_function=method1), weights 0.25 x 4."""
    h, r = hyp.split(), ref.split()
    if not h or not r:
        return 0.0
    nums, dens = [], []
    for n in range(1, 5):
        hc = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
        rc = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
        nums.append(sum(min(c, rc[g]) for g, c in hc.items()))
        dens.append(max(1, sum(hc.values())))
    if nums[0] == 0:
        return 0.0
    bp = 1.0 if len(h) > len(r) else math.exp(1 - len(r) / len(h))
    ps = [(0.1 / d) if c == 0 else c / d for c, d in zip(nums, dens)]
    return bp * math.exp(math.fsum(0.25 * math.log(p) for p in ps))


# ---------------------------------------------------------------- paired statistics (no scipy)
def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1) < 1e-14:
            break
    return h


def _betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    bt = math.exp(lbt)
    return bt * _betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - bt * _betacf(b, a, 1 - x) / b


def t_ppf_975(df):
    """97.5% quantile of Student's t, by bisection on the CDF."""
    cdf = lambda t: 1 - 0.5 * _betai(df / 2, 0.5, df / (df + t * t))
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < 0.975 else (lo, mid)
    return (lo + hi) / 2


def paired(a, b):
    n = len(a)
    d = [x - y for x, y in zip(a, b)]
    mean = sum(d) / n
    half = t_ppf_975(n - 1) * statistics.stdev(d) / math.sqrt(n)
    z = wilcoxon_z(d)
    return {"n": n, "mean_a": sum(a) / n, "mean_b": sum(b) / n, "diff": mean, "ci_low": mean - half,
            "ci_high": mean + half, "wins": sum(x > EPS for x in d), "losses": sum(x < -EPS for x in d),
            "ties": sum(abs(x) <= EPS for x in d), "wilcoxon_z": z, "p_normal_approx": math.erfc(abs(z) / math.sqrt(2))}


# ---------------------------------------------------------------- data
def load(path):
    return {r["qid"]: r for r in read_jsonl(path)}


def read_items(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["qid"]: r for r in csv.DictReader(f)}


def main():
    setup_console()
    for df, want in [(1, 12.7062047), (10, 2.2281389), (30, 2.0422725)]:   # textbook t table, 97.5%
        assert abs(t_ppf_975(df) - want) < 1e-6, ("t quantile check", df, t_ppf_975(df))

    # 1. check the metric code against the GPU run's own scores
    worst = {"rougeL": 0.0, "bleu": 0.0}
    refs, tests = {}, {}
    for s in SETS:
        refs[s] = {q: r for q, r in load(GPU_OUT / "references" / f"{s}.jsonl").items() if r.get("ref_ok", True)}
        tests[s] = load(GPU_OUT / "testsets" / f"{s}.jsonl")
        fin = load(GPU_OUT / "answers" / f"{s}__final__hybrid.jsonl")
        gpu = read_items(GPU_OUT / "scores" / "items" / f"{s}__final__hybrid.csv")
        for q, row in gpu.items():
            worst["rougeL"] = max(worst["rougeL"], abs(rouge_l(fin[q]["answer"], refs[s][q]["reference"]) - float(row["rougeL"])))
            worst["bleu"] = max(worst["bleu"], abs(bleu(fin[q]["answer"], refs[s][q]["reference"]) - float(row["bleu"])))
    if max(worst.values()) > 1e-9:
        die(f"Metric code does not match the GPU scores (largest difference {worst}). Not scoring.")
    log(f"metric check OK: largest difference from the GPU scores, ROUGE-L {worst['rougeL']:.1e}, BLEU {worst['bleu']:.1e}")

    # 2. score the GGUF answers
    items_dir = R8_OUT / "scores" / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    md = ["# R8: phone model file (GGUF, Q4_K_M) vs server model, same prompt and passages", "",
          f"Metric code checked against the GPU run: largest difference ROUGE-L {worst['rougeL']:.1e}, "
          f"BLEU {worst['bleu']:.1e}.", "",
          "BERTScore for gguf comes from eval_score.py on the GPU PC. Scores measure similarity to the "
          "teacher's answer, not legal correctness.", ""]
    summ, prs, agree_rows = [], [], []
    for s in SETS:
        gpath = R8_OUT / "answers" / f"{s}__gguf__hybrid.jsonl"
        if not gpath.exists():
            die(f"{gpath} not found. Run r8_gguf_generate.py first.")
        g = load(gpath)
        missing = set(refs[s]) - set(g)
        if missing:
            die(f"{s}: {len(missing)} questions have no GGUF answer yet (e.g. {sorted(missing)[:3]}). Finish the run first.")
        rows = []
        for q in refs[s]:
            a = g[q]
            rows.append({"qid": q, "rougeL": rouge_l(a["answer"], refs[s][q]["reference"]),
                         "bleu": bleu(a["answer"], refs[s][q]["reference"]), "bertscore": "",
                         "n_tokens": a["n_tokens"], "latency_s": a["latency_s"], "tok_s": a["tok_s"],
                         "prompt_tokens": a["prompt_tokens"], "stop": a["stop"],
                         "in_train": tests[s].get(q, {}).get("in_train"),
                         "passage_lang": tests[s].get(q, {}).get("passage_lang", "")})
        write_csv(items_dir / f"{s}__gguf__hybrid.csv", rows, list(rows[0].keys()))
        gs = {r["qid"]: r for r in rows}
        other = {name: read_items(GPU_OUT / "scores" / "items" / f"{s}__{name}__hybrid.csv") for name in ("final", "base")}
        for name, sc in [("base", other["base"]), ("final", other["final"]), ("gguf", gs)]:
            v = [sc[q] for q in refs[s]]
            bs = [float(x["bertscore"]) for x in v if x["bertscore"] not in ("", None)]
            summ.append({"set": s, "system": name, "n": len(v),
                         "rougeL": statistics.mean(float(x["rougeL"]) for x in v),
                         "bleu": statistics.mean(float(x["bleu"]) for x in v),
                         "bertscore": statistics.mean(bs) if bs else None,
                         "avg_tokens": statistics.mean(float(x["n_tokens"]) for x in v)})
        for b_name in ("final", "base"):
            for m in ("rougeL", "bleu"):
                st = paired([float(gs[q][m]) for q in refs[s]], [float(other[b_name][q][m]) for q in refs[s]])
                prs.append({"set": s, "A": "gguf@hybrid", "B": f"{b_name}@hybrid", "metric": m, **st})
        # agreement between the phone model and the server model on the same question
        fin = load(GPU_OUT / "answers" / f"{s}__final__hybrid.jsonl")
        sim = [rouge_l(g[q]["answer"], fin[q]["answer"]) for q in refs[s]]
        dg = {q: bool(DECLINE.search(g[q]["answer"])) for q in refs[s]}
        df = {q: bool(DECLINE.search(fin[q]["answer"])) for q in refs[s]}
        agree_rows.append({"set": s, "n": len(sim), "rougeL_gguf_vs_final": statistics.mean(sim),
                           "both_answer": sum(not dg[q] and not df[q] for q in refs[s]),
                           "both_decline": sum(dg[q] and df[q] for q in refs[s]),
                           "only_gguf_declines": sum(dg[q] and not df[q] for q in refs[s]),
                           "only_final_declines": sum(df[q] and not dg[q] for q in refs[s]),
                           "gguf_hit_768": sum(g[q]["stop"] == "limit" or (g[q]["n_tokens"] or 0) >= 768 for q in refs[s]),
                           "pc_tok_s": statistics.mean(g[q]["tok_s"] for q in refs[s]),
                           "pc_latency_s": statistics.mean(g[q]["latency_s"] for q in refs[s]),
                           "prompt_tokens": statistics.mean(g[q]["prompt_tokens"] for q in refs[s])})
        log(f"scored {s}: n={len(rows)}, gguf ROUGE-L {statistics.mean(r['rougeL'] for r in rows):.4f}")

    write_csv(R8_OUT / "scores" / "summary.csv", summ, list(summ[0].keys()))
    write_csv(R8_OUT / "scores" / "paired.csv", prs, list(prs[0].keys()))
    write_csv(R8_OUT / "scores" / "agreement.csv", agree_rows, list(agree_rows[0].keys()))
    md += ["## Similarity to the teacher references (hybrid retrieval)", "",
           "| Set | System | N | ROUGE-L | BLEU | BERTScore | Avg tokens |", "|---|---|---|---|---|---|---|"]
    for r in summ:
        bs = f"{r['bertscore']:.4f}" if r["bertscore"] is not None else "GPU PC"
        md.append(f"| {r['set']} | {r['system']} | {r['n']} | {r['rougeL']:.4f} | {r['bleu']:.4f} | {bs} | {r['avg_tokens']:.0f} |")
    md += ["", "## Paired comparisons (A minus B, same questions)", "",
           "| Set | A | B | Metric | N | Mean A | Mean B | Diff | 95% CI | A better / worse / tie | Wilcoxon z | p (normal approx.) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in prs:
        md.append(f"| {r['set']} | {r['A']} | {r['B']} | {r['metric']} | {r['n']} | {r['mean_a']:.4f} | {r['mean_b']:.4f} | "
                  f"{r['diff']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['wins']} / {r['losses']} / {r['ties']} | "
                  f"{r['wilcoxon_z']:.2f} | {r['p_normal_approx']:.3g} |")
    md += ["", "## Phone model file vs server model on the same question", "",
           "| Set | N | ROUGE-L gguf vs final | Both answer | Both decline | Only gguf declines | Only final declines | Hit 768 tokens |",
           "|---|---|---|---|---|---|---|---|"]
    for r in agree_rows:
        md.append(f"| {r['set']} | {r['n']} | {r['rougeL_gguf_vs_final']:.4f} | {r['both_answer']} | {r['both_decline']} | "
                  f"{r['only_gguf_declines']} | {r['only_final_declines']} | {r['gguf_hit_768']} |")
    md += ["", "Declines are found with the same pattern used to pick the lawyer-rating questions.", "",
           "## Speed on this PC's CPU (Ryzen 7 7700, 8 threads; not phone speed)", "",
           "| Set | Avg prompt tokens | Avg generation tokens/s | Avg total seconds per answer |", "|---|---|---|---|"]
    for r in agree_rows:
        md.append(f"| {r['set']} | {r['prompt_tokens']:.0f} | {r['pc_tok_s']:.1f} | {r['pc_latency_s']:.1f} |")
    write_text(R8_OUT / "scores" / "r8_summary.md", "\n".join(md) + "\n")
    print("\n".join(md))
    log(f"Written: {R8_OUT / 'scores' / 'r8_summary.md'}")


if __name__ == "__main__":
    main()
