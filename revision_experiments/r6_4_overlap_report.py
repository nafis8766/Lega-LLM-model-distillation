"""R6 step 4: how close is each test question to the training questions?

For every question in each test set: the highest e5-large cosine similarity to any
of the 9,429 training questions (and which one), an exact-match flag, and the
highest word-set Jaccard similarity. As a yardstick, the same is computed for a
random sample of training questions against the rest of the training set.
e5 cosines are compressed (unrelated texts often score 0.7+), so compare sets
with each other and with the yardstick, not with a fixed cut-off.

Outputs in OUT/overlap/: <set>_overlap.csv, summary.md, summary.json,
max_cosine_hist.png, max_jaccard_hist.png
"""
import argparse
import random
import re

from rk import config as C
from rk.common import (setup_console, log, die, read_jsonl, write_csv, write_json, write_text,
                       training_questions, load_testset, available_sets)
from rk.stats import describe

_W = re.compile(r"\w+", re.UNICODE)


def wordset(text):
    return set(_W.findall(text.lower()))


def max_jaccard(q, train_sets):
    a = wordset(q)
    best, arg = 0.0, -1
    for j, b in enumerate(train_sets):
        u = len(a | b)
        if u:
            s = len(a & b) / u
            if s > best:
                best, arg = s, j
    return best, arg


def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["old50", "heldout", "real"])
    ap.add_argument("--train-limit", type=int, default=0, help="smoke test: use only N training questions")
    ap.add_argument("--yardstick", type=int, default=1000, help="training questions used as the yardstick")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import numpy as np
    from sentence_transformers import SentenceTransformer

    sets = available_sets(args.sets)
    if not sets:
        die("No test sets found. Run r6_3_build_testsets.py first.")
    train_q = training_questions()
    if args.train_limit:
        train_q = train_q[:args.train_limit]
    train_exact = set(train_q)
    device = args.device
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Loading {C.EMBED_MODEL} on {device} ...")
    model = SentenceTransformer(C.EMBED_MODEL, device=device)
    enc = lambda qs: model.encode(["query: " + q for q in qs], batch_size=64, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    cache = C.OUT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    cpath = cache / f"train_questions_e5large_{len(train_q)}.npy"
    if cpath.exists():
        T = np.load(cpath)
    else:
        log(f"Encoding {len(train_q)} training questions (cached afterwards) ...")
        T = enc(train_q)
        np.save(cpath, T)
    train_sets = [wordset(q) for q in train_q]

    out = C.OUT / "overlap"
    out.mkdir(parents=True, exist_ok=True)
    results, summary = {}, {}
    for s in sets:
        rows = load_testset(s)
        Q = enc([r["question"] for r in rows])
        sims = Q @ T.T
        recs = []
        for i, r in enumerate(rows):
            j = int(np.argmax(sims[i]))
            jac, jj = max_jaccard(r["question"], train_sets)
            recs.append({"qid": r["qid"], "question": r["question"], "exact_in_train": r["question"] in train_exact,
                         "max_cosine": float(sims[i, j]), "nearest_train_question": train_q[j],
                         "max_jaccard": jac, "nearest_by_words": train_q[jj] if jj >= 0 else ""})
        write_csv(out / f"{s}_overlap.csv", recs, list(recs[0].keys()))
        results[s] = recs
        cos = [x["max_cosine"] for x in recs]
        summary[s] = {"n": len(recs), "exact_in_train": sum(x["exact_in_train"] for x in recs),
                      "max_cosine": describe(cos), "max_jaccard": describe([x["max_jaccard"] for x in recs]),
                      "share_cos_ge_0.95": sum(c >= 0.95 for c in cos) / len(cos),
                      "share_cos_ge_0.90": sum(c >= 0.90 for c in cos) / len(cos)}
        log(f"{s}: mean max cosine {summary[s]['max_cosine']['mean']:.3f}, exact matches {summary[s]['exact_in_train']}")

    # Yardstick: training questions against the rest of the training set (excluding identical text).
    rng = random.Random(C.DEFAULT_SEED)
    idx = rng.sample(range(len(train_q)), min(args.yardstick, len(train_q)))
    ys, yj = [], []
    for i in idx:
        sim = T @ T[i]
        same = [k for k, q in enumerate(train_q) if q == train_q[i]]
        sim[same] = -1.0
        ys.append(float(sim.max()))
        others = [b for k, b in enumerate(train_sets) if train_q[k] != train_q[i]]
        yj.append(max_jaccard(train_q[i], others)[0])
    summary["train_vs_train_yardstick"] = {"n": len(idx), "max_cosine": describe(ys), "max_jaccard": describe(yj)}

    write_json(out / "summary.json", summary)
    lines = ["# R6 step 4: similarity of test questions to the training questions", "",
             "| Set | N | Exact in training | Max cosine mean | median | p90 | share >= 0.95 | Max Jaccard mean |",
             "|---|---|---|---|---|---|---|---|"]
    for s in sets:
        d = summary[s]
        lines.append(f"| {s} | {d['n']} | {d['exact_in_train']} | {d['max_cosine']['mean']:.3f} | "
                     f"{d['max_cosine']['median']:.3f} | {d['max_cosine']['p90']:.3f} | {d['share_cos_ge_0.95']:.0%} | "
                     f"{d['max_jaccard']['mean']:.3f} |")
    y = summary["train_vs_train_yardstick"]
    lines.append(f"| training vs rest of training (yardstick) | {y['n']} | - | {y['max_cosine']['mean']:.3f} | "
                 f"{y['max_cosine']['median']:.3f} | {y['max_cosine']['p90']:.3f} | - | {y['max_jaccard']['mean']:.3f} |")
    lines += ["", "Cosine: multilingual-e5-large with the 'query: ' prefix. Jaccard: overlap of lower-cased word sets.",
              "Per-question details and the nearest training question are in <set>_overlap.csv."]
    write_text(out / "summary.md", "\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for key, fname, label in (("max_cosine", "max_cosine_hist.png", "Highest cosine similarity to a training question"),
                                  ("max_jaccard", "max_jaccard_hist.png", "Highest word-overlap (Jaccard) with a training question")):
            fig, ax = plt.subplots(figsize=(7, 4))
            series = [(s, [x[key] for x in results[s]]) for s in sets]
            series.append(("training vs training", ys if key == "max_cosine" else yj))
            lo = min(min(v) for _, v in series)
            hi = max(max(v) for _, v in series)
            bins = np.linspace(lo, hi, 30)
            for name, v in series:
                ax.hist(v, bins=bins, alpha=0.45, density=True, label=f"{name} (n={len(v)})")
            ax.set_xlabel(label, fontsize=11)
            ax.set_ylabel("Density", fontsize=11)
            ax.legend(fontsize=10)
            fig.tight_layout()
            fig.savefig(out / fname, dpi=200)
            plt.close(fig)
        log(f"Histograms saved in {out}")
    except Exception as e:
        log(f"(could not draw histograms: {e})")


if __name__ == "__main__":
    main()
