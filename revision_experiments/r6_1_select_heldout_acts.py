"""R6 step 1: find Acts whose text never appeared in the training data, and the
passages inside them that are good sources for a test question.

An Act is excluded if its title is in any training context, its short title is in
any training question or teacher answer, or any of its passages shares >= 50% of
its 8-word shingles with the training contexts/answers. Amendment and Finance Acts
are also excluded. A passage is usable if it shares < 30% of its shingles with the
training data, has >= 40 words and is not a boilerplate section (short title,
repeal, rule-making power, ...).

CPU only, a few minutes.
Outputs in OUT/heldout/: act_exposure.csv, eligible_acts.json, summary.md
"""
import argparse

from rk import config as C
from rk.common import (setup_console, log, die, read_jsonl, write_json, write_csv, write_text,
                       split_training_prompt, has_bangla)
from rk.heldout import build_training_view, act_exposure, usable_chunk


def main():
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--act-max-frac", type=float, default=0.5)
    ap.add_argument("--chunk-max-frac", type=float, default=0.3)
    ap.add_argument("--min-words", type=int, default=40)
    args = ap.parse_args()

    import pandas as pd
    log(f"Reading {C.INDEX_PARQUET} ...")
    cols = ["text", "source", "act_title", "act_index", "topic", "topic_index", "chunk_index"]
    df = pd.read_parquet(C.INDEX_PARQUET, columns=cols).reset_index(drop=True)
    if len(df) != C.EXPECTED_INDEX_ROWS:
        log(f"WARNING: index has {len(df)} rows, expected {C.EXPECTED_INDEX_ROWS}")
    chunks = []
    for pos, r in enumerate(df.itertuples(index=False)):
        if r.source != "legislation.json":
            continue
        chunks.append({"chunk_id": pos, "act_index": int(r.act_index), "act_title": str(r.act_title),
                       "topic": r.topic if isinstance(r.topic, str) else "", "topic_index": int(r.topic_index),
                       "chunk_index": int(r.chunk_index), "text": str(r.text)})
    titles = {}
    for c in chunks:
        titles.setdefault(c["act_index"], set()).add(c["act_title"])
    bad = [k for k, v in titles.items() if len(v) > 1]
    if bad:
        die(f"act_index {bad[:5]} has more than one title in the index; the parquet is not the expected one.")
    log(f"{len(chunks)} legislation passages from {len(titles)} Acts")

    log(f"Reading training data {C.TRAIN_JSONL} ...")
    rows = read_jsonl(C.TRAIN_JSONL)
    view = build_training_view(rows, split_training_prompt)
    log(f"  {view['n']} training samples, {len(view['shingles']):,} distinct 8-word shingles")

    acts, frac = act_exposure(chunks, view, act_max_frac=args.act_max_frac)
    by_act = {}
    for c in chunks:
        by_act.setdefault(c["act_index"], []).append(c)

    eligible = {}
    table = []
    for ai in sorted(acts):
        a = acts[ai]
        usable = [c for c in by_act[ai]
                  if usable_chunk(c, frac.get(c["chunk_id"]), args.chunk_max_frac, args.min_words)]
        a["n_usable_chunks"] = len(usable)
        a["title_lang"] = "bn" if has_bangla(a["act_title"]) else "en"
        a["eligible"] = (a["excluded_because"] == "")
        table.append(dict(a))
        if a["eligible"] and usable:
            eligible[str(ai)] = {
                "act_index": ai, "act_title": a["act_title"], "title_lang": a["title_lang"],
                "n_chunks": a["n_chunks"], "max_frac": a["max_frac"],
                "usable": [{"chunk_id": c["chunk_id"], "topic": c["topic"], "topic_index": c["topic_index"],
                            "chunk_index": c["chunk_index"], "frac": frac.get(c["chunk_id"]),
                            "text": c["text"]} for c in usable]}

    out = C.OUT / "heldout"
    out.mkdir(parents=True, exist_ok=True)
    fields = ["act_index", "act_title", "title_lang", "n_chunks", "n_usable_chunks", "max_frac", "n_seen_chunks",
              "title_in_context", "title_in_qa", "amendment_or_finance", "seen_in_training", "eligible",
              "excluded_because"]
    write_csv(out / "act_exposure.csv", table, fields)
    write_json(out / "eligible_acts.json", {"settings": vars(args), "acts": eligible})

    n_seen = sum(1 for a in acts.values() if a["seen_in_training"])
    n_unseen = len(acts) - n_seen
    n_elig = len(eligible)
    n_usable = sum(len(e["usable"]) for e in eligible.values())
    ge3 = sum(1 for e in eligible.values() if len(e["usable"]) >= 3)
    lang_en = sum(1 for e in eligible.values() if e["title_lang"] == "en")
    summary = (
        "# R6 step 1: Acts never seen in training\n\n"
        f"- Acts in the index: {len(acts)}\n"
        f"- Acts whose text or title appeared in the training data: {n_seen}\n"
        f"- Acts never seen in training: {n_unseen}\n"
        f"- Of these, eligible (not Amendment/Finance Acts, with usable passages): {n_elig} "
        f"({lang_en} with English titles, {n_elig - lang_en} with Bangla titles)\n"
        f"- Eligible Acts with at least 3 usable passages: {ge3}\n"
        f"- Usable passages in eligible Acts: {n_usable}\n\n"
        "Rules: an Act counts as seen if its full title is in a training context, its short title is in a training\n"
        f"question or teacher answer, or one of its passages shares >= {args.act_max_frac:.0%} of its 8-word shingles\n"
        f"with the training contexts/answers. Usable passages share < {args.chunk_max_frac:.0%} of shingles, have >= {args.min_words}\n"
        "words and are not boilerplate sections. Details per Act: act_exposure.csv.\n")
    write_text(out / "summary.md", summary)
    print("\n" + summary)
    if ge3 < 15:
        log("WARNING: fewer than 15 eligible Acts with >= 3 usable passages. Consider --chunk-max-frac 0.4.")


if __name__ == "__main__":
    main()
