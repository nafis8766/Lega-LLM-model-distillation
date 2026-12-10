"""Dense, BM25 and hybrid retrieval over the 36,029-passage e5-large index.

The hybrid mode reproduces rag_retrieval.py (ImprovedRetriever) exactly:
score = 0.6 * cosine + 0.4 * (BM25 / max BM25), take the top 10, keep those
with cosine >= 0.40 (if none, fall back to the top 3), return the top 3.
Dense mode applies the same threshold rule to the cosine ranking.
BM25 mode has no threshold.
"""
import math

from . import config as C
from .common import log


def _meta_value(v):
    """pandas gives NaN for missing ints (constitution rows); turn it into None/int."""
    if v is None:
        return None
    try:
        if isinstance(v, float) and math.isnan(v):
            return None
        return int(v)
    except (TypeError, ValueError):
        return None


class Retriever:
    def __init__(self, device=None, parquet=C.INDEX_PARQUET, embed_model=C.EMBED_MODEL,
                 with_bm25=True, with_embedder=True):
        import numpy as np
        import pandas as pd

        log(f"Loading passage index {parquet} ...")
        df = pd.read_parquet(parquet)
        self.df = df
        self.n = len(df)
        mat = np.vstack([np.asarray(x, dtype=np.float32) for x in df["embedding"].values])
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = mat / norms            # cosine = matrix @ normalised query
        self.texts = df["text"].astype(str).tolist()
        self.sources = df["source"].astype(str).tolist() if "source" in df.columns else ["Unknown"] * self.n
        self.act_index = [_meta_value(v) for v in df["act_index"].tolist()]
        self.topic_index = [_meta_value(v) for v in df["topic_index"].tolist()]
        self.act_title = [("" if (t is None or (isinstance(t, float) and math.isnan(t))) else str(t))
                          for t in df["act_title"].tolist()]
        self.topic = [("" if (t is None or (isinstance(t, float) and math.isnan(t))) else str(t))
                      for t in df["topic"].tolist()]
        log(f"  {self.n} passages, embedding dim {self.matrix.shape[1]}")

        self.bm25 = None
        if with_bm25:
            from rank_bm25 import BM25Okapi
            log("Building BM25 index (lower().split() tokens, as in rag_retrieval.py) ...")
            self.bm25 = BM25Okapi([t.lower().split() for t in self.texts])

        self.embedder = None
        if with_embedder:
            from sentence_transformers import SentenceTransformer
            if device is None:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            log(f"Loading {embed_model} on {device} ...")
            self.embedder = SentenceTransformer(embed_model, device=device)

    # ------------------------------------------------------------ scoring
    def encode_queries(self, questions, batch_size=32):
        return self.embedder.encode(["query: " + q for q in questions], batch_size=batch_size,
                                    normalize_embeddings=True, convert_to_numpy=True,
                                    show_progress_bar=False)

    def scores(self, question, q_emb):
        import numpy as np
        sem = self.matrix @ np.asarray(q_emb, dtype=np.float32)
        raw = self.bm25.get_scores(question.lower().split())
        raw = np.asarray(raw, dtype=np.float64)
        mx = raw.max() if len(raw) else 0.0
        bm25n = raw / mx if mx > 0 else raw
        return sem, raw, bm25n

    def search_all(self, question, q_emb, thr=C.SIM_THRESHOLD):
        """Return {mode: result} for dense, bm25 and hybrid."""
        import numpy as np
        sem, raw, bm25n = self.scores(question, q_emb)
        hyb = C.SEMANTIC_WEIGHT * sem + C.BM25_WEIGHT * bm25n
        out = {}
        for mode, score, use_thr in (("dense", sem, True), ("bm25", raw, False), ("hybrid", hyb, True)):
            order = np.argsort(-score, kind="stable")[:C.TOP_K_CANDIDATES]
            ranked = [int(i) for i in order]
            if use_thr:
                cands = [i for i in ranked if sem[i] >= thr]
                fallback = not cands
                if fallback:
                    cands = ranked[:C.TOP_K_FINAL]
            else:
                cands, fallback = list(ranked), False
            final = cands[:C.TOP_K_FINAL]
            out[mode] = {
                "ranked_ids": ranked,
                "ranked_scores": [float(score[i]) for i in ranked],
                "ranked_sem": [float(sem[i]) for i in ranked],
                "ranked_bm25n": [float(bm25n[i]) for i in ranked],
                "ranked_meta": [[self.act_index[i], self.topic_index[i]] for i in ranked],
                "candidate_ids": cands,
                "threshold_removed": sum(1 for i in ranked if sem[i] < thr) if use_thr else 0,
                "threshold_fallback": fallback,
                "final_ids": final,
                "context": self.context_str(final),
            }
        return out

    def context_str(self, ids):
        s = ""
        for i in ids:
            s += f"-- Source: {self.sources[i]} --\n{self.texts[i]}\n\n"
        return s
