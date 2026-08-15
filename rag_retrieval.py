import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False
    print("Warning: rank_bm25 not installed. Run: pip install rank-bm25")

# ── Defaults ────────────────────────────────────────────────────────────────────
TOP_K_CANDIDATES    = 10    # candidates before threshold filter
TOP_K_FINAL         = 3     # chunks returned to the model
SIM_THRESHOLD       = 0.40  # minimum cosine similarity to be a candidate
SEMANTIC_WEIGHT     = 0.60
BM25_WEIGHT         = 0.40


class ImprovedRetriever:
    """
    Mobile-optimised RAG retrieval pipeline:
      1. Similarity threshold — filters low-relevance chunks
      2. Hybrid BM25 + semantic scoring
    Cross-encoder re-ranking and multi-query expansion are omitted for
    on-device deployment (too slow on mobile CPU, require extra models).
    """

    def __init__(
        self,
        df,
        embed_model: SentenceTransformer,
        device: str = "cpu",
        top_k_candidates: int = TOP_K_CANDIDATES,
        top_k_final: int = TOP_K_FINAL,
        sim_threshold: float = SIM_THRESHOLD,
        semantic_weight: float = SEMANTIC_WEIGHT,
        bm25_weight: float = BM25_WEIGHT,
    ):
        self.df            = df
        self.embed_model   = embed_model
        self.device        = device
        self.top_k_cands   = top_k_candidates
        self.top_k_final   = top_k_final
        self.sim_threshold = sim_threshold
        self.sem_w         = semantic_weight
        self.bm25_w        = bm25_weight

        self.matrix = np.vstack(df["embedding"].values)

        if HAS_BM25:
            tokenized = [doc.lower().split() for doc in df["text"].tolist()]
            self.bm25 = BM25Okapi(tokenized)
            print(f"BM25 index built over {len(tokenized)} chunks.")
        else:
            self.bm25 = None

    # ── Scoring ─────────────────────────────────────────────────────────────────

    def _semantic_scores(self, query: str) -> np.ndarray:
        q_emb = self.embed_model.encode(
            "query: " + query, convert_to_tensor=False, normalize_embeddings=True
        )
        return cosine_similarity([q_emb], self.matrix)[0]

    def _bm25_scores(self, query: str) -> np.ndarray:
        if self.bm25 is None:
            return np.zeros(len(self.df))
        scores = self.bm25.get_scores(query.lower().split())
        max_s = scores.max()
        return scores / max_s if max_s > 0 else scores

    def _hybrid_scores(self, query: str) -> np.ndarray:
        return self.sem_w * self._semantic_scores(query) + self.bm25_w * self._bm25_scores(query)

    # ── Main retrieval ───────────────────────────────────────────────────────────

    def retrieve(self, query: str, use_query_expansion: bool = False) -> str:
        """
        Pipeline: hybrid score → threshold filter → top-K →
        return formatted context string.
        use_query_expansion is kept as a no-op parameter for API compatibility.
        """
        # 1. Hybrid scoring
        scores = self._hybrid_scores(query)

        # 2. Threshold filter — gate on original semantic similarity
        sem_scores = self._semantic_scores(query)
        top_idx = np.argsort(scores)[::-1][:self.top_k_cands]
        candidates = [i for i in top_idx if sem_scores[i] >= self.sim_threshold]

        # Fallback: if nothing passes threshold, use top-K anyway
        if not candidates:
            candidates = top_idx[:self.top_k_final].tolist()

        final_indices = candidates[:self.top_k_final]

        # 3. Build context string
        context_str = ""
        for i in final_indices:
            row = self.df.iloc[i]
            source = row.get("source", "Unknown")
            context_str += f"-- Source: {source} --\n{row['text']}\n\n"

        return context_str
