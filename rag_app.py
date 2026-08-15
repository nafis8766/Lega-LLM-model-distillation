import os
import torch
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from langchain_community.llms import Ollama
from rag_retrieval import ImprovedRetriever

# ==========================================
# CONFIGURATION
# ==========================================
PARQUET_FILE     = "legal_embeddings_mobile.parquet"
EMBEDDING_MODEL  = "intfloat/multilingual-e5-small"
OLLAMA_MODEL     = "gemma2:27b"
USE_QUERY_EXPANSION = False


def load_data():
    if not os.path.exists(PARQUET_FILE):
        print(f"Error: {PARQUET_FILE} not found. Run embeddings.py first.")
        return None
    df = pd.read_parquet(PARQUET_FILE)
    df["embedding"] = df["embedding"].apply(lambda x: np.array(x, dtype=np.float32))
    return df


def main():
    df = load_data()
    if df is None:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading embedding model ({EMBEDDING_MODEL})...")
    embed_model = SentenceTransformer(EMBEDDING_MODEL, device=device)

    retriever = ImprovedRetriever(df, embed_model, device=device)

    print(f"Connecting to Ollama ({OLLAMA_MODEL})...")
    try:
        llm = Ollama(model=OLLAMA_MODEL)
    except Exception as e:
        print(f"Error connecting to Ollama: {e}")
        return

    print("\n" + "=" * 40)
    print("   BANGLADESH LEGAL AI ASSISTANT")
    print("=" * 40 + "\n")

    while True:
        user_input = input("\nAsk a question (or type 'exit'): ")
        if user_input.lower() in ["exit", "quit"]:
            break

        print("  Retrieving relevant legal context...")
        context = retriever.retrieve(user_input, use_query_expansion=USE_QUERY_EXPANSION)

        print("  Generating answer...")
        prompt = (
            "You are an expert legal assistant for Bangladesh Law. "
            "Use ONLY the provided Context to answer the Question. "
            "Cite the Section number if available. "
            "If the context does not cover the question, say so clearly.\n\n"
            f"CONTEXT:\n{context}\n\nQUESTION:\n{user_input}"
        )

        try:
            response = llm.invoke(prompt)
            print("\nANSWER:")
            print(response)
        except Exception as e:
            print(f"Error: {e}")

        print("-" * 50)


if __name__ == "__main__":
    main()
