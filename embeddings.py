import json
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from typing import List, Dict, Any
import logging
import numpy as np
import pandas as pd
import re
import os

# Simplified logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

class HighQualityLegalEmbedder:
    def __init__(self, model_name: str = "intfloat/multilingual-e5-small"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Device: {self.device}")

        self.model = SentenceTransformer(model_name, device=self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.instruction = "passage: "
        self.max_model_tokens = 512
        logger.info(f"Model: {model_name} | Dim: {self.model.get_sentence_embedding_dimension()}")

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _get_overlap_text(self, text: str, overlap_tokens: int) -> str:
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= overlap_tokens:
            return text
        overlap_ids = token_ids[-overlap_tokens:]
        return self.tokenizer.decode(overlap_ids, skip_special_tokens=True).strip()

    def smart_text_split(self, text: str, max_tokens: int = 450, overlap_tokens: int = 100) -> List[str]:
        effective_max = max_tokens - self.count_tokens(self.instruction)
        total_tokens = self.count_tokens(text)
        if total_tokens <= effective_max:
            return [text]

        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks, current_chunk, current_tokens = [], "", 0

        for sentence in sentences:
            sent_tokens = self.count_tokens(sentence)

            if sent_tokens > effective_max:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk, current_tokens = "", 0

                words, temp_chunk, temp_tokens = sentence.split(), "", 0
                for word in words:
                    word_tokens = self.count_tokens(word)
                    if temp_tokens + word_tokens > effective_max:
                        chunks.append(temp_chunk.strip())
                        overlap_text = self._get_overlap_text(temp_chunk, overlap_tokens)
                        temp_chunk = (overlap_text + " " + word).strip()
                        temp_tokens = self.count_tokens(temp_chunk)
                    else:
                        temp_chunk = (temp_chunk + " " + word).strip() if temp_chunk else word
                        temp_tokens += word_tokens
                if temp_chunk:
                    chunks.append(temp_chunk.strip())
                continue

            if current_tokens + sent_tokens > effective_max and current_chunk:
                chunks.append(current_chunk.strip())
                overlap_text = self._get_overlap_text(current_chunk, overlap_tokens)
                candidate = (overlap_text + " " + sentence).strip()
                current_chunk = candidate if self.count_tokens(candidate) <= effective_max else sentence
                current_tokens = self.count_tokens(current_chunk)
            else:
                current_chunk = (current_chunk + " " + sentence).strip() if current_chunk else sentence
                current_tokens += sent_tokens

        if current_chunk:
            chunks.append(current_chunk.strip())

        verified = []
        for chunk in chunks:
            if self.count_tokens(chunk) > effective_max:
                words = chunk.split()
                mid = len(words) // 2
                verified.extend([" ".join(words[:mid]).strip(), " ".join(words[mid:]).strip()])
            else:
                verified.append(chunk.strip())

        return verified

    def load_and_process_data(self, constitution_path: str, legislation_path: str) -> List[Dict[str, Any]]:
        chunks = []
        logger.info("Processing constitution data...")
        with open(constitution_path, 'r', encoding='utf-8') as f:
            constitution_data = json.load(f)

        for i, article in enumerate(constitution_data):
            text = f"{article['title']}. {article['content']}"
            text_chunks = self.smart_text_split(text)
            for j, chunk in enumerate(text_chunks):
                chunks.append({
                    "text": chunk,
                    "metadata": {
                        "source": "constitution.json",
                        "type": "constitutional_article",
                        "article_title": article['title'],
                        "article_index": i,
                        "chunk_index": j,
                        "total_chunks": len(text_chunks),
                        "token_count": self.count_tokens(chunk),
                        "char_count": len(chunk)
                    }
                })

        logger.info("Processing legislation data...")
        with open(legislation_path, 'r', encoding='utf-8') as f:
            legislation_data = json.load(f)

        for i, act in enumerate(legislation_data):
            for j, topic in enumerate(act['topics']):
                text = f"{act['act_title']}. {topic['topic']}. {topic['text']}"
                text_chunks = self.smart_text_split(text)
                for k, chunk in enumerate(text_chunks):
                    chunks.append({
                        "text": chunk,
                        "metadata": {
                            "source": "legislation.json",
                            "type": "legislation_topic",
                            "act_title": act['act_title'],
                            "act_index": i,
                            "topic": topic['topic'],
                            "topic_index": j,
                            "chunk_index": k,
                            "total_chunks": len(text_chunks),
                            "token_count": self.count_tokens(chunk),
                            "char_count": len(chunk)
                        }
                    })

        logger.info(f"Total chunks: {len(chunks)}")
        return chunks

    def generate_embeddings(self, chunks: List[Dict[str, Any]], batch_size: int = 4) -> List[Dict[str, Any]]:
        logger.info("Generating embeddings...")
        texts = [self.instruction + c["text"] for c in chunks]
        embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            with torch.no_grad():
                try:
                    emb = self.model.encode(batch, convert_to_tensor=True,
                                            device=self.device, normalize_embeddings=True,
                                            batch_size=batch_size).cpu().numpy().tolist()
                    embeddings.extend(emb)
                except Exception as e:
                    logger.error(f"Batch {i//batch_size+1} failed: {e}")
                    emb_dim = self.model.get_sentence_embedding_dimension()
                    embeddings.extend([[0.0]*emb_dim for _ in range(len(batch))])

        for i, c in enumerate(chunks):
            c["embedding"] = embeddings[i]
            c["embedding_dim"] = len(embeddings[i])
        logger.info("Embedding generation complete.")
        return chunks

    def save_as_parquet(self, chunks: List[Dict[str, Any]], output_path: str):
        data = [{
            **{
                "text": c["text"],
                "embedding": np.array(c["embedding"], dtype=np.float32),
                "embedding_dim": c["embedding_dim"]
            },
            **c["metadata"]
        } for c in chunks]
        df = pd.DataFrame(data)
        df.to_parquet(output_path, index=False, compression='snappy')
        logger.info(f"Saved {len(df)} embeddings → {output_path} ({os.path.getsize(output_path)/1e6:.2f} MB)")
        return df

    def get_stats(self, chunks: List[Dict[str, Any]]):
        token_counts = [c["metadata"]["token_count"] for c in chunks]
        logger.info(f"Chunks: {len(chunks)} | Avg tokens: {np.mean(token_counts):.1f} | Max: {max(token_counts)}")

def main():
    try:
        embedder = HighQualityLegalEmbedder()
        chunks = embedder.load_and_process_data("constitution.json", "legislation.json")
        chunks = embedder.generate_embeddings(chunks)
        embedder.get_stats(chunks)
        embedder.save_as_parquet(chunks, "legal_embeddings_mobile.parquet")
    except Exception as e:
        logger.error(f"Execution failed: {e}")
        raise

if __name__ == "__main__":
    main()
