import json
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


class HybridRetriever:
    def __init__(self, json_path="data/processed/chunks.json", chroma_dir="data/chroma_db"):
        with open(json_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        self.chunk_map = {c["id"]: c for c in self.chunks}

        # Sparse BM25 index
        tokenized = [c["text"].lower().split() for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized)

        # Dense Vector index
        self.embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
        self.client = chromadb.PersistentClient(path=chroma_dir)
        self.collection = self.client.get_collection("clinical_guidelines")

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid"):
        scores = {}
        k_rrf = 60

        # 1. BM25
        if mode in ("bm25", "hybrid"):
            bm25_scores = self.bm25.get_scores(query.lower().split())
            ranked_bm25 = sorted(
                range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
            )[:20]
            for rank, idx in enumerate(ranked_bm25):
                cid = self.chunks[idx]["id"]
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (k_rrf + rank + 1)

        # 2. Vector Search
        if mode in ("vector", "hybrid"):
            q_emb = self.embedder.encode([query]).tolist()
            res = self.collection.query(query_embeddings=q_emb, n_results=20)
            for rank, cid in enumerate(res["ids"][0]):
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (k_rrf + rank + 1)

        top_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]
        return [{**self.chunk_map[cid], "rrf_score": round(scores[cid], 4)} for cid in top_ids]