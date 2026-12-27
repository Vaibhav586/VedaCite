import json
import os
import re
from typing import List, Dict
from rank_bm25 import BM25Okapi


class HybridRetriever:
    def __init__(self, chunks_path: str = None):
        # Resolve chunks.json relative to this file so it works on Vercel (/var/task/...)
        if chunks_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            candidates = [
                os.path.join(base_dir, "chunks.json"),
                os.path.join(base_dir, "data", "chunks.json"),
                os.path.join(os.path.dirname(base_dir), "chunks.json"),
            ]
            chunks_path = next((p for p in candidates if os.path.exists(p)), candidates[0])

        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks: List[Dict] = json.load(f)

        tokenized_corpus = [self._tokenize(c.get("text", "")) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def search(self, query: str, top_k: int = 3, mode: str = "hybrid") -> List[Dict]:
        if not self.bm25 or not self.chunks:
            return []

        tokens = self._tokenize(query)
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]

        results = []
        for rank, (idx, score) in enumerate(ranked):
            chunk = self.chunks[idx]
            results.append({
                "id": str(chunk.get("id", idx)),
                "source": chunk.get("source", "ICMR Guideline"),
                "page": chunk.get("page", 1),
                "text": chunk.get("text", ""),
                "rrf_score": round(float(1.0 / (60 + rank + 1)), 4),
            })
        return results
