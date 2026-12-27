import json
import re
from pathlib import Path
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path("data/processed/chunks.jsonl")
INDEX_PATH = Path("data/processed/faiss.index")
EMBED_MODEL = "all-MiniLM-L6-v2"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRetriever:
    def __init__(
        self,
        chunks_path: Path = CHUNKS_PATH,
        index_path: Path = INDEX_PATH,
        model_name: str = EMBED_MODEL,
    ):
        self.chunks = [
            json.loads(line)
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        texts = [c["text"] for c in self.chunks]

        # 1. Sparse BM25 index (fast in-memory build)
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

        # 2. Dense FAISS index (load from cache if present, else build & save)
        self.model = SentenceTransformer(model_name)
        if index_path.exists():
            self.index = faiss.read_index(str(index_path))
        else:
            embeddings = self.model.encode(
                texts, normalize_embeddings=True, show_progress_bar=True
            )
            self.index = faiss.IndexFlatIP(embeddings.shape[1])
            self.index.add(np.asarray(embeddings, dtype=np.float32))
            index_path.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.index, str(index_path))

    def search_bm25(self, query: str, top_k: int = 5) -> list[dict]:
        scores = self.bm25.get_scores(tokenize(query))
        top_idx = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_idx:
            item = dict(self.chunks[int(idx)])
            item["score"] = round(float(scores[int(idx)]), 4)
            results.append(item)
        return results

    def search_faiss(self, query: str, top_k: int = 5) -> list[dict]:
        q_emb = self.model.encode([query], normalize_embeddings=True)
        scores, indices = self.index.search(np.asarray(q_emb, dtype=np.float32), top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            item = dict(self.chunks[int(idx)])
            item["score"] = round(float(score), 4)
            results.append(item)
        return results

    def search(
        self, query: str, top_k: int = 5, candidates: int = 20, rrf_k: int = 60
    ) -> list[dict]:
        bm25_scores = self.bm25.get_scores(tokenize(query))
        bm25_top = np.argsort(bm25_scores)[::-1][:candidates]

        q_emb = self.model.encode([query], normalize_embeddings=True)
        _, faiss_top = self.index.search(np.asarray(q_emb, dtype=np.float32), candidates)
        faiss_top = faiss_top[0]

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_top):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(faiss_top):
            if idx == -1:
                continue
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for idx, score in ranked:
            item = dict(self.chunks[idx])
            item["rrf_score"] = round(score, 5)
            results.append(item)
        return results


if __name__ == "__main__":
    retriever = HybridRetriever()
    query = "What were total net sales and R&D expenses in FY2026?"
    print(f"\nQuery: {query}\n")
    for rank, hit in enumerate(retriever.search(query, top_k=3), 1):
        print(f"#{rank} | {hit['chunk_id']} (p.{hit['page_num']}) | rrf={hit['rrf_score']}")
        print(hit["text"][:250].replace("\n", " "), "...\n")
