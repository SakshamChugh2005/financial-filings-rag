# financial-filings-rag

Hybrid retrieval microservice for SEC Form 10-K filings combining sparse **BM25** (`rank-bm25`) and dense **FAISS** (`sentence-transformers/all-MiniLM-L6-v2`) with **Reciprocal Rank Fusion (RRF)**.

## Corpus & Pipeline
- **Source:** Apple Inc. FY2026 Form 10-K (123 pages, fiscal year ended Sept 26, 2026)
- **Ingestion:** `src/ingest.py` (`pymupdf`) -> 480 overlapping chunks with `chunk_id`, `doc_id`, and `page_num` citations
- **Caching:** FAISS index cached at `data/processed/faiss.index`
- **API:** FastAPI (`src/api.py`) with `/health` and `/query` + Pydantic validation

## Evaluation (10-Question Gold Set)
| Method | Recall@3 | Recall@5 |
| :--- | :---: | :---: |
| BM25-only | 90.00% | 100.00% |
| FAISS-only | 90.00% | 90.00% |
| **Hybrid RRF** | **100.00%** | **100.00%** |

## Quickstart
```bash
python src/ingest.py
python src/eval.py
uvicorn src.api:app --reload
python -m pytest -v

