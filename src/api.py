from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.retriever import HybridRetriever

retriever: HybridRetriever | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever
    retriever = HybridRetriever()
    yield
    retriever = None


app = FastAPI(
    title="financial-filings-rag API",
    version="0.1.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)
    method: Literal["rrf", "bm25", "faiss"] = "rrf"


class CitationHit(BaseModel):
    chunk_id: str
    doc_id: str
    page_num: int
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    query: str
    method: str
    results: list[CitationHit]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "index_loaded": retriever is not None,
        "num_chunks": len(retriever.chunks) if retriever else 0,
    }


@app.post("/query", response_model=QueryResponse)
def query_filings(req: QueryRequest):
    assert retriever is not None
    if req.method == "bm25":
        raw_hits = retriever.search_bm25(req.query, top_k=req.top_k)
        score_key = "score"
    elif req.method == "faiss":
        raw_hits = retriever.search_faiss(req.query, top_k=req.top_k)
        score_key = "score"
    else:
        raw_hits = retriever.search(req.query, top_k=req.top_k)
        score_key = "rrf_score"

    hits = [
        CitationHit(
            chunk_id=h["chunk_id"],
            doc_id=h["doc_id"],
            page_num=h["page_num"],
            score=float(h[score_key]),
            excerpt=h["text"][:350].replace("\n", " ").strip(),
        )
        for h in raw_hits
    ]
    return QueryResponse(query=req.query, method=req.method, results=hits)
