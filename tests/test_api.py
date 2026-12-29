from fastapi.testclient import TestClient
from src.api import app


def test_health():
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["num_chunks"] > 0


def test_query_rrf_returns_citations():
    with TestClient(app) as client:
        res = client.post(
            "/query",
            json={"query": "total net sales FY2026", "top_k": 3, "method": "rrf"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["method"] == "rrf"
        assert len(body["results"]) == 3
        for hit in body["results"]:
            assert hit["page_num"] >= 1
            assert len(hit["excerpt"]) > 0


def test_query_validation_rejects_short_input():
    with TestClient(app) as client:
        res = client.post("/query", json={"query": "hi", "top_k": 3})
        assert res.status_code == 422
