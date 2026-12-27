import json
from pathlib import Path
from retriever import HybridRetriever

EVAL_PATH = Path("data/eval/eval_questions.jsonl")


def recall_at_k(hits: list[dict], expected_pages: list[int], k: int) -> float:
    hit_pages = {h["page_num"] for h in hits[:k]}
    return 1.0 if hit_pages.intersection(expected_pages) else 0.0


def run_eval() -> None:
    questions = [
        json.loads(line)
        for line in EVAL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    retriever = HybridRetriever()

    methods = {
        "BM25-only": lambda q, k: retriever.search_bm25(q, top_k=k),
        "FAISS-only": lambda q, k: retriever.search_faiss(q, top_k=k),
        "Hybrid RRF": lambda q, k: retriever.search(q, top_k=k),
    }

    print(f"Evaluating {len(questions)} questions...\n")
    print(f"{'Method':<14} | {'Recall@3':<10} | {'Recall@5':<10}")
    print("-" * 40)

    for name, fn in methods.items():
        r3 = sum(recall_at_k(fn(q["question"], 5), q["expected_pages"], 3) for q in questions) / len(questions)
        r5 = sum(recall_at_k(fn(q["question"], 5), q["expected_pages"], 5) for q in questions) / len(questions)
        print(f"{name:<14} | {r3:<10.2%} | {r5:<10.2%}")


if __name__ == "__main__":
    run_eval()
