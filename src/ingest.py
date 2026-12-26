import json
import re
from pathlib import Path
import fitz  # pymupdf

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/chunks.jsonl")

CHUNK_SIZE = 1200      # characters (~200-250 words)
CHUNK_OVERLAP = 200    # characters


def clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if len(text) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if len(chunk) > 80:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def ingest_pdfs() -> None:
    pdf_files = sorted(RAW_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {RAW_DIR.resolve()}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    total_chunks = 0

    with OUT_PATH.open("w", encoding="utf-8") as out_f:
        for pdf_path in pdf_files:
            doc_id = pdf_path.stem
            doc = fitz.open(pdf_path)

            for page_idx, page in enumerate(doc):
                raw = clean_text(page.get_text("text"))
                if len(raw) < 100:
                    continue

                for chunk_idx, chunk in enumerate(chunk_text(raw)):
                    record = {
                        "chunk_id": f"{doc_id}_p{page_idx + 1}_c{chunk_idx}",
                        "doc_id": doc_id,
                        "page_num": page_idx + 1,
                        "text": chunk,
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total_chunks += 1

            doc.close()

    print(f"Done: wrote {total_chunks} chunks from {len(pdf_files)} PDF(s) to {OUT_PATH}")


if __name__ == "__main__":
    ingest_pdfs()
