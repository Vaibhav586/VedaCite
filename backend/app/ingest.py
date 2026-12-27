import json
import re
from pathlib import Path
import pymupdf as fitz  # PyMuPDF
import chromadb
from sentence_transformers import SentenceTransformer

RAW_DIR = Path("data/raw_pdfs")
OUT_JSON = Path("data/processed/chunks.json")
CHROMA_DIR = "data/chroma_db"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, max_words: int = 250, overlap: int = 40):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + max_words
        chunks.append(" ".join(words[start:end]))
        start += max_words - overlap
    return chunks


def run_ingestion():
    if not RAW_DIR.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Created {RAW_DIR}. Drop your clinical PDFs there and re-run.")
        return

    pdf_files = sorted(RAW_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {RAW_DIR}. Add at least one PDF and re-run.")
        return

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    embedder = SentenceTransformer(EMBED_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Reset collection cleanly during iteration
    try:
        client.delete_collection("clinical_guidelines")
    except Exception:
        pass
    collection = client.create_collection(name="clinical_guidelines")

    all_chunks = []
    chunk_counter = 0

    for pdf_path in pdf_files:
        doc = fitz.open(pdf_path)
        for page_idx, page in enumerate(doc):
            raw_text = clean_text(page.get_text("text"))
            if len(raw_text) < 60:
                continue  # skip blank or cover pages

            for part in chunk_text(raw_text):
                chunk_id = f"{pdf_path.stem}_p{page_idx + 1}_c{chunk_counter}"
                record = {
                    "id": chunk_id,
                    "source": pdf_path.name,
                    "page": page_idx + 1,
                    "text": part,
                }
                all_chunks.append(record)
                chunk_counter += 1

    # Save JSON for BM25 keyword search
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    # Embed & upsert into ChromaDB
    texts = [c["text"] for c in all_chunks]
    embeddings = embedder.encode(texts, show_progress_bar=True).tolist()
    collection.add(
        ids=[c["id"] for c in all_chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[{"source": c["source"], "page": c["page"]} for c in all_chunks],
    )
    print(f"Done! Indexed {len(all_chunks)} chunks from {len(pdf_files)} PDFs.")


if __name__ == "__main__":
    run_ingestion()