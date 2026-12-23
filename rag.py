"""Minimal local RAG: ingest a folder of documents, then ask questions with citations."""
import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests
from pypdf import PdfReader

OLLAMA = os.getenv("OLLAMA_HOST", "http://localhost:11434")
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("RAG_CHAT_MODEL", "llama3.2")
INDEX_DIR = Path(".rag_index")
CHUNK_SIZE = 800   # characters
OVERLAP = 150
TOP_K = 4
EXTS = {".txt", ".md", ".pdf"}


def read_pages(path: Path):
    """Yield (page_number_or_None, text) for a file."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        for i, page in enumerate(reader.pages, start=1):
            yield i, page.extract_text() or ""
    else:
        yield None, path.read_text(errors="ignore")


def chunk(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP):
    text = " ".join(text.split())
    step = size - overlap
    for start in range(0, len(text), step):
        piece = text[start:start + size].strip()
        if piece:
            yield piece


def embed(texts, batch=32):
    vectors = []
    for i in range(0, len(texts), batch):
        r = requests.post(
            f"{OLLAMA}/api/embed",
            json={"model": EMBED_MODEL, "input": texts[i:i + batch]},
            timeout=120,
        )
        r.raise_for_status()
        vectors.extend(r.json()["embeddings"])
    arr = np.array(vectors, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-10
    return arr


def ingest(folder: str):
    root = Path(folder)
    chunks, meta = [], []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in EXTS or not path.is_file():
            continue
        for page, text in read_pages(path):
            for piece in chunk(text):
                chunks.append(piece)
                meta.append({"file": str(path), "page": page, "text": piece})
    if not chunks:
        sys.exit(f"No supported files ({', '.join(sorted(EXTS))}) found in {folder}")
    print(f"Embedding {len(chunks)} chunks with {EMBED_MODEL}...")
    vectors = embed(chunks)
    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", vectors)
    (INDEX_DIR / "meta.json").write_text(json.dumps(meta))
    load_index.cache_clear()
    print(f"Indexed {len(chunks)} chunks into {INDEX_DIR}/")


@lru_cache(maxsize=1)
def load_index():
    if not (INDEX_DIR / "vectors.npy").exists():
        sys.exit("No index found. Run: python3 rag.py ingest <folder>")
    vectors = np.load(INDEX_DIR / "vectors.npy")
    meta = json.loads((INDEX_DIR / "meta.json").read_text())
    return vectors, meta


def retrieve(question: str, k: int = TOP_K):
    vectors, meta = load_index()
    q = embed([question])[0]
    scores = vectors @ q
    top = np.argsort(scores)[::-1][:k]
    return [(meta[i], float(scores[i])) for i in top]


def generate_answer(question: str, hits) -> str:
    context = "\n\n".join(
        f"[{n}] ({h['file']}{', p.' + str(h['page']) if h['page'] else ''})\n{h['text']}"
        for n, (h, _) in enumerate(hits, start=1)
    )
    prompt = (
        "Answer the question using only the context below. "
        "Cite sources like [1], [2]. If the context doesn't contain the answer, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    r = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        },
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]


def ask(question: str):
    hits = retrieve(question)
    print(generate_answer(question, hits))
    print("\nSources:")
    for n, (h, score) in enumerate(hits, start=1):
        page = f", p.{h['page']}" if h["page"] else ""
        print(f"  [{n}] {h['file']}{page}  (score {score:.2f})")


def main():
    parser = argparse.ArgumentParser(description="Local RAG over your documents")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="Index a folder")
    p_ing.add_argument("folder")
    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("question")
    args = parser.parse_args()
    ingest(args.folder) if args.cmd == "ingest" else ask(args.question)


if __name__ == "__main__":
    main()
    