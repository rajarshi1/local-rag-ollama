"""Minimal local RAG: ingest a folder of documents, then ask questions with citations."""
import argparse
import math
import sqlite3
import os
import sys
from contextlib import closing
from pathlib import Path

import sqlite_vec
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
    if len(vectors) != len(texts):
        raise ValueError("Ollama returned an unexpected number of embeddings")
    return vectors


def connect_index():
    db = sqlite3.connect(INDEX_DIR / "index.sqlite3")
    try:
        db.enable_load_extension(True)
        try:
            sqlite_vec.load(db)
        finally:
            db.enable_load_extension(False)
    except Exception:
        db.close()
        raise
    return db


def encode(vector, dimensions):
    if len(vector) != dimensions:
        sys.exit("Embedding dimensions changed. Run: python3 rag.py ingest <folder>")
    if not vector or not any(vector) or not all(map(math.isfinite, vector)):
        raise ValueError("Expected a finite, nonzero embedding")
    return sqlite_vec.serialize_float32(vector)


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
    dimensions = len(vectors[0])
    vectors = [encode(v, dimensions) for v in vectors]
    with closing(connect_index()) as db, db:
        # Replace metadata and chunks together, including on re-ingest.
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS config (model TEXT, dimensions INTEGER)")
        db.execute("""CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY, file TEXT NOT NULL, page INTEGER,
            text TEXT NOT NULL, embedding BLOB NOT NULL
        )""")
        db.execute("DELETE FROM config")
        db.execute("DELETE FROM chunks")
        db.execute("INSERT INTO config VALUES (?, ?)", (EMBED_MODEL, dimensions))
        db.executemany(
            "INSERT INTO chunks (file, page, text, embedding) VALUES (?, ?, ?, ?)",
            ((m["file"], m["page"], m["text"], v)
             for m, v in zip(meta, vectors)),
        )
    print(f"Indexed {len(chunks)} chunks into {INDEX_DIR}/index.sqlite3")


def retrieve(question: str, k: int = TOP_K):
    if k <= 0:
        return []
    if not (INDEX_DIR / "index.sqlite3").is_file():
        sys.exit("No SQLite index found. Run: python3 rag.py ingest <folder>")
    query = embed([question])[0]
    with closing(connect_index()) as db:
        db.execute("BEGIN")
        model, dimensions = db.execute("SELECT model, dimensions FROM config").fetchone()
        if model != EMBED_MODEL:
            sys.exit(f"Index uses {model}. Set RAG_EMBED_MODEL={model} or re-run ingest.")
        rows = db.execute("""
            SELECT file, page, text, 1.0 - vec_distance_cosine(embedding, ?) AS score
            FROM chunks ORDER BY score DESC, id LIMIT ?
        """, (encode(query, dimensions), k))
        return [({"file": file, "page": page, "text": text}, score)
                for file, page, text, score in rows]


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
