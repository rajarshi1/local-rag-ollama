# local-rag

A minimal, fully local RAG over your own documents (.txt, .md, .pdf).
Embeddings and answers come from Ollama; vectors live in a NumPy file. Answers cite their sources.

## Setup

    ollama pull nomic-embed-text
    ollama pull llama3.2
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Usage

    python rag.py ingest ~/Documents/notes
    python rag.py ask "What did we decide about the invoice format?"

## How it works

1. Documents are split into overlapping ~800-character chunks.
2. Each chunk is embedded with `nomic-embed-text` and stored in `.rag_index/`.
3. A question is embedded, the top 4 chunks are found by cosine similarity,
   and `llama3.2` answers using only those chunks, with citations.

## Ideas for next steps

- Swap NumPy for SQLite/pgvector
- Incremental re-indexing by file hash
- A small eval set (question, expected source) to measure retrieval hit rate
- Wrap it in a NestJS or FastAPI endpoint
