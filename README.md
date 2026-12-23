# local-rag

A minimal, fully local RAG over your own documents (.txt, .md, .pdf).
Embeddings and answers come from Ollama; vectors live in a NumPy file. Answers cite their sources.

## Setup

    ollama pull nomic-embed-text
    ollama pull llama3.2
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Usage

    python3 rag.py ingest docs
    python3 rag.py ask "How long do clients have to pay?"

Switch models without editing code (re-run `ingest` if you change the embedding model):

    RAG_CHAT_MODEL=qwen3.5:9b python3 rag.py ask "What is the invoice number format?"
    RAG_EMBED_MODEL=mxbai-embed-large python3 rag.py ingest docs

## How it works

1. Documents are split into overlapping ~800-character chunks.
2. Each chunk is embedded and stored in `.rag_index/`.
3. A question is embedded, the top 4 chunks are found by cosine similarity,
   and the chat model answers using only those chunks, with citations.

## Evaluation

`evals.json` holds questions with the file (and page) that should be retrieved,
plus optional keywords the answer should contain.

    python3 eval.py             # retrieval only: top-1, pass@k, MRR
    python3 eval.py --answers   # also generate answers and check keywords
    python3 eval.py --k 2       # stricter retrieval check

Metrics:

- **Top-1 accuracy**: the best-ranked chunk comes from an expected source.
- **Pass@k**: all expected sources appear in the top k chunks.
- **MRR**: mean of 1/rank of the first correct chunk.

Results on the sample `docs/` folder (fill in after running):

| Chat model | Embed model | Top-1 | Pass@4 | MRR | Answer checks |
|------------|-------------|-------|--------|-----|---------------|
| llama3.2   | nomic-embed-text | | | | |
| qwen3.5:9b | nomic-embed-text | | | | |

## Ideas for next steps

- Swap NumPy for SQLite/pgvector
- Incremental re-indexing by file hash
- Paragraph- or heading-aware chunking, compared against the current one using the eval set
- Wrap it in a NestJS or FastAPI endpoint
