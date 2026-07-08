# Hybrid RAG Pipeline

> **Production-grade Retrieval-Augmented Generation with Dense + Sparse Hybrid Search, LLM Generation, and Evaluation**

A complete end-to-end RAG pipeline featuring multi-format document ingestion, hybrid retrieval (ChromaDB + BM25) with cross-encoder reranking, grounded answer generation using LLMs with citation verification, and an automated evaluation suite.

## Architecture

The system is organized into four main phases:

### Phase 1: Ingestion & Indexing
```
Documents (MD / TXT / HTML / PDF)
        │
  ┌─────▼───────┐     raw/processed sidecars
  │  Loaders    │ ──────────────────────────► data/
  └─────┬───────┘
  ┌─────▼───────┐   fixed | recursive | semantic
  │  Chunkers   │
  └─────┬───────┘
  ┌─────▼────────┐
  │  BGEEmbed    │  BGE-M3 (BAAI/bge-m3)
  └─────┬────────┘
  ┌─────▼──────────┐
  │  Deduplicator  │  cosine sim > 0.95 → skip
  └─────┬──────────┘
  ┌─────▼────────────────────────────────────┐
  │             IndexManager                 │
  │  1. ChromaDB upsert (dense)              │
  │  2. BM25 rebuild + persist (sparse)      │
  └──────────────────────────────────────────┘
```

### Phase 2: Hybrid Retrieval
```
Query
  │
BGE-M3 embed (query)
  │
  ├─── ChromaDB dense search ──► top-10 by cosine similarity
  │
  └─── BM25 sparse search ──────► top-10 by BM25 score
            │                              │
            └─────── Weighted RRF ─────────┘
                    (0.7 dense / 0.3 sparse)
                         │
                      top-20 fused candidates
                         │
                  BGE-Reranker-v2-M3
                  cross-encoder scoring
                         │
                      top-5 final results
```

### Phase 3: Generation & Verification
```
top-5 results + Query
  │
  ▼
Prompt Builder ──► System + Context + Query
  │
  ▼
LLM Client (e.g. Gemini, OpenAI) ──► Initial Answer (with [id] citations)
  │
  ▼
Citation Parser ──► Extracts citations
  │
  ▼
LLM Judge (Verify) ──► Re-evaluates answer against cited chunks for grounding
  │
  ▼
Final Generation Result (Answer, Confidence Score, Provenance)
```

## Quickstart

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```
Edit `.env` to add your API keys (e.g., `GEMINI_API_KEY`, `OPENAI_API_KEY`).

### 3. Start ChromaDB

```bash
docker compose up -d chromadb
```

Or run without Docker (in-process ephemeral mode — data is lost on exit):
```bash
# Set CHROMA_USE_SERVER=false in .env
```

### 4. Ingest documents

```bash
# Ingest a directory (recursive, default strategy)
python -m src.main ingest --path docs/

# Ingest with semantic chunking
python -m src.main ingest --path docs/ --strategy semantic

# Force re-ingest (ignore cache)
python -m src.main ingest --path docs/ --force-reindex
```

### 5. Ask a question!

```bash
python -m src.main ask --query "How does the ingestion pipeline work?"
```

## Project Structure

```
Hybrid_RAG/
├── config/
│   └── settings.py          # Pydantic settings (reads .env)
├── src/
│   ├── ingestion/           # Loaders, Chunkers, Deduplicator, Storage
│   ├── indexing/            # Embedder, ChromaDB (Dense), BM25 (Sparse)
│   ├── retrieval/           # Retriever, Fusion (RRF), Cross-Encoder Reranker
│   ├── generation/          # LLM Client, Prompts, Citation Parsing, Scoring
│   ├── evaluation/          # Metrics, Runner for automated evaluation
│   └── main.py              # Central CLI entrypoint
├── tests/
│   ├── fixtures/            # Sample documents (md, txt, html, pdf)
│   └── ...                  # Unit test suite
├── data/                    # Generated at runtime
│   ├── raw/                 # Raw document copies
│   ├── processed/           # Processed & chunked sidecars
│   ├── indexes/             # BM25 sparse index persistence
│   └── eval/                # Golden datasets and eval reports
├── docker-compose.yml       # ChromaDB service
├── Dockerfile               # Containerized environment
├── requirements.txt         # Python dependencies
└── .env.example             # Template environment variables
```

## CLI Reference

The `src.main` entrypoint exposes the following commands:

### Ingestion & Indexing
- **`ingest`**: Ingest documents into the pipeline.
  `python -m src.main ingest --path <path> [--strategy fixed|recursive|semantic] [--force-reindex] [--no-recursive]`
- **`stats`**: Print ChromaDB collection and BM25 index statistics.
  `python -m src.main stats`
- **`clear`**: Remove all chunks for a specific source file.
  `python -m src.main clear --source <absolute-path>`
- **`rebuild-bm25`**: Rebuild the BM25 index from current ChromaDB contents.
  `python -m src.main rebuild-bm25`

### Retrieval & Generation
- **`search`**: Run a hybrid query and return retrieved chunks (Phase 2).
  `python -m src.main search --query "Your query" [--top-k N] [--no-rerank] [--json]`
- **`ask`**: Run the full pipeline to retrieve and generate a cited answer (Phase 3).
  `python -m src.main ask --query "Your query" [--no-verify] [--json]`

### Evaluation
- **`eval`**: Run the evaluation suite on the current index using a golden dataset.
  `python -m src.main eval [--dataset path/to/dataset.json]`
- **`eval-chunking`**: Run the evaluation suite across all chunking strategies (fixed, semantic, recursive) to compare performance.
  `python -m src.main eval-chunking [--dataset path/to/dataset.json] [--data-dir path/to/docs]`

## Chunking Strategies

| Strategy | Description | Use When |
|---|---|---|
| `fixed` | Character-count windows with overlap | Baseline; fast; format-agnostic |
| `recursive` | Separator hierarchy (headings → paragraphs → sentences) | Default; best for structured docs |
| `semantic` | Embedding-similarity boundary detection | High-quality; expensive; topic-diverse docs |

## Key Environment Variables

See [`.env.example`](.env.example) for the full list with descriptions.

| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Embedding model identifier |
| `CHUNKING_STRATEGY` | `recursive` | `fixed` \| `recursive` \| `semantic` |
| `CHUNK_SIZE` | `512` | Target chunk size in characters |
| `CHROMA_USE_SERVER` | `true` | `false` for dev without Docker |
| `RETRIEVAL_TOP_K_DENSE` | `10` | Dense candidates from ChromaDB |
| `RETRIEVAL_TOP_K_SPARSE` | `10` | Sparse candidates from BM25 |
| `RRF_K_CONSTANT` | `60` | RRF damping factor |
| `RERANKER_ENABLED` | `true` | Enable cross-encoder reranking |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder model |
| `LLM_PROVIDER` | `gemini` | `gemini` \| `openai` |
| `GEMINI_API_KEY` | - | API key for Gemini LLM |
| `JUDGE_ENABLED` | `true` | Enable LLM-as-judge citation verification |

## Running Tests

```bash
pytest tests/ -v
```
