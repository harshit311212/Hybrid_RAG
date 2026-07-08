# Hybrid RAG Pipeline — Phase 1

> **Production-grade Retrieval-Augmented Generation with Dense + Sparse Hybrid Search**

## Architecture

```
Documents (MD / TXT / HTML / PDF)
        │
        ▼
  ┌─────────────┐     raw/processed sidecars
  │  Loaders    │ ──────────────────────────► data/
  └──────┬──────┘
         │  list[RawDocument]
         ▼
  ┌─────────────┐   fixed | recursive | semantic
  │  Chunkers   │
  └──────┬──────┘
         │  list[Chunk]
         ▼
  ┌──────────────┐
  │  BGEEmbed    │  BGE-M3 (BAAI/bge-m3)
  └──────┬───────┘
         │  np.ndarray  (N, 768)
         ▼
  ┌────────────────┐
  │  Deduplicator  │  cosine sim > 0.95 → skip
  └──────┬─────────┘
         │  filtered chunks + embeddings
         ▼
  ┌──────────────────────────────────────────┐
  │             IndexManager                 │
  │  1. ChromaDB upsert (dense)              │
  │  2. BM25 rebuild + persist (sparse)      │
  └──────────────────────────────────────────┘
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
# Ingest a directory (recursive, default recursive strategy)
python -m src.main ingest --path docs/

# Ingest with semantic chunking
python -m src.main ingest --path docs/ --strategy semantic

# Force re-ingest (ignore cache)
python -m src.main ingest --path docs/ --force-reindex
```

### 5. Check status

```bash
python -m src.main stats
```

### 6. Run tests

```bash
pytest tests/ -v
```

## Project Structure

```
Hybrid_RAG/
├── config/
│   └── settings.py          # Pydantic settings (reads .env)
├── src/
│   ├── ingestion/
│   │   ├── loaders/         # MD / TXT / HTML / PDF loaders + factory
│   │   ├── chunkers/        # fixed / recursive / semantic + factory
│   │   ├── deduplicator.py  # cosine-sim near-duplicate filter
│   │   ├── storage.py       # raw + processed document persistence
│   │   └── pipeline.py      # end-to-end orchestrator
│   ├── indexing/
│   │   ├── embedder.py      # BGE-M3 FlagEmbedding wrapper
│   │   ├── chroma_store.py  # ChromaDB dense index
│   │   ├── bm25_store.py    # BM25 sparse index (rank_bm25)
│   │   └── index_manager.py # atomic dual-index sync
│   └── main.py              # CLI: ingest | stats | clear | rebuild-bm25
├── tests/
│   ├── fixtures/            # sample.md, sample.txt, sample.html, sample.pdf
│   ├── conftest.py          # mock_settings, mock_embedder, ephemeral_chroma
│   ├── test_loaders.py
│   ├── test_chunkers.py
│   ├── test_deduplicator.py
│   └── test_pipeline.py
├── data/                    # Created at runtime (gitignored)
│   ├── raw/
│   ├── processed/
│   └── indexes/
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── .env.example
```

## Chunking Strategies

| Strategy | Description | Use When |
|---|---|---|
| `fixed` | Character-count windows with overlap | Baseline; fast; format-agnostic |
| `recursive` | Separator hierarchy (headings → paragraphs → sentences) | Default; best for structured docs |
| `semantic` | Embedding-similarity boundary detection | High-quality; expensive; topic-diverse docs |

## CLI Reference

```
python -m src.main ingest --path <path> [--strategy fixed|recursive|semantic] [--force-reindex] [--no-recursive]
python -m src.main stats
python -m src.main clear --source <absolute-path>
python -m src.main rebuild-bm25
```

## Environment Variables

See [`.env.example`](.env.example) for the full list with descriptions.

Key variables:

| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Embedding model identifier |
| `CHUNKING_STRATEGY` | `recursive` | `fixed` \| `recursive` \| `semantic` |
| `CHUNK_SIZE` | `512` | Target chunk size in characters |
| `CHUNK_OVERLAP` | `64` | Overlap between adjacent chunks |
| `DEDUP_THRESHOLD` | `0.95` | Cosine similarity threshold for dedup |
| `CHROMA_USE_SERVER` | `true` | `false` for dev without Docker |
| `RETRIEVAL_TOP_K_DENSE` | `10` | Dense candidates from ChromaDB |
| `RETRIEVAL_TOP_K_SPARSE` | `10` | Sparse candidates from BM25 |
| `RRF_K_CONSTANT` | `60` | RRF damping factor |
| `FUSION_WEIGHT_DENSE` | `0.7` | Dense ranking weight in RRF |
| `FUSION_WEIGHT_SPARSE` | `0.3` | Sparse ranking weight in RRF |
| `RRF_CANDIDATE_LIMIT` | `20` | Max candidates sent to reranker |
| `RERANKER_ENABLED` | `true` | Enable cross-encoder reranking |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder model |
| `RERANKER_TOP_K_FINAL` | `5` | Final results after reranking |

## Phase 2 — Hybrid Retrieval

```
Query
  │
  ▼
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
                    (with full provenance)
```

### Search CLI

```bash
# Basic search
python -m src.main search --query "How do I configure environment variables?"

# Custom top-k
python -m src.main search --query "PostgreSQL migrations" --top-k 10

# Skip reranker (faster, lower precision)
python -m src.main search --query "Docker health check" --no-rerank

# Machine-readable JSON output (one result per line)
python -m src.main search --query "Redis caching" --json
```
