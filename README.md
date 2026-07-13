# Hybrid RAG Pipeline

> **Production-grade Retrieval-Augmented Generation with Dense + Sparse Hybrid Search, LLM Generation, Evaluation, and a React Dashboard**

A complete end-to-end RAG pipeline featuring multi-format document ingestion, hybrid retrieval (ChromaDB + BM25) with cross-encoder reranking, grounded answer generation using LLMs with citation verification, an automated evaluation suite, and a modern React dashboard.

## Architecture

The system is organized into five main phases:

### Phase 1: Ingestion & Indexing
```text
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
```text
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
```text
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

### Phase 4: API & React Dashboard (New)
The architecture includes a high-performance **FastAPI** backend and a **React** frontend. The frontend provides a stunning dark-mode UI with glassmorphism to interact with the RAG pipeline easily. It provides functionalities like generating answers, visualizing source citations, inspecting confidence scores, and viewing chunk metadata.

## Quickstart

### Option A: Complete Docker Environment (Recommended)

1. **Configure Environment**
   ```bash
   cp .env.example .env
   # Add your LLM API Keys inside .env (e.g. GEMINI_API_KEY)
   ```

2. **Run Everything**
   ```bash
   docker-compose up --build -d
   ```
   This spins up ChromaDB, the FastAPI backend on port 8000, and the React frontend on port 80.
   
3. **Seed Initial Data**
   ```bash
   # Make sure Python is installed locally and dependencies are present
   pip install requests
   python scripts/seed_corpus.py docs
   ```

4. **Open Dashboard**
   Navigate to [http://localhost](http://localhost) in your browser.

### Option B: Local Python Execution

1. **Install Dependencies**
   ```bash
   python -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure Environment**
   ```bash
   cp .env.example .env
   # Configure LLM keys and optionally set CHROMA_USE_SERVER=false for ephemeral storage
   ```

3. **Start the Application**
   ```bash
   python run.py
   ```
   *Note: This will natively serve the API and the React Dashboard at [http://localhost:8000](http://localhost:8000).*

## Project Structure

```text
Hybrid_RAG/
├── config/                  # Configuration & settings management
├── src/
│   ├── api/                 # FastAPI endpoints (POST /v1/ask, etc)
│   ├── ingestion/           # Loaders, Chunkers, Deduplicator
│   ├── indexing/            # ChromaDB, BM25, and Embedders
│   ├── retrieval/           # Hybrid retriever, RRF, Cross-encoder
│   ├── generation/          # LLMs, prompts, citation parsing
│   ├── evaluation/          # Automated evaluation metrics & runner
│   └── main.py              # CLI entrypoint
├── frontend/                # Standalone CDN-based React Dashboard
├── scripts/                 # Utility scripts (seed_corpus.py)
├── tests/                   # Extensive Pytest suite (200+ tests)
├── data/                    # Generated at runtime (indexes, cache)
├── docker-compose.yml       # Orchestrates API, Frontend, and ChromaDB
├── run.py                   # Runner script for API & static files
└── requirements.txt         # Dependencies
```

## CLI Reference

While the Dashboard is the primary way to interact with the system, the `src.main` entrypoint exposes powerful tools for evaluation and administration:

### Ingestion & Indexing
- **`ingest`**: `python -m src.main ingest --path <path> [--strategy fixed|recursive|semantic]`
- **`stats`**: `python -m src.main stats`
- **`rebuild-bm25`**: `python -m src.main rebuild-bm25`

### Retrieval & Generation
- **`search`**: `python -m src.main search --query "Your query"`
- **`ask`**: `python -m src.main ask --query "Your query"`

### Evaluation
- **`eval`**: Run the evaluation suite on the current index using a golden dataset.
  `python -m src.main eval [--dataset path/to/dataset.json]`
- **`eval-chunking`**: Run the evaluation suite across all chunking strategies to compare performance.
  `python -m src.main eval-chunking [--dataset path/to/dataset.json] [--data-dir path/to/docs]`

## Running Tests

The test suite contains over 210 unit and integration tests covering the entire pipeline.
```bash
pytest tests/ -v
```
