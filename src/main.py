"""
CLI entrypoint for the Hybrid RAG ingestion pipeline.

Usage
-----
# Ingest a single file with the default strategy
python -m src.main ingest --path docs/my-doc.pdf

# Ingest a directory recursively, override strategy
python -m src.main ingest --path docs/ --strategy semantic

# Force re-run loaders (ignore document cache)
python -m src.main ingest --path docs/ --force-reindex

# Print collection statistics
python -m src.main stats

# Remove all chunks for a specific source file
python -m src.main clear --source /absolute/path/to/file.md

# Rebuild BM25 index from current ChromaDB state (e.g., after manual edits)
python -m src.main rebuild-bm25
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from loguru import logger

# Configure loguru: human-readable coloured output to stderr.
logger.remove()
logger.add(
    sys.stderr,
    format=(
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{line}</cyan> — <level>{message}</level>"
    ),
    level="INFO",
    colorize=True,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag",
        description="Hybrid RAG Pipeline — document ingestion and indexing",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── ingest ────────────────────────────────────────────────────────────────
    ingest_p = sub.add_parser("ingest", help="Ingest documents into the pipeline")
    ingest_p.add_argument(
        "--path",
        required=True,
        type=Path,
        help="Path to a file or directory to ingest",
    )
    ingest_p.add_argument(
        "--strategy",
        choices=["fixed", "recursive", "semantic"],
        default=None,
        help="Override the CHUNKING_STRATEGY setting for this run",
    )
    ingest_p.add_argument(
        "--force-reindex",
        action="store_true",
        help="Ignore the processed-document cache and re-run loaders",
    )
    ingest_p.add_argument(
        "--no-recursive",
        action="store_true",
        help="When --path is a directory, do not recurse into subdirectories",
    )

    # ── stats ─────────────────────────────────────────────────────────────────
    sub.add_parser("stats", help="Print ChromaDB collection statistics")

    # ── clear ─────────────────────────────────────────────────────────────────
    clear_p = sub.add_parser("clear", help="Remove all chunks for a specific source")
    clear_p.add_argument(
        "--source",
        required=True,
        help="Absolute path of the source file to remove",
    )

    # ── rebuild-bm25 ──────────────────────────────────────────────────────────────
    sub.add_parser(
        "rebuild-bm25",
        help="Rebuild the BM25 index from current ChromaDB contents",
    )

    # ── search ────────────────────────────────────────────────────────────────
    search_p = sub.add_parser(
        "search",
        help="Run a hybrid query against the indexed documents",
    )
    search_p.add_argument(
        "--query",
        required=True,
        help="Natural-language question to answer",
    )
    search_p.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override RERANKER_TOP_K_FINAL for this query",
    )
    search_p.add_argument(
        "--no-rerank",
        action="store_true",
        help="Skip the cross-encoder reranker (return RRF fusion order)",
    )
    search_p.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Emit results as newline-delimited JSON",
    )

    # ── ask ────────────────────────────────────────────────────────────────
    ask_p = sub.add_parser(
        "ask",
        help="Ask a question: retrieve + generate a grounded, cited answer",
    )
    ask_p.add_argument(
        "--query",
        required=True,
        help="Natural-language question",
    )
    ask_p.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip LLM-as-judge citation verification (faster)",
    )
    ask_p.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Emit the full GenerationResult as JSON",
    )
    # ── eval ───────────────────────────────────────────────────────────────
    eval_p = sub.add_parser(
        "eval",
        help="Run the evaluation suite on the current index",
    )
    eval_p.add_argument(
        "--dataset",
        default="data/eval/golden_dataset.json",
        help="Path to the golden dataset JSON",
    )

    # ── eval-chunking ──────────────────────────────────────────────────────
    eval_chunking_p = sub.add_parser(
        "eval-chunking",
        help="Run the evaluation suite across all chunking strategies",
    )
    eval_chunking_p.add_argument(
        "--dataset",
        default="data/eval/golden_dataset.json",
        help="Path to the golden dataset JSON",
    )
    eval_chunking_p.add_argument(
        "--data-dir",
        default="data/raw",
        help="Path to the raw documents directory to ingest",
    )

    return parser


def cmd_ingest(args: argparse.Namespace) -> None:
    from config.settings import settings
    from src.ingestion.pipeline import IngestionPipeline

    pipeline = IngestionPipeline(
        settings=settings,
        strategy=args.strategy,
        force_reindex=args.force_reindex,
    )

    target = args.path.resolve()

    if target.is_file():
        report = pipeline.ingest_files([target])
    elif target.is_dir():
        report = pipeline.ingest_directory(
            target,
            recursive=not args.no_recursive,
        )
    else:
        logger.error(f"Path does not exist: {target}")
        sys.exit(1)

    print(report.summary())
    sys.exit(0 if report.files_errored == 0 else 1)


def cmd_stats(args: argparse.Namespace) -> None:  # noqa: ARG001
    from config.settings import settings
    from src.indexing.chroma_store import ChromaIndexStore
    from src.indexing.bm25_store import BM25IndexStore

    chroma = ChromaIndexStore(settings)
    chroma.connect()
    stats = chroma.collection_stats()

    bm25 = BM25IndexStore(settings.BM25_INDEX_PATH)
    bm25.load()

    print("\n── ChromaDB Collection Stats ──────────────────────────")
    print(json.dumps(stats, indent=2))
    print(f"\n── BM25 Index ─────────────────────────────────────────")
    print(f"  Chunks indexed : {len(bm25)}")
    print(f"  Index file     : {settings.BM25_INDEX_PATH}")
    print(f"  Loaded         : {bm25.is_loaded()}")
    print()


def cmd_clear(args: argparse.Namespace) -> None:
    from config.settings import settings
    from src.indexing.chroma_store import ChromaIndexStore
    from src.indexing.bm25_store import BM25IndexStore
    from src.indexing.index_manager import IndexManager

    chroma = ChromaIndexStore(settings)
    chroma.connect()

    deleted = chroma.delete_by_source(args.source)
    logger.info(f"Deleted {deleted} chunk(s) for source '{args.source}'")

    if deleted > 0:
        # Rebuild BM25 to reflect the deletion.
        bm25 = BM25IndexStore(settings.BM25_INDEX_PATH)
        bm25.load()
        manager = IndexManager(chroma, bm25, settings)
        manager.rebuild_all()
        logger.info("BM25 index rebuilt.")


def cmd_rebuild_bm25(args: argparse.Namespace) -> None:  # noqa: ARG001
    from config.settings import settings
    from src.indexing.chroma_store import ChromaIndexStore
    from src.indexing.bm25_store import BM25IndexStore
    from src.indexing.index_manager import IndexManager

    chroma = ChromaIndexStore(settings)
    chroma.connect()

    bm25 = BM25IndexStore(settings.BM25_INDEX_PATH)
    manager = IndexManager(chroma, bm25, settings)
    manager.rebuild_all()
    logger.info(f"BM25 rebuilt: {len(bm25)} chunk(s) indexed.")


def cmd_search(args: argparse.Namespace) -> None:
    from config.settings import settings
    from src.retrieval.retriever import HybridRetriever

    # Allow per-query overrides without mutating the singleton.
    if args.top_k is not None:
        settings.__dict__["RERANKER_TOP_K_FINAL"] = args.top_k
    if args.no_rerank:
        settings.__dict__["RERANKER_ENABLED"] = False

    retriever = HybridRetriever.from_settings(settings)
    result = retriever.retrieve(args.query)

    if args.output_json:
        import json as _json
        for r in result.results:
            print(_json.dumps(r.to_dict(), ensure_ascii=False))
    else:
        print(result.pretty_print())

    sys.exit(0 if result.results else 2)


def cmd_ask(args: argparse.Namespace) -> None:
    import json as _json
    from config.settings import settings
    from src.generation.pipeline import GenerationPipeline
    from src.retrieval.retriever import HybridRetriever

    if args.no_verify:
        settings.__dict__["JUDGE_ENABLED"] = False

    retriever = HybridRetriever.from_settings(settings)
    retrieval_result = retriever.retrieve(args.query)

    gen_pipeline = GenerationPipeline.from_settings(settings)
    result = gen_pipeline.generate(args.query, retrieval_result)

    if args.output_json:
        print(_json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(result.pretty_print())

    sys.exit(0 if not result.is_idk else 2)


def cmd_eval(args: argparse.Namespace) -> None:
    from config.settings import settings
    from src.evaluation.runner import EvaluationRunner

    runner = EvaluationRunner(settings)
    summary = runner.run(args.dataset)
    print(summary.to_markdown())


def cmd_eval_chunking(args: argparse.Namespace) -> None:
    import json
    from pathlib import Path
    from config.settings import settings
    from src.evaluation.runner import EvaluationRunner
    from src.ingestion.pipeline import IngestionPipeline
    from src.indexing.chroma_store import ChromaIndexStore
    from src.indexing.bm25_store import BM25IndexStore
    
    strategies = ["fixed", "semantic", "recursive"]
    results = {}
    
    data_dir = Path(args.data_dir).resolve()
    
    for strategy in strategies:
        print(f"\n{'='*60}\nEvaluating Strategy: {strategy}\n{'='*60}")
        # Override strategy
        settings.__dict__["CHUNKING_STRATEGY"] = strategy
        
        # Completely drop existing data
        print(f"[{strategy}] Wiping existing indexes...")
        chroma = ChromaIndexStore(settings)
        chroma.connect()
        # Chroma wipe
        try:
            chroma.client.delete_collection(settings.CHROMA_COLLECTION_NAME)
        except Exception:
            pass
            
        # BM25 wipe
        bm25_path = Path(settings.BM25_INDEX_PATH)
        if bm25_path.exists():
            bm25_path.unlink()
            
        # Re-ingest
        print(f"[{strategy}] Ingesting documents...")
        ingest_pipeline = IngestionPipeline(settings=settings, strategy=strategy)
        ingest_pipeline.ingest_directory(data_dir)
        
        # Run eval
        print(f"[{strategy}] Running evaluation...")
        runner = EvaluationRunner(settings)
        summary = runner.run(args.dataset)
        results[strategy] = summary
        
    # Write report
    report_lines = ["# Chunking Strategy Comparison\n"]
    for strategy, summary in results.items():
        report_lines.append(summary.to_markdown(strategy_name=strategy))
        
    out_file = Path("data/eval/chunking_report.md")
    out_file.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\nShootout complete! Report written to {out_file}")

def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    dispatch = {
        "ingest": cmd_ingest,
        "stats": cmd_stats,
        "clear": cmd_clear,
        "rebuild-bm25": cmd_rebuild_bm25,
        "search": cmd_search,
        "ask": cmd_ask,
        "eval": cmd_eval,
        "eval-chunking": cmd_eval_chunking,
    }

    handler = dispatch.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    handler(args)


if __name__ == "__main__":
    main()
