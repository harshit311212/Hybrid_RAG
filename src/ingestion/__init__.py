"""
Ingestion sub-package.

Responsible for:
- Loading raw documents (multi-format)
- Chunking loaded documents (three strategies)
- Deduplication before insertion
- Persisting raw + processed documents to disk
- Orchestrating the full ingestion pipeline
"""
