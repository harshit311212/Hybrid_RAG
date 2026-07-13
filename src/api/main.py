import os
import shutil
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form, Security
from fastapi.security.api_key import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config.settings import settings
from src.indexing.chroma_store import ChromaIndexStore
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.retriever import HybridRetriever
from src.generation.pipeline import GenerationPipeline

# Global models (singletons)
retriever = None
gen_pipeline = None

app = FastAPI(title="Hybrid RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def verify_api_key(api_key: str = Security(api_key_header)):
    if settings.API_KEY and api_key != settings.API_KEY:
        raise HTTPException(status_code=403, detail="Could not validate API key")
    return api_key

@app.on_event("startup")
def startup_event():
    global retriever, gen_pipeline
    # Initialize pipelines
    settings.ensure_dirs()
    retriever = HybridRetriever.from_settings(settings)
    gen_pipeline = GenerationPipeline.from_settings(settings)

class AskRequest(BaseModel):
    query: str
    dense_only: bool = False

@app.post("/v1/ask")
def ask(request: AskRequest, api_key: str = Depends(verify_api_key)):
    try:
        retrieval_result = retriever.retrieve(request.query, dense_only=request.dense_only)
        result = gen_pipeline.generate(request.query, retrieval_result)
        return result.to_dict()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/v1/documents")
def list_documents(api_key: str = Depends(verify_api_key)):
    try:
        chroma = ChromaIndexStore(settings)
        chroma.connect()
        stats = chroma.collection_stats()
        return {"documents": stats.get("sources", []), "stats": stats}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/ingest")
def ingest(files: List[UploadFile] = File(...), api_key: str = Depends(verify_api_key)):
    saved_files = []
    try:
        for file in files:
            file_path = settings.DATA_RAW_DIR / file.filename
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            saved_files.append(file_path)
            
        pipeline = IngestionPipeline(settings=settings)
        report = pipeline.ingest_files(saved_files)
        return {"report": report.summary()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

from fastapi.staticfiles import StaticFiles
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
