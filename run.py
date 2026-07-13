import uvicorn
from loguru import logger

def main():
    """
    Entry point to run the FastAPI application.
    By default, it runs with auto-reload enabled on port 8000.
    """
    logger.info("Starting Hybrid RAG API on http://localhost:8000")
    uvicorn.run(
        "src.api.main:app", 
        host="0.0.0.0", 
        port=8000, 
        reload=True
    )

if __name__ == "__main__":
    main()
