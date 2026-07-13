import requests
import sys
import os
from pathlib import Path

def seed_corpus(docs_dir: str = "docs", api_url: str = "http://localhost:8000"):
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        print(f"Directory {docs_dir} not found. Ensure you are running this from the project root.")
        sys.exit(1)

    files = []
    # Collect all supported file types
    for ext in ["*.md", "*.txt", "*.pdf", "*.html"]:
        files.extend(list(docs_path.rglob(ext)))
        
    if not files:
        print(f"No documents found in {docs_dir}.")
        return

    print(f"Found {len(files)} files to ingest. Sending to {api_url}/v1/ingest...")
    
    # Prepare files for multipart/form-data upload
    # Using open() handles for each file
    open_files = []
    files_payload = []
    try:
        for file in files:
            f = open(file, 'rb')
            open_files.append(f)
            files_payload.append(('files', (file.name, f, 'application/octet-stream')))
            
        response = requests.post(f"{api_url}/v1/ingest", files=files_payload)
        
        if response.status_code == 200:
            print("Successfully ingested documents!")
            print(response.json().get('report'))
        else:
            print(f"Failed to ingest documents: HTTP {response.status_code}")
            print(response.text)
    finally:
        # Ensure all files are closed
        for f in open_files:
            f.close()

if __name__ == "__main__":
    docs_dir = sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures"
    api_url = os.environ.get("API_URL", "http://localhost:8000")
    seed_corpus(docs_dir, api_url)
