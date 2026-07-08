# ── Base image ────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS base

# System dependencies for PDF parsing and general use
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    libmagic1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Dependency layer (cached unless requirements.txt changes) ─────────────────
FROM base AS deps
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ── Final image ───────────────────────────────────────────────────────────────
FROM deps AS final

# Copy application source
COPY config/ ./config/
COPY src/    ./src/

# Create data directories (will be overridden by volume mounts at runtime)
RUN mkdir -p data/raw data/processed data/indexes docs

# Ensure Python can find our modules
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Default entrypoint
ENTRYPOINT ["python", "-m", "src.main"]
CMD ["--help"]
