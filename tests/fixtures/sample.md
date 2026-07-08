# Introduction

This document covers the **Onboarding Guide** for new engineers joining the Platform team.

## Getting Started

Welcome to the team! This section covers the basic steps to get your development environment ready.

Before anything else, clone the main repository and install dependencies:

```bash
git clone https://github.com/example/platform.git
cd platform
pip install -r requirements.txt
```

Make sure you have Python 3.11 or later installed. We use virtual environments exclusively.

## Development Environment

All engineers are expected to use Docker for local service dependencies. Run the following to start required services:

```bash
docker compose up -d
```

This starts PostgreSQL, Redis, and ChromaDB. Check the service health before running any tests.

### Environment Variables

Copy the `.env.example` file to `.env` and fill in the required values. The following variables are mandatory:

- `DATABASE_URL` — PostgreSQL connection string
- `REDIS_URL` — Redis connection string
- `GEMINI_API_KEY` — Required for embedding features

## Testing

We use `pytest` for all tests. Run the test suite with:

```bash
pytest tests/ -v
```

Integration tests require the Docker services to be running. Unit tests can run without Docker.

### Writing Tests

All new features must include tests. We aim for at least 80% coverage on new code. Use fixtures liberally to avoid test duplication.

## Code Review Process

Every pull request must be reviewed by at least one other engineer before merging. The review should cover:

1. Correctness — does the code do what it says?
2. Performance — are there obvious bottlenecks?
3. Security — are there any injection risks or credential exposures?

Reviewers are expected to respond within one business day.
