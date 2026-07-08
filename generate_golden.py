import json
import os
from pathlib import Path

DATA_RAW_DIR = Path("data/raw")
DATA_EVAL_DIR = Path("data/eval")

DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
DATA_EVAL_DIR.mkdir(parents=True, exist_ok=True)

DOCS = {
    "architecture.md": """# Acme Corp Cloud Architecture

## Overview
Acme Corp uses a microservices architecture deployed on Kubernetes (EKS). Our primary cloud provider is AWS. Services communicate via gRPC for internal traffic and REST over HTTPS for external traffic.

## Service Mesh
We use Istio for our service mesh. This provides mTLS between all internal services, rate limiting, and distributed tracing. The default timeout for all internal service-to-service calls is 5 seconds. External API calls have a default timeout of 30 seconds.

## Database
Our primary transactional database is PostgreSQL 15, managed via AWS RDS. We use Redis for caching and session storage. The Redis cluster runs on ElastiCache and is configured with an eviction policy of allkeys-lru.
""",

    "deployment.md": """# Deployment Process

## CI/CD Pipeline
We use GitHub Actions for our CI/CD pipeline. Every commit to the `main` branch triggers a build, runs the unit and integration tests, builds a Docker container, and pushes it to Amazon ECR. 

## Environments
We have three environments: `dev`, `staging`, and `prod`. Deployments to `dev` are automatic from the `main` branch. Deployments to `staging` require a manual approval step in GitHub Actions. Deployments to `prod` occur only on tags starting with `v` (e.g., `v1.2.3`).

## Rollbacks
If a deployment fails health checks in Kubernetes, the Helm chart will automatically rollback to the previous stable revision. Manual rollbacks can be triggered using the `acme-cli rollback <service_name>` command.
""",

    "security.md": """# Security Policies

## Authentication
All external API endpoints are secured using JWT (JSON Web Tokens). Tokens must be passed in the `Authorization` header as `Bearer <token>`. Tokens are issued by Auth0 and have a lifespan of 1 hour.

## Secrets Management
We use AWS Secrets Manager for all application secrets. Passwords, API keys, and certificates must never be hardcoded or checked into version control. Applications fetch their secrets at startup.

## Vulnerability Scanning
All Docker images are scanned using Trivy as part of the GitHub Actions pipeline. If any vulnerabilities with a severity of "HIGH" or "CRITICAL" are found, the build fails automatically.
""",

    "api_reference.md": """# API Reference

## Base URL
The production API is hosted at `https://api.acmecorp.com/v1`.

## Endpoints

### GET /users
Returns a paginated list of users.
- Query Parameters: `limit` (default: 50, max: 100), `offset` (default: 0).
- Response: 200 OK with a JSON array of user objects.

### POST /users
Creates a new user.
- Body: JSON object containing `email` (required), `name` (required), and `role` (optional, defaults to `viewer`).
- Response: 201 Created on success, 400 Bad Request if fields are missing, 409 Conflict if email exists.

### GET /health
Used for Kubernetes readiness and liveness probes.
- Response: 200 OK if the service is healthy and connected to the database.
""",

    "monitoring.md": """# Monitoring and Alerting

## Observability Stack
We use Datadog for logs, metrics, and APM (Application Performance Monitoring). All applications must include the Datadog APM library.

## Logs
Logs must be formatted as JSON and written to standard output (`stdout`). Kubernetes forwards these logs to Datadog. Ensure no PII (Personally Identifiable Information) or passwords are ever logged.

## Alerts
Alerts are routed through PagerDuty. Critical alerts (e.g., 5xx error rate > 5% for 5 minutes) page the on-call engineer immediately. Warning alerts (e.g., CPU > 80% for 15 minutes) are sent to the `#alerts-warning` Slack channel.
"""
}

def write_docs():
    for filename, content in DOCS.items():
        (DATA_RAW_DIR / filename).write_text(content, encoding="utf-8")
    print(f"Wrote {len(DOCS)} raw documents to {DATA_RAW_DIR}")

QA_PAIRS = [
    # Straightforward (15)
    {"id": "q01", "query": "What cloud provider does Acme Corp use?", "golden_answer": "Acme Corp's primary cloud provider is AWS.", "question_type": "straightforward", "source_files": ["architecture.md"]},
    {"id": "q02", "query": "What version of PostgreSQL is used?", "golden_answer": "PostgreSQL 15 is used as the primary transactional database.", "question_type": "straightforward", "source_files": ["architecture.md"]},
    {"id": "q03", "query": "What is the eviction policy for Redis?", "golden_answer": "The Redis cluster is configured with an eviction policy of allkeys-lru.", "question_type": "straightforward", "source_files": ["architecture.md"]},
    {"id": "q04", "query": "What tool is used for the CI/CD pipeline?", "golden_answer": "GitHub Actions is used for the CI/CD pipeline.", "question_type": "straightforward", "source_files": ["deployment.md"]},
    {"id": "q05", "query": "Where are Docker containers pushed after a build?", "golden_answer": "Docker containers are pushed to Amazon ECR.", "question_type": "straightforward", "source_files": ["deployment.md"]},
    {"id": "q06", "query": "What command triggers a manual rollback?", "golden_answer": "The command `acme-cli rollback <service_name>` triggers a manual rollback.", "question_type": "straightforward", "source_files": ["deployment.md"]},
    {"id": "q07", "query": "How long do JWT tokens live?", "golden_answer": "JWT tokens have a lifespan of 1 hour.", "question_type": "straightforward", "source_files": ["security.md"]},
    {"id": "q08", "query": "Who issues the JWT tokens?", "golden_answer": "Tokens are issued by Auth0.", "question_type": "straightforward", "source_files": ["security.md"]},
    {"id": "q09", "query": "What tool is used to scan Docker images?", "golden_answer": "Trivy is used to scan Docker images.", "question_type": "straightforward", "source_files": ["security.md"]},
    {"id": "q10", "query": "What is the base URL for the production API?", "golden_answer": "The production API base URL is `https://api.acmecorp.com/v1`.", "question_type": "straightforward", "source_files": ["api_reference.md"]},
    {"id": "q11", "query": "What is the default limit for GET /users?", "golden_answer": "The default limit is 50.", "question_type": "straightforward", "source_files": ["api_reference.md"]},
    {"id": "q12", "query": "What HTTP status code is returned if an email already exists when creating a user?", "golden_answer": "A 409 Conflict status code is returned.", "question_type": "straightforward", "source_files": ["api_reference.md"]},
    {"id": "q13", "query": "What tool is used for APM?", "golden_answer": "Datadog is used for APM.", "question_type": "straightforward", "source_files": ["monitoring.md"]},
    {"id": "q14", "query": "Where are alerts routed?", "golden_answer": "Alerts are routed through PagerDuty.", "question_type": "straightforward", "source_files": ["monitoring.md"]},
    {"id": "q15", "query": "What format must logs be in?", "golden_answer": "Logs must be formatted as JSON.", "question_type": "straightforward", "source_files": ["monitoring.md"]},
    
    # Multi-hop (15)
    {"id": "q16", "query": "Which AWS services are explicitly mentioned in the architecture and security docs?", "golden_answer": "AWS RDS, Amazon ECR, and AWS Secrets Manager.", "question_type": "multi-hop", "source_files": ["architecture.md", "security.md", "deployment.md"]},
    {"id": "q17", "query": "If I create a new branch called 'feature-A', will it automatically deploy to dev?", "golden_answer": "No, deployments to dev are automatic only from the `main` branch.", "question_type": "multi-hop", "source_files": ["deployment.md"]},
    {"id": "q18", "query": "What happens if a Docker image build fails the Trivy scan?", "golden_answer": "If Trivy finds vulnerabilities with a severity of HIGH or CRITICAL, the GitHub Actions build fails automatically, preventing the image from being pushed to ECR or deployed.", "question_type": "multi-hop", "source_files": ["security.md", "deployment.md"]},
    {"id": "q19", "query": "To authenticate against the production API, what header do I need and who issues the token?", "golden_answer": "You need the `Authorization` header with `Bearer <token>`, where the token is issued by Auth0.", "question_type": "multi-hop", "source_files": ["security.md", "api_reference.md"]},
    {"id": "q20", "query": "What does a critical alert via PagerDuty look like in terms of error rates?", "golden_answer": "A critical alert is triggered if the 5xx error rate is > 5% for 5 minutes, which will page the on-call engineer.", "question_type": "multi-hop", "source_files": ["monitoring.md"]},
    {"id": "q21", "query": "Are internal gRPC calls encrypted?", "golden_answer": "Yes, Istio provides mTLS between all internal services.", "question_type": "multi-hop", "source_files": ["architecture.md"]},
    {"id": "q22", "query": "Does a tag of v2.0.0 automatically deploy to staging?", "golden_answer": "Deployments to staging require a manual approval step in GitHub Actions. Tags starting with 'v' trigger deployments to prod.", "question_type": "multi-hop", "source_files": ["deployment.md"]},
    {"id": "q23", "query": "What happens if I try to create a user with a missing email field?", "golden_answer": "The API will return a 400 Bad Request status code.", "question_type": "multi-hop", "source_files": ["api_reference.md"]},
    {"id": "q24", "query": "Where do standard output logs go, and what format are they in?", "golden_answer": "Logs must be in JSON format and written to standard output. Kubernetes then forwards them to Datadog.", "question_type": "multi-hop", "source_files": ["monitoring.md"]},
    {"id": "q25", "query": "Is there a timeout difference between calling the GET /users API vs an internal gRPC service?", "golden_answer": "Yes, internal service-to-service calls have a 5-second default timeout, while external API calls (like GET /users) have a 30-second default timeout.", "question_type": "multi-hop", "source_files": ["architecture.md", "api_reference.md"]},
    {"id": "q26", "query": "What condition must be met for a deployment to rollback automatically?", "golden_answer": "The deployment must fail health checks in Kubernetes.", "question_type": "multi-hop", "source_files": ["deployment.md"]},
    {"id": "q27", "query": "How is the health endpoint used by the deployment environment?", "golden_answer": "The GET /health endpoint is used for Kubernetes readiness and liveness probes to ensure the service is healthy.", "question_type": "multi-hop", "source_files": ["deployment.md", "api_reference.md"]},
    {"id": "q28", "query": "Where are passwords kept, and are they allowed in logs?", "golden_answer": "Passwords are kept in AWS Secrets Manager and must never be logged or checked into version control.", "question_type": "multi-hop", "source_files": ["security.md", "monitoring.md"]},
    {"id": "q29", "query": "What happens to old session data when Redis runs out of memory?", "golden_answer": "Redis will evict keys based on the allkeys-lru policy.", "question_type": "multi-hop", "source_files": ["architecture.md"]},
    {"id": "q30", "query": "What is the maximum number of users I can get in a single API call?", "golden_answer": "The maximum limit for the GET /users endpoint is 100.", "question_type": "multi-hop", "source_files": ["api_reference.md"]},

    # Ambiguous / Needs clarification (10)
    {"id": "q31", "query": "How do I deploy?", "golden_answer": "Deployments to `dev` are automatic from the `main` branch. `staging` requires manual approval. `prod` requires a tag starting with `v`.", "question_type": "ambiguous", "source_files": ["deployment.md"]},
    {"id": "q32", "query": "What's the timeout?", "golden_answer": "Internal service-to-service calls have a default timeout of 5 seconds. External API calls have a default timeout of 30 seconds.", "question_type": "ambiguous", "source_files": ["architecture.md"]},
    {"id": "q33", "query": "Where do I find the secrets?", "golden_answer": "Secrets are managed using AWS Secrets Manager and fetched by applications at startup.", "question_type": "ambiguous", "source_files": ["security.md"]},
    {"id": "q34", "query": "What database do we use?", "golden_answer": "The primary transactional database is PostgreSQL 15, and Redis is used for caching and session storage.", "question_type": "ambiguous", "source_files": ["architecture.md"]},
    {"id": "q35", "query": "How are errors handled?", "golden_answer": "Critical errors (5xx > 5% for 5 mins) page via PagerDuty. Warning errors go to Slack.", "question_type": "ambiguous", "source_files": ["monitoring.md"]},
    {"id": "q36", "query": "What is the token expiration?", "golden_answer": "JWT tokens issued by Auth0 have a lifespan of 1 hour.", "question_type": "ambiguous", "source_files": ["security.md"]},
    {"id": "q37", "query": "How do I rollback?", "golden_answer": "Helm charts automatically rollback if health checks fail. Manual rollbacks use `acme-cli rollback <service_name>`.", "question_type": "ambiguous", "source_files": ["deployment.md"]},
    {"id": "q38", "query": "What does the API return?", "golden_answer": "This depends on the endpoint. `GET /users` returns a JSON array of users. `POST /users` returns 201 Created. `GET /health` returns 200 OK.", "question_type": "ambiguous", "source_files": ["api_reference.md"]},
    {"id": "q39", "query": "Where do logs go?", "golden_answer": "Logs are written to standard output (`stdout`) and forwarded by Kubernetes to Datadog.", "question_type": "ambiguous", "source_files": ["monitoring.md"]},
    {"id": "q40", "query": "What is the default limit?", "golden_answer": "For `GET /users`, the default limit is 50.", "question_type": "ambiguous", "source_files": ["api_reference.md"]},

    # Unanswerable (10)
    {"id": "q41", "query": "What is the CEO's name?", "golden_answer": "I don't have enough information in the provided context to answer this question.", "question_type": "unanswerable", "source_files": []},
    {"id": "q42", "query": "How do I reset my Auth0 password?", "golden_answer": "I don't have enough information in the provided context to answer this question.", "question_type": "unanswerable", "source_files": []},
    {"id": "q43", "query": "Which version of Node.js is used for the frontend?", "golden_answer": "I don't have enough information in the provided context to answer this question.", "question_type": "unanswerable", "source_files": []},
    {"id": "q44", "query": "What is the IP address of the production database?", "golden_answer": "I don't have enough information in the provided context to answer this question.", "question_type": "unanswerable", "source_files": []},
    {"id": "q45", "query": "How do I request access to PagerDuty?", "golden_answer": "I don't have enough information in the provided context to answer this question.", "question_type": "unanswerable", "source_files": []},
    {"id": "q46", "query": "What are the core values of Acme Corp?", "golden_answer": "I don't have enough information in the provided context to answer this question.", "question_type": "unanswerable", "source_files": []},
    {"id": "q47", "query": "Where is the company headquarters?", "golden_answer": "I don't have enough information in the provided context to answer this question.", "question_type": "unanswerable", "source_files": []},
    {"id": "q48", "query": "How much does Datadog cost per month?", "golden_answer": "I don't have enough information in the provided context to answer this question.", "question_type": "unanswerable", "source_files": []},
    {"id": "q49", "query": "Who is the on-call engineer this week?", "golden_answer": "I don't have enough information in the provided context to answer this question.", "question_type": "unanswerable", "source_files": []},
    {"id": "q50", "query": "What is the SLA for the API?", "golden_answer": "I don't have enough information in the provided context to answer this question.", "question_type": "unanswerable", "source_files": []},
]

def write_eval_dataset():
    out_file = DATA_EVAL_DIR / "golden_dataset.json"
    out_file.write_text(json.dumps(QA_PAIRS, indent=2), encoding="utf-8")
    print(f"Wrote {len(QA_PAIRS)} golden QA pairs to {out_file}")

if __name__ == "__main__":
    write_docs()
    write_eval_dataset()
