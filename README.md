# Company Docs RAG & MCP Assistant

Production-grade internal knowledge assistant combining **Postgres + pgvector RAG**, a **Model Context Protocol (MCP SDK v2.4.1)** server, a **bounded Gemini Agent Loop**, a secured **FastAPI** HTTP gateway, **Docker Compose**, and an automated **4-grader Evals quality gate**.

## Architecture

```text
Client / n8n / HTTP Caller
        │  (X-API-Key Header Auth)
        ▼
┌──────────────────────────────────────────┐
│ FastAPI Gateway (app/main.py :8001->8000)│
│  GET /health | POST /ingest | POST /ask  │
│  GET /tickets                            │
└───────────────────┬──────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────┐
│ Bounded Gemini Agent Loop (app/agent.py) │
│  Dynamic MCP discovery (list_tools)      │
│  max_steps=5 brake + Pydantic output     │
└───────────────────┬──────────────────────┘
                    │  MCP over stdio (SDK v2.4.1)
                    ▼
┌──────────────────────────────────────────┐
│ MCP Server (app/mcp_server.py)           │
│  Tools: search_company_handbook          │
│         create_support_ticket            │
│         list_recent_tickets              │
│  Resource: company://handbook            │
└───────────────────┬──────────────────────┘
                    │  Pure-Python pg8000
                    ▼
┌──────────────────────────────────────────┐
│ PostgreSQL 16 + pgvector (:5433->5432)   │
│  doc_chunks (vector(768), UNIQUE Upsert) │
│  support_tickets (persistent SERIAL ID)  │
└──────────────────────────────────────────┘
```

## Key Features

- **Persistent Semantic RAG (`Postgres` + `pgvector`)**: Markdown heading chunking, `768`-dim `gemini-embedding-001` vectors (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`), idempotent `ON CONFLICT (doc_id, chunk_index) DO UPDATE` Upsert, and native `<=>` cosine distance search with inline `[handbook#N]` citations.
- **Standardized Tooling via `MCP` (`mcp 2.4.1`)**: Exposes RAG search and persistent Postgres ticket operations through `MCPServer` (`stdio`). The Gemini agent discovers tool schemas dynamically via `list_tools()` with zero hardcoded `TOOLS` or `TOOL_REGISTRY`.
- **Secured `FastAPI` Microservice**: Protected with `X-API-Key` (`403 Forbidden` on missing/invalid key), Pydantic input validation (`422`), unauthenticated `/health` DB liveness check, and non-blocking `asyncio.to_thread` execution.
- **Automated 4-Grader `Evals` Gate (`evals/run_evals.py`)**: Tests a fixed `Golden Dataset` (4 answerable policy queries + 1 unanswerable hallucination trap) across Retrieval Hit Rate, MCP Tool Discipline, Code-based Citation Checks, and a Pydantic-locked `LLM-as-a-Judge`. Exits non-zero on any regression.

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── config.py        # Explicit .env loading & model/DB settings
│   ├── rag.py           # pgvector Upsert, cosine search & persistent tickets
│   ├── mcp_server.py    # MCPServer (SDK v2.4.1) Tools & Resource
│   ├── agent.py         # Bounded Gemini Agent Loop + dynamic MCP client
│   └── main.py          # FastAPI gateway with X-API-Key auth & /health
├── evals/
│   ├── __init__.py
│   └── run_evals.py     # End-to-end 4-grader CI/CD quality gate
├── sample_docs/
│   └── handbook.md      # Sample company policy handbook
├── sql/
│   └── init.sql         # pgvector extension, doc_chunks & support_tickets
├── labs/                # Step-by-step engineering labs (step1..step9)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── .dockerignore
```

## Quickstart (Docker Compose)

1. Create `.env` from `.env.example` and add your `GEMINI_API_KEY`:

```powershell
Copy-Item .env.example .env
```

2. Build and start both `pgvector_db` and `assistant_api`:

```powershell
docker compose up -d --build
```

3. Verify health, ingest the handbook, and query the assistant:

```powershell
Invoke-RestMethod http://localhost:8001/health

Invoke-RestMethod -Method Post -Uri http://localhost:8001/ingest -Headers @{ "X-API-Key" = "dev-local-secret-key" }

$body = @{ question = "What is the daily meal budget in Europe?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8001/ask -ContentType "application/json" -Headers @{ "X-API-Key" = "dev-local-secret-key" } -Body $body

Invoke-RestMethod http://localhost:8001/tickets -Headers @{ "X-API-Key" = "dev-local-secret-key" }
```

## Running Automated Evals

```powershell
.\.venv\Scripts\python.exe -m evals.run_evals
```

### Verified Scorecard

```text
=== PRODUCTION AGENT EVAL SCORECARD ===
Retrieval Hit Rate : 4/4
MCP Tool Discipline: 5/5
Code-based Grader  : 5/5
LLM-as-a-Judge     : 5/5
Overall Pass Rate  : 5/5 (100%)
```
