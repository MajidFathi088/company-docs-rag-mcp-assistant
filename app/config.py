"""Centralized configuration for the Company Docs RAG & MCP Assistant."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve project root explicitly so external MCP hosts always find .env
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://rag_user:rag_pass@localhost:5433/company_docs",
)
SERVICE_API_KEY = os.getenv("SERVICE_API_KEY", "dev-local-secret-key")
HANDBOOK_PATH = PROJECT_ROOT / "sample_docs" / "handbook.md"