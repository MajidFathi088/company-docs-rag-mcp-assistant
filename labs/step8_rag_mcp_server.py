"""Step 8a Lab: Real MCP server exposing Postgres pgvector RAG and support tickets."""

import json
import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from google import genai
from google.genai import types
from mcp.server.mcpserver import MCPServer
import pg8000.dbapi as pg

# Load .env explicitly relative to project root so external MCP clients always find keys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://rag_user:rag_pass@localhost:5433/company_docs",
)
HANDBOOK_PATH = PROJECT_ROOT / "sample_docs" / "handbook.md"

genai_client = genai.Client(http_options={"timeout": 60_000})
TICKETS_DB: list[dict] = []

mcp = MCPServer("company-docs-mcp")


def connect_db() -> pg.Connection:
    """Open a Postgres connection from DATABASE_URL using pure-Python pg8000."""
    parsed = urlparse(DATABASE_URL)
    return pg.connect(
        host=parsed.hostname or "localhost",
        port=parsed.port or 5433,
        user=parsed.username or "rag_user",
        password=parsed.password or "rag_pass",
        database=(parsed.path or "/company_docs").lstrip("/"),
    )


def to_pgvector_literal(vec: list[float]) -> str:
    """Format float vector as pgvector literal '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{v:.8f}" for v in vec) + "]"


@mcp.tool()
def search_company_handbook(question: str, top_k: int = 2) -> str:
    """Search the company handbook in Postgres pgvector and return top matching excerpts with citations."""
    resp = genai_client.models.embed_content(
        model=EMBED_MODEL,
        contents=[question],
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBED_DIM,
        ),
    )
    query_vec = to_pgvector_literal(resp.embeddings[0].values)

    conn = connect_db()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT doc_id, chunk_index, title, content,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM doc_chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
            """,
            (query_vec, query_vec, top_k),
        )
        rows = cur.fetchall()
        cur.close()
    finally:
        conn.close()

    if not rows:
        return "No matching handbook excerpts found."

    lines = []
    for doc_id, chunk_index, title, content, sim in rows:
        lines.append(f"[{doc_id}#{chunk_index}] (score={float(sim):.4f}) {content}")
    return "\n".join(lines)


@mcp.tool()
def create_support_ticket(employee_name: str, summary: str) -> str:
    """Create an internal HR or IT support ticket and return its ticket ID."""
    ticket_id = f"TKT-{1000 + len(TICKETS_DB) + 1}"
    ticket = {
        "ticket_id": ticket_id,
        "employee_name": employee_name,
        "summary": summary,
    }
    TICKETS_DB.append(ticket)
    return json.dumps(ticket)


@mcp.resource("company://handbook")
def read_full_handbook() -> str:
    """Return the full raw text of the company handbook Markdown file."""
    return HANDBOOK_PATH.read_text(encoding="utf-8")


if __name__ == "__main__":
    # Never print() to stdout inside a stdio MCP server
    mcp.run(transport="stdio")