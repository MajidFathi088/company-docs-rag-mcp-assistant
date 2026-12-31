"""Production MCP Server (SDK v2.4.1) exposing Postgres pgvector RAG and tickets."""

import json
from google import genai
from mcp.server.mcpserver import MCPServer

from app.config import HANDBOOK_PATH
from app.rag import create_ticket, list_tickets, search_handbook

genai_client = genai.Client(http_options={"timeout": 60_000})
mcp = MCPServer("company-docs-mcp")


@mcp.tool()
def search_company_handbook(question: str, top_k: int = 2) -> str:
    """Search the company handbook in Postgres pgvector and return top excerpts with citations."""
    hits = search_handbook(genai_client, question, top_k=top_k)
    if not hits:
        return "No matching handbook excerpts found."
    return "\n".join(
        f"[{h['tag']}] (score={h['similarity']:.4f}) {h['content']}" for h in hits
    )


@mcp.tool()
def create_support_ticket(employee_name: str, summary: str) -> str:
    """Create a persistent HR or IT support ticket in Postgres and return its ticket ID."""
    ticket = create_ticket(employee_name, summary)
    return json.dumps(ticket)


@mcp.tool()
def list_recent_tickets(limit: int = 10) -> str:
    """List the most recent support tickets stored in Postgres."""
    return json.dumps(list_tickets(limit=limit))


@mcp.resource("company://handbook")
def read_full_handbook() -> str:
    """Return the full raw Markdown text of the company handbook."""
    return HANDBOOK_PATH.read_text(encoding="utf-8")


if __name__ == "__main__":
    # Never print() to stdout in a stdio MCP server
    mcp.run(transport="stdio")