"""FastAPI HTTP gateway for the Company Docs RAG & MCP Assistant."""

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from google import genai
from pydantic import BaseModel, Field

from app.agent import AgentResult, ask_assistant
from app.config import HANDBOOK_PATH, SERVICE_API_KEY
from app.rag import connect_db, ensure_schema, ingest_markdown, list_tickets


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ensure Postgres tables exist on service startup."""
    ensure_schema()
    yield


app = FastAPI(
    title="Company Docs RAG & MCP Assistant",
    version="1.0.0",
    lifespan=lifespan,
)


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Reject unauthorized callers without a valid X-API-Key header."""
    if x_api_key != SERVICE_API_KEY:
        raise HTTPException(status_code=403, detail="Invalid or missing X-API-Key")


class AskRequest(BaseModel):
    """Validated user question payload."""

    question: str = Field(..., min_length=3, max_length=1000)


@app.get("/health")
def health_check() -> dict:
    """Unauthenticated liveness and Postgres readiness check for Docker."""
    try:
        conn = connect_db()
        cur = conn.cursor()
        cur.execute("SELECT 1;")
        cur.close()
        conn.close()
        return {"status": "ok", "database": "connected"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}")


@app.post("/ingest", dependencies=[Depends(verify_api_key)])
def ingest_docs() -> dict:
    """Re-index the company handbook into Postgres pgvector idempotently."""
    client = genai.Client(http_options={"timeout": 60_000})
    count = ingest_markdown(client, HANDBOOK_PATH)
    return {"status": "ingested", "chunks": count}


@app.post("/ask", response_model=AgentResult, dependencies=[Depends(verify_api_key)])
async def ask_endpoint(payload: AskRequest) -> AgentResult:
    """Route an employee question through the Gemini + MCP Agent Loop."""
    return await ask_assistant(payload.question)


@app.get("/tickets", dependencies=[Depends(verify_api_key)])
def tickets_endpoint(limit: int = 20) -> dict:
    """Return persisted support tickets from Postgres."""
    return {"tickets": list_tickets(limit=limit)}