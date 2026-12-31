"""Core Postgres pgvector RAG storage, search, and persistent support tickets."""

from pathlib import Path
from urllib.parse import urlparse

from google import genai
from google.genai import types
import pg8000.dbapi as pg

from app.config import DATABASE_URL, EMBED_DIM, EMBED_MODEL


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


def ensure_schema() -> None:
    """Idempotently ensure pgvector extension and required tables exist."""
    conn = connect_db()
    try:
        cur = conn.cursor()
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS doc_chunks (
                id SERIAL PRIMARY KEY,
                doc_id TEXT NOT NULL,
                chunk_index INT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding vector({EMBED_DIM}) NOT NULL,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                UNIQUE (doc_id, chunk_index)
            );
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS support_tickets (
                id SERIAL PRIMARY KEY,
                employee_name TEXT NOT NULL,
                summary TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open',
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
            """
        )
        conn.commit()
        cur.close()
    finally:
        conn.close()


def to_pgvector_literal(vec: list[float]) -> str:
    """Format a float list as a pgvector SQL literal '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{v:.8f}" for v in vec) + "]"


def chunk_markdown(path: Path) -> list[dict]:
    """Split a Markdown file into semantic chunks by top-level '# ' headings."""
    raw = path.read_text(encoding="utf-8")
    sections = [s.strip() for s in raw.split("\n# ") if s.strip()]
    chunks = []
    for idx, section in enumerate(sections):
        lines = section.lstrip("# ").strip().splitlines()
        title = lines[0].strip()
        body = " ".join(line.strip() for line in lines[1:] if line.strip())
        chunks.append(
            {
                "doc_id": path.stem,
                "chunk_index": idx,
                "title": title,
                "content": f"{title}: {body}",
            }
        )
    return chunks


def embed_texts(
    client: genai.Client, texts: list[str], task_type: str
) -> list[list[float]]:
    """Generate 768-dim Gemini embeddings for documents or search queries."""
    resp = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBED_DIM,
        ),
    )
    return [emb.values for emb in resp.embeddings]


def ingest_markdown(client: genai.Client, path: Path) -> int:
    """Chunk, embed, and idempotently Upsert a Markdown document into Postgres."""
    ensure_schema()
    chunks = chunk_markdown(path)
    vectors = embed_texts(
        client, [c["content"] for c in chunks], task_type="RETRIEVAL_DOCUMENT"
    )
    conn = connect_db()
    try:
        cur = conn.cursor()
        for chunk, vec in zip(chunks, vectors):
            cur.execute(
                """
                INSERT INTO doc_chunks (doc_id, chunk_index, title, content, embedding)
                VALUES (%s, %s, %s, %s, %s::vector)
                ON CONFLICT (doc_id, chunk_index)
                DO UPDATE SET
                    title = EXCLUDED.title,
                    content = EXCLUDED.content,
                    embedding = EXCLUDED.embedding;
                """,
                (
                    chunk["doc_id"],
                    chunk["chunk_index"],
                    chunk["title"],
                    chunk["content"],
                    to_pgvector_literal(vec),
                ),
            )
        conn.commit()
        cur.close()
    finally:
        conn.close()
    return len(chunks)


def search_handbook(
    client: genai.Client, question: str, top_k: int = 2
) -> list[dict]:
    """Run native pgvector cosine distance search and return top chunks."""
    query_vec = to_pgvector_literal(
        embed_texts(client, [question], task_type="RETRIEVAL_QUERY")[0]
    )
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

    return [
        {
            "tag": f"{r[0]}#{r[1]}",
            "title": r[2],
            "content": r[3],
            "similarity": round(float(r[4]), 4),
        }
        for r in rows
    ]


def create_ticket(employee_name: str, summary: str) -> dict:
    """Persist a new support ticket in Postgres and return its generated ticket ID."""
    ensure_schema()
    conn = connect_db()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO support_tickets (employee_name, summary)
            VALUES (%s, %s)
            RETURNING id, employee_name, summary, status;
            """,
            (employee_name.strip(), summary.strip()),
        )
        row = cur.fetchone()
        conn.commit()
        cur.close()
    finally:
        conn.close()

    return {
        "ticket_id": f"TKT-{1000 + row[0]}",
        "employee_name": row[1],
        "summary": row[2],
        "status": row[3],
    }


def list_tickets(limit: int = 20) -> list[dict]:
    """Return the most recent persisted support tickets from Postgres."""
    ensure_schema()
    conn = connect_db()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, employee_name, summary, status
            FROM support_tickets
            ORDER BY id DESC
            LIMIT %s;
            """,
            (limit,),
        )
        rows = cur.fetchall()
        cur.close()
    finally:
        conn.close()

    return [
        {
            "ticket_id": f"TKT-{1000 + r[0]}",
            "employee_name": r[1],
            "summary": r[2],
            "status": r[3],
        }
        for r in rows
    ]