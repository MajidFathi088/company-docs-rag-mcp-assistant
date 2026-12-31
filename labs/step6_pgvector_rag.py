"""Step 6 Lab: Persistent RAG with Markdown Chunking, Postgres, and pgvector."""

import os
from pathlib import Path
from urllib.parse import urlparse
from dotenv import load_dotenv
from google import genai
from google.genai import types
import pg8000.dbapi as pg

load_dotenv()

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://rag_user:rag_pass@localhost:5433/company_docs",
)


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
    """Serialize a Python float list into pgvector literal syntax '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{v:.8f}" for v in vec) + "]"


def chunk_markdown(path: Path) -> list[dict]:
    """Split a Markdown handbook into clean semantic chunks by '# ' headings."""
    raw = path.read_text(encoding="utf-8")
    sections = [s.strip() for s in raw.split("\n# ") if s.strip()]
    chunks = []
    for idx, section in enumerate(sections):
        clean = section.lstrip("# ").strip()
        lines = clean.splitlines()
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


def embed_texts(client: genai.Client, texts: list[str], task_type: str) -> list[list[float]]:
    """Generate 768-dim Gemini embeddings for documents or queries."""
    resp = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBED_DIM,
        ),
    )
    return [emb.values for emb in resp.embeddings]


def ingest_handbook(client: genai.Client, conn: pg.Connection, path: Path) -> int:
    """Chunk, embed, and idempotently Upsert all handbook sections into Postgres."""
    chunks = chunk_markdown(path)
    vectors = embed_texts(client, [c["content"] for c in chunks], task_type="RETRIEVAL_DOCUMENT")

    cur = conn.cursor()
    for chunk, vec in zip(chunks, vectors):
        # Upsert guarantees re-running ingestion updates existing chunks without duplicates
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
    return len(chunks)


def search_pgvector(
    client: genai.Client,
    conn: pg.Connection,
    question: str,
    top_k: int = 2,
) -> list[dict]:
    """Query Postgres directly using pgvector cosine distance (<=>) for the closest chunks."""
    query_vec = to_pgvector_literal(
        embed_texts(client, [question], task_type="RETRIEVAL_QUERY")[0]
    )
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
    return [
        {
            "doc_id": r[0],
            "chunk_index": r[1],
            "title": r[2],
            "content": r[3],
            "similarity": float(r[4]),
        }
        for r in rows
    ]


def answer_question(client: genai.Client, conn: pg.Connection, question: str) -> str:
    """Retrieve top chunks from Postgres and generate a grounded answer with citations."""
    hits = search_pgvector(client, conn, question, top_k=2)

    print("\n--- Top Matches from Postgres (pgvector) ---")
    for h in hits:
        print(f"  {h['similarity']:.4f} | [{h['doc_id']}#{h['chunk_index']}] {h['title']}")

    context = "\n".join(f"[{h['doc_id']}#{h['chunk_index']}]: {h['content']}" for h in hits)
    prompt = (
        "Answer the employee's question using ONLY the company handbook excerpts below. "
        "Always cite the source tag like [handbook#0]. If the answer is missing, say you do not know.\n\n"
        f"Excerpts:\n{context}\n\n"
        f"Question: {question}"
    )
    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt,
    )
    return interaction.output_text or ""


if __name__ == "__main__":
    client = genai.Client(http_options={"timeout": 60_000})
    handbook_path = Path(__file__).resolve().parent.parent / "sample_docs" / "handbook.md"

    conn = connect_db()
    try:
        count = ingest_handbook(client, conn, handbook_path)
        print(f"Ingested (Upserted) {count} chunks into Postgres pgvector.")

        for q in [
            "What is the daily food budget when traveling in Europe, and can I expense wine?",
            "Who should I contact if my work laptop gets stolen?",
        ]:
            print(f"\nQuestion: {q}")
            reply = answer_question(client, conn, q)
            print(f"Answer: {reply}")
    finally:
        conn.close()
