"""Step 5 Lab: Semantic Search with Embeddings + Mini RAG (before Postgres/pgvector)."""

import math
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768

COMPANY_DOCS = [
    {
        "id": "DOC-01",
        "title": "Paid Leave Policy",
        "text": "Full-time employees receive 22 days of paid leave per calendar year. Unused days up to 5 can roll over to Q1.",
    },
    {
        "id": "DOC-02",
        "title": "Remote Work Policy",
        "text": "Staff may work remotely up to 3 days per week after completing their 90-day onboarding period.",
    },
    {
        "id": "DOC-03",
        "title": "Office IT & Wi-Fi",
        "text": "Connect to the 'Corp-Secure' Wi-Fi network using your company SSO credentials. Guest Wi-Fi resets weekly.",
    },
    {
        "id": "DOC-04",
        "title": "Travel Expenses",
        "text": "Submit meal and hotel receipts within 14 days of returning from a business trip for reimbursement.",
    },
]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Measure semantic closeness between two vectors (1.0 = identical meaning, 0.0 = unrelated)."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    return dot / (norm_a * norm_b)


def embed_texts(client: genai.Client, texts: list[str], task_type: str) -> list[list[float]]:
    """Convert a batch of texts into 768-dim embedding vectors using Gemini."""
    resp = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBED_DIM,
        ),
    )
    return [emb.values for emb in resp.embeddings]


def ask_rag(client: genai.Client, question: str, doc_vectors: list[list[float]]) -> str:
    """Retrieve the top-2 most similar docs by meaning, then answer strictly from those docs."""
    query_vec = embed_texts(client, [question], task_type="RETRIEVAL_QUERY")[0]

    scored = []
    for doc, vec in zip(COMPANY_DOCS, doc_vectors):
        score = cosine_similarity(query_vec, vec)
        scored.append((score, doc))

    scored.sort(key=lambda pair: pair[0], reverse=True)

    print("\n--- Similarity Ranking (Higher = Closer Meaning) ---")
    for score, doc in scored:
        print(f"  {score:.4f} | {doc['id']} ({doc['title']})")

    # Keep only the top 2 relevant chunks for the open-book prompt
    top_chunks = [doc for _, doc in scored[:2]]
    context = "\n".join(f"[{d['id']} - {d['title']}]: {d['text']}" for d in top_chunks)

    prompt = (
        "Answer the employee's question using ONLY the company documents below. "
        "Cite the document ID (e.g. DOC-01). If the answer is not in the documents, say you do not know.\n\n"
        f"Documents:\n{context}\n\n"
        f"Question: {question}"
    )
    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt,
    )
    return interaction.output_text or ""


if __name__ == "__main__":
    client = genai.Client(http_options={"timeout": 60_000})

    # Step 1: Embed all company documents once (in production, stored in Postgres + pgvector)
    doc_texts = [f"{d['title']}: {d['text']}" for d in COMPANY_DOCS]
    doc_vectors = embed_texts(client, doc_texts, task_type="RETRIEVAL_DOCUMENT")
    print(f"Embedded {len(doc_vectors)} documents | vector length: {len(doc_vectors[0])} numbers each")

    # Step 2: Notice the question says "annual vacation days", NOT "paid leave"
    question = "How many annual vacation days do I get?"
    print(f"\nQuestion: {question}")
    answer = ask_rag(client, question, doc_vectors)
    print(f"\nRAG Answer:\n{answer}")
