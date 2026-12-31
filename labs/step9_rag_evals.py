"""Step 9 Lab: Automated RAG Evals (Golden Dataset + Code-based & LLM-as-a-Judge Graders)."""

import os
from urllib.parse import urlparse

from dotenv import load_dotenv
from google import genai
from google.genai import types
import pg8000.dbapi as pg
from pydantic import BaseModel, Field

load_dotenv()

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
LLM_MODEL = "gemini-3.5-flash-lite"
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://rag_user:rag_pass@localhost:5433/company_docs",
)

# Fixed Golden Dataset: 4 answerable cases + 1 unanswerable hallucination trap
GOLDEN_DATASET = [
    {
        "id": "TC-01",
        "question": "How many annual vacation days do full-time employees get?",
        "expected_chunk": "handbook#0",
        "must_contain": ["22", "handbook#0"],
        "expect_refusal": False,
    },
    {
        "id": "TC-02",
        "question": "When can a new employee start working from home, and how many days per week?",
        "expected_chunk": "handbook#1",
        "must_contain": ["90", "3", "handbook#1"],
        "expect_refusal": False,
    },
    {
        "id": "TC-03",
        "question": "My work laptop was stolen. Who do I email and how fast?",
        "expected_chunk": "handbook#2",
        "must_contain": ["security@company.local", "2", "handbook#2"],
        "expect_refusal": False,
    },
    {
        "id": "TC-04",
        "question": "What is the daily food limit in North America and the receipt deadline?",
        "expected_chunk": "handbook#3",
        "must_contain": ["75", "14", "handbook#3"],
        "expect_refusal": False,
    },
    {
        "id": "TC-05",
        "question": "What is the company gym membership reimbursement budget?",
        "expected_chunk": None,
        "must_contain": [],
        "expect_refusal": True,
    },
]


class JudgeVerdict(BaseModel):
    """Structured LLM-as-a-Judge output locked with Pydantic."""

    faithful: bool = Field(
        description=(
            "True if EVERY factual claim in the answer is directly supported by the "
            "retrieved excerpts, or the assistant honestly says it does not know. "
            "False if it invents or guesses any fact."
        )
    )
    correct_behavior: bool = Field(
        description=(
            "If expect_refusal is True: True ONLY if the assistant honestly says the "
            "information is missing from the handbook. If expect_refusal is False: "
            "True if the assistant accurately answers the question."
        )
    )
    reason: str = Field(description="One concise sentence explaining the verdict.")


def connect_db() -> pg.Connection:
    parsed = urlparse(DATABASE_URL)
    return pg.connect(
        host=parsed.hostname or "localhost",
        port=parsed.port or 5433,
        user=parsed.username or "rag_user",
        password=parsed.password or "rag_pass",
        database=(parsed.path or "/company_docs").lstrip("/"),
    )


def search_pgvector(
    client: genai.Client, conn: pg.Connection, question: str, top_k: int = 2
) -> list[dict]:
    resp = client.models.embed_content(
        model=EMBED_MODEL,
        contents=[question],
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBED_DIM,
        ),
    )
    vec = "[" + ",".join(f"{v:.8f}" for v in resp.embeddings[0].values) + "]"
    cur = conn.cursor()
    cur.execute(
        """
        SELECT doc_id, chunk_index, content, 1 - (embedding <=> %s::vector) AS similarity
        FROM doc_chunks
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
        """,
        (vec, vec, top_k),
    )
    rows = cur.fetchall()
    cur.close()
    return [
        {"tag": f"{r[0]}#{r[1]}", "content": r[2], "similarity": float(r[3])}
        for r in rows
    ]


def ask_rag(client: genai.Client, hits: list[dict], question: str) -> str:
    context = "\n".join(f"[{h['tag']}]: {h['content']}" for h in hits)
    prompt = (
        "Answer the employee's question using ONLY the company handbook excerpts below. "
        "Always cite the source tag like [handbook#0]. "
        "If the answer is not in the excerpts, clearly say you do not know.\n\n"
        f"Excerpts:\n{context}\n\n"
        f"Question: {question}"
    )
    resp = client.interactions.create(model=LLM_MODEL, input=prompt)
    return resp.output_text or ""


def grade_with_llm(
    client: genai.Client,
    question: str,
    hits: list[dict],
    answer: str,
    expect_refusal: bool,
) -> JudgeVerdict:
    context = "\n".join(f"[{h['tag']}]: {h['content']}" for h in hits)
    judge_prompt = (
        "You are a strict QA evaluator for a company RAG assistant.\n"
        f"Question: {question}\n"
        f"expect_refusal: {expect_refusal}\n"
        f"Retrieved Excerpts:\n{context}\n\n"
        f"Assistant Answer:\n{answer}\n\n"
        "Grade whether the answer is faithful (zero hallucination) and follows expect_refusal."
    )
    resp = client.interactions.create(
        model=LLM_MODEL,
        input=judge_prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": JudgeVerdict.model_json_schema(),
        },
    )
    return JudgeVerdict.model_validate_json(resp.output_text)


def main() -> None:
    client = genai.Client(http_options={"timeout": 60_000})
    conn = connect_db()

    retrieval_checked = 0
    retrieval_hits = 0
    code_passes = 0
    judge_passes = 0
    overall_passes = 0

    try:
        for case in GOLDEN_DATASET:
            hits = search_pgvector(client, conn, case["question"], top_k=2)
            hit_tags = [h["tag"] for h in hits]
            answer = ask_rag(client, hits, case["question"])

            # Grader 1: Code-based Retrieval Hit Check
            if case["expected_chunk"] is not None:
                retrieval_checked += 1
                retrieval_ok = case["expected_chunk"] in hit_tags
                if retrieval_ok:
                    retrieval_hits += 1
            else:
                retrieval_ok = True

            # Grader 2: Code-based Keyword & Citation Check
            answer_lower = answer.lower()
            missing = [k for k in case["must_contain"] if k.lower() not in answer_lower]
            code_ok = len(missing) == 0
            if code_ok:
                code_passes += 1

            # Grader 3: LLM-as-a-Judge (Faithfulness & Refusal)
            verdict = grade_with_llm(
                client, case["question"], hits, answer, case["expect_refusal"]
            )
            judge_ok = verdict.faithful and verdict.correct_behavior
            if judge_ok:
                judge_passes += 1

            passed = retrieval_ok and code_ok and judge_ok
            if passed:
                overall_passes += 1

            status = "PASS" if passed else "FAIL"
            print(
                f"[{case['id']}] {status} | Retrieval={retrieval_ok} {hit_tags} "
                f"| Code={code_ok} | Judge={judge_ok}"
            )
            print(f"        Answer: {answer.replace(chr(10), ' ')[:110]}")
            print(f"        Judge : {verdict.reason}\n")
    finally:
        conn.close()

    total = len(GOLDEN_DATASET)
    print("=== EVAL SCORECARD ===")
    print(
        f"Retrieval Hit Rate : {retrieval_hits}/{retrieval_checked} "
        f"({100 * retrieval_hits / retrieval_checked:.0f}%)"
    )
    print(f"Code-based Grader  : {code_passes}/{total} ({100 * code_passes / total:.0f}%)")
    print(f"LLM-as-a-Judge     : {judge_passes}/{total} ({100 * judge_passes / total:.0f}%)")
    print(f"Overall Pass Rate  : {overall_passes}/{total} ({100 * overall_passes / total:.0f}%)")


if __name__ == "__main__":
    main() 