"""Automated End-to-End Evals for the Production MCP + RAG Agent."""

import asyncio
import sys

from google import genai
from pydantic import BaseModel, Field

from app.agent import ask_assistant
from app.config import LLM_MODEL
from app.rag import search_handbook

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
        description="True only if EVERY claim is supported by retrieved excerpts or honest refusal."
    )
    correct_behavior: bool = Field(
        description="True if refusal matches expect_refusal=True or answer is accurate when False."
    )
    reason: str = Field(description="One concise sentence explaining the verdict.")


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
        "Grade faithfulness (zero hallucination) and whether expect_refusal was followed."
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


async def main() -> None:
    client = genai.Client(http_options={"timeout": 60_000})
    retrieval_checked = 0
    retrieval_hits = 0
    tool_passes = 0
    code_passes = 0
    judge_passes = 0
    overall_passes = 0

    for case in GOLDEN_DATASET:
        hits = search_handbook(client, case["question"], top_k=2)
        hit_tags = [h["tag"] for h in hits]
        agent_res = await ask_assistant(case["question"])

        # 1. Retrieval Hit Rate
        if case["expected_chunk"] is not None:
            retrieval_checked += 1
            retrieval_ok = case["expected_chunk"] in hit_tags
            if retrieval_ok:
                retrieval_hits += 1
        else:
            retrieval_ok = True

        # 2. MCP Tool Discipline (must search handbook, must NOT open unwanted tickets)
        tool_ok = (
            "search_company_handbook" in agent_res.tools_used
            and "create_support_ticket" not in agent_res.tools_used
        )
        if tool_ok:
            tool_passes += 1

        # 3. Code-based Keyword & Citation Check
        ans_low = agent_res.answer.lower()
        code_ok = all(k.lower() in ans_low for k in case["must_contain"])
        if code_ok:
            code_passes += 1

        # 4. LLM-as-a-Judge
        verdict = grade_with_llm(
            client, case["question"], hits, agent_res.answer, case["expect_refusal"]
        )
        judge_ok = verdict.faithful and verdict.correct_behavior
        if judge_ok:
            judge_passes += 1

        passed = retrieval_ok and tool_ok and code_ok and judge_ok
        if passed:
            overall_passes += 1

        status = "PASS" if passed else "FAIL"
        print(
            f"[{case['id']}] {status} | Ret={retrieval_ok} | Tools={agent_res.tools_used} "
            f"| Code={code_ok} | Judge={judge_ok}"
        )
        print(f"        Judge: {verdict.reason}\n")

    total = len(GOLDEN_DATASET)
    print("=== PRODUCTION AGENT EVAL SCORECARD ===")
    print(f"Retrieval Hit Rate : {retrieval_hits}/{retrieval_checked}")
    print(f"MCP Tool Discipline: {tool_passes}/{total}")
    print(f"Code-based Grader  : {code_passes}/{total}")
    print(f"LLM-as-a-Judge     : {judge_passes}/{total}")
    print(f"Overall Pass Rate  : {overall_passes}/{total} ({100 * overall_passes / total:.0f}%)")

    if overall_passes < total:
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())