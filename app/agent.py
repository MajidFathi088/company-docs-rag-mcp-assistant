"""Bounded Gemini Agent Loop dynamically connected to the local MCP server."""

import asyncio
import json
import os
import sys

from google import genai
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel

from app.config import LLM_MODEL, PROJECT_ROOT

SYSTEM_RULES = (
    "You are an internal company assistant. Always use search_company_handbook before "
    "answering policy questions and cite source tags like [handbook#0]. "
    "If the handbook does not contain the answer, clearly state that you do not know "
    "and never invent external estimates. Only call create_support_ticket when the user "
    "explicitly asks to open a ticket."
)


class AgentResult(BaseModel):
    """Structured output returned by the agent to FastAPI or CLI callers."""

    answer: str
    tools_used: list[str]
    steps_taken: int


def _mcp_tools_to_gemini(mcp_tools) -> list[dict]:
    """Map discovered MCP tool definitions to Gemini Interactions function tools."""
    return [
        {
            "type": "function",
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.input_schema,
        }
        for tool in mcp_tools
    ]


async def ask_assistant(user_message: str, max_steps: int = 5) -> AgentResult:
    """Run one bounded Agent Loop turn against our MCP server over stdio."""
    genai_client = genai.Client(http_options={"timeout": 60_000})

    # Run as module (-m app.mcp_server) from PROJECT_ROOT so imports always resolve
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
        cwd=str(PROJECT_ROOT),
        env=dict(os.environ),
    )

    tools_used: list[str] = []

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_result = await session.list_tools()
            gemini_tools = _mcp_tools_to_gemini(tools_result.tools)

            prompt = f"{SYSTEM_RULES}\n\nEmployee request: {user_message}"
            # Run blocking Gemini HTTP call in a worker thread so FastAPI never stalls
            interaction = await asyncio.to_thread(
                genai_client.interactions.create,
                model=LLM_MODEL,
                input=prompt,
                tools=gemini_tools,
            )

            for step_num in range(1, max_steps + 1):
                tool_calls = [
                    s for s in (interaction.steps or []) if s.type == "function_call"
                ]
                if not tool_calls:
                    return AgentResult(
                        answer=interaction.output_text or "",
                        tools_used=tools_used,
                        steps_taken=step_num,
                    )

                results = []
                for call in tool_calls:
                    tools_used.append(call.name)
                    try:
                        reply = await session.call_tool(
                            call.name, arguments=call.arguments or {}
                        )
                        output = "\n".join(
                            b.text for b in reply.content if hasattr(b, "text")
                        )
                    except Exception as exc:
                        output = json.dumps({"error": str(exc)})

                    results.append(
                        {
                            "type": "function_result",
                            "call_id": call.id,
                            "name": call.name,
                            "result": output,
                        }
                    )

                interaction = await asyncio.to_thread(
                    genai_client.interactions.create,
                    model=LLM_MODEL,
                    previous_interaction_id=interaction.id,
                    tools=gemini_tools,
                    input=results,
                )

    return AgentResult(
        answer="Stopped: reached max_steps limit without a final answer.",
        tools_used=tools_used,
        steps_taken=max_steps,
    )