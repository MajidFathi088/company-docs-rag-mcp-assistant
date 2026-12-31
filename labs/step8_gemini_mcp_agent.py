"""Step 8b Lab: Gemini Agent Loop dynamically powered by our Postgres RAG MCP server."""

import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()


def mcp_tools_to_gemini(mcp_tools) -> list[dict]:
    """Convert discovered MCP tools into Gemini Interactions function definitions."""
    return [
        {
            "type": "function",
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.input_schema,
        }
        for tool in mcp_tools
    ]


async def run_mcp_agent(
    genai_client: genai.Client,
    session: ClientSession,
    user_message: str,
    max_steps: int = 5,
) -> str:
    """Bounded Agent Loop where tool schemas and execution come from MCP."""
    # 1. Discover tools dynamically from the MCP server (no hardcoded TOOLS list)
    tools_result = await session.list_tools()
    gemini_tools = mcp_tools_to_gemini(tools_result.tools)
    print(f"Discovered via MCP: {[t['name'] for t in gemini_tools]}\n")

    interaction = genai_client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=user_message,
        tools=gemini_tools,
    )

    for step_num in range(1, max_steps + 1):
        tool_calls = [
            s for s in (interaction.steps or []) if s.type == "function_call"
        ]
        if not tool_calls:
            return interaction.output_text or ""

        results = []
        for call in tool_calls:
            args = call.arguments or {}
            print(f"  [Step {step_num} | Gemini requested] {call.name}({args})")
            try:
                # 2. Execute tool remotely over MCP instead of local TOOL_REGISTRY
                reply = await session.call_tool(call.name, arguments=args)
                output = "\n".join(
                    block.text for block in reply.content if hasattr(block, "text")
                )
            except Exception as exc:
                output = json.dumps({"error": str(exc)})

            preview = output.replace("\n", " ")[:140]
            print(f"  [Step {step_num} | MCP returned]     {preview}...")
            results.append(
                {
                    "type": "function_result",
                    "call_id": call.id,
                    "name": call.name,
                    "result": output,
                }
            )

        interaction = genai_client.interactions.create(
            model="gemini-3.5-flash-lite",
            previous_interaction_id=interaction.id,
            tools=gemini_tools,
            input=results,
        )

    return "Stopped: reached max_steps limit without a final answer."


async def main() -> None:
    genai_client = genai.Client(http_options={"timeout": 60_000})
    server_script = Path(__file__).resolve().parent / "step8_rag_mcp_server.py"

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_script)],
    )

    prompt = (
        "My name is Sara and my work laptop was just stolen! "
        "Check the company handbook for the exact policy on stolen laptops, "
        "then open a support ticket for me summarizing what happened and who needs to handle it."
    )
    print(f"User: {prompt}\n")

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            answer = await run_mcp_agent(genai_client, session, prompt, max_steps=5)
            print(f"\nAssistant:\n{answer}")


if __name__ == "__main__":
    asyncio.run(main())