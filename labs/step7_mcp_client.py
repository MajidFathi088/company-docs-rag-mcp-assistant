"""Step 7b Lab: Minimal MCP client that spawns and calls step7_mcp_server.py."""

import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    server_script = Path(__file__).resolve().parent / "step7_mcp_server.py"

    # Use sys.executable so the server runs inside the same active .venv Python
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_script)],
    )

    # Spawn the server process over stdio and open an MCP session
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            # 1. Handshake
            await session.initialize()

            # 2. Discover tools and resources dynamically from the server
            tools_result = await session.list_tools()
            print("--- Discovered Tools ---")
            for tool in tools_result.tools:
                print(f"Name: {tool.name}")
                print(f"Description: {tool.description}")
                print(f"Input Schema: {tool.input_schema}\n")
                
            resources_result = await session.list_resources()
            print("--- Discovered Resources ---")
            for res in resources_result.resources:
                print(f"URI: {res.uri} | Name: {res.name}\n")

            # 3. Call the Tool
            tool_reply = await session.call_tool(
                "get_leave_balance",
                arguments={"employee_name": "sara"},
            )
            print("--- Tool Result ---")
            print(tool_reply.content[0].text)

            # 4. Read the Resource
            resource_reply = await session.read_resource("company://office-hours")
            print("\n--- Resource Content ---")
            print(resource_reply.contents[0].text)


if __name__ == "__main__":
    asyncio.run(main())