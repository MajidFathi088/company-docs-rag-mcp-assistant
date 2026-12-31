"""Step 7 Lab: Minimal local MCP server (SDK v2) with one Tool and one Resource."""

from mcp.server.mcpserver import MCPServer

# Create the MCP server instance with a clear display name
mcp = MCPServer("company-helper")


@mcp.tool()
def get_leave_balance(employee_name: str) -> str:
    """Return remaining paid leave days for an employee."""
    balances = {"ali": 12, "sara": 7}
    days = balances.get(employee_name.lower())
    if days is None:
        return f"No employee named '{employee_name}' found."
    return f"{employee_name} has {days} paid leave days remaining."


@mcp.resource("company://office-hours")
def get_office_hours() -> str:
    """Static company office hours."""
    return "Office hours: Monday to Friday, 09:00 to 17:00."


if __name__ == "__main__":
    # Run over stdin/stdout for local MCP clients (never use print() here)
    mcp.run(transport="stdio")