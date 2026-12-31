"""Step 4 Lab: Multi-step Python Agent Loop with Max Iterations safety brake."""

import json
from dotenv import load_dotenv
from google import genai

load_dotenv()

ORDERS_DB = {
    "ORD-1052": {"status": "shipped", "carrier": "DHL", "tracking": "TRK-8841"},
    "ORD-1053": {"status": "processing", "carrier": None, "tracking": None},
}

TICKETS_DB: list[dict] = []


def get_order_status(order_id: str) -> str:
    """Return live shipping status for an order ID."""
    record = ORDERS_DB.get(order_id.upper())
    if not record:
        return json.dumps({"error": f"Order {order_id} not found"})
    return json.dumps({"order_id": order_id.upper(), **record})


def create_support_ticket(order_id: str, reason: str) -> str:
    """Create a support ticket in memory and return its generated ticket ID."""
    ticket_id = f"TKT-{1000 + len(TICKETS_DB) + 1}"
    ticket = {"ticket_id": ticket_id, "order_id": order_id.upper(), "reason": reason}
    TICKETS_DB.append(ticket)
    return json.dumps(ticket)


# Registry mapping tool names to actual Python functions (prevents arbitrary execution)
TOOL_REGISTRY = {
    "get_order_status": get_order_status,
    "create_support_ticket": create_support_ticket,
}

TOOLS = [
    {
        "type": "function",
        "name": "get_order_status",
        "description": "Look up live shipping status and tracking number by order ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID like ORD-1052"}
            },
            "required": ["order_id"],
        },
    },
    {
        "type": "function",
        "name": "create_support_ticket",
        "description": "Create a customer support ticket for a specific order.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID like ORD-1052"},
                "reason": {"type": "string", "description": "Short summary of the customer issue"},
            },
            "required": ["order_id", "reason"],
        },
    },
]


def run_agent(client: genai.Client, user_message: str, max_steps: int = 5) -> str:
    """Bounded Agent Loop: execute tool calls across turns until final answer or max_steps."""
    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=user_message,
        tools=TOOLS,
    )

    for step_num in range(1, max_steps + 1):
        tool_calls = [s for s in (interaction.steps or []) if s.type == "function_call"]

        # No more tools requested -> the model produced its final answer
        if not tool_calls:
            return interaction.output_text or ""

        results = []
        for call in tool_calls:
            print(f"  [Step {step_num} | Model called] {call.name}({call.arguments})")
            fn = TOOL_REGISTRY.get(call.name)
            if fn is None:
                output = json.dumps({"error": f"Unknown tool: {call.name}"})
            else:
                # Isolate tool runtime errors so the loop never crashes silently
                try:
                    output = fn(**call.arguments)
                except Exception as exc:
                    output = json.dumps({"error": str(exc)})
            print(f"  [Step {step_num} | Python returned] {output}")
            results.append(
                {
                    "type": "function_result",
                    "call_id": call.id,
                    "name": call.name,
                    "result": output,
                }
            )

        interaction = client.interactions.create(
            model="gemini-3.5-flash-lite",
            previous_interaction_id=interaction.id,
            tools=TOOLS,
            input=results,
        )

    return "Stopped: reached max_steps limit without a final answer."


if __name__ == "__main__":
    client = genai.Client(http_options={"timeout": 60_000})

    prompt = (
        "Check order ORD-1052. If it is already shipped, "
        "open a support ticket saying the customer has not received the DHL parcel yet."
    )
    print(f"User: {prompt}")
    answer = run_agent(client, prompt, max_steps=5)
    print(f"\nAssistant: {answer}")
    print(f"Tickets in DB: {TICKETS_DB}")
