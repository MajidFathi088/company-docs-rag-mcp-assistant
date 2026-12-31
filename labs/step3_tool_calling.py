"""Step 3 Lab: Tool Calling (Function Calling) with Gemini Interactions API."""

import json
from dotenv import load_dotenv
from google import genai

load_dotenv()

# Mock order database (simulates a Postgres query or internal API)
ORDERS_DB = {
    "ORD-1052": {"status": "shipped", "carrier": "DHL", "tracking": "TRK-8841"},
    "ORD-1053": {"status": "processing", "carrier": None, "tracking": None},
}


def get_order_status(order_id: str) -> str:
    """Actual Python function executed locally — the LLM never runs this directly."""
    record = ORDERS_DB.get(order_id.upper())
    if not record:
        return json.dumps({"error": f"Order {order_id} not found"})
    return json.dumps({"order_id": order_id.upper(), **record})


# Tool "job card" handed to the model so it knows when and how to request our function
TOOLS = [
    {
        "type": "function",
        "name": "get_order_status",
        "description": "Look up the live shipping status and tracking number of an order by its order ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "Order ID like ORD-1052",
                }
            },
            "required": ["order_id"],
        },
    }
]


def ask_assistant(client: genai.Client, user_message: str) -> str:
    """Run a tool-calling turn: send prompt, execute requested tool locally if any, return final text."""
    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=user_message,
        tools=TOOLS,
    )

    # Check if the model requested a local Python function call
    tool_calls = [step for step in (interaction.steps or []) if step.type == "function_call"]

    if not tool_calls:
        print("  [Model replied directly — no tool needed]")
        return interaction.output_text or ""

    # Execute each requested tool locally and collect function_result payloads
    results = []
    for call in tool_calls:
        print(f"  [Model requested tool] {call.name}({call.arguments})")
        if call.name == "get_order_status":
            output = get_order_status(**call.arguments)
        else:
            output = json.dumps({"error": f"Unknown tool: {call.name}"})
        print(f"  [Python returned] {output}")
        results.append(
            {
                "type": "function_result",
                "call_id": call.id,
                "name": call.name,
                "result": output,
            }
        )

    # Send tool outputs back to the model using previous_interaction_id so it keeps context
    final_turn = client.interactions.create(
        model="gemini-3.5-flash-lite",
        previous_interaction_id=interaction.id,
        tools=TOOLS,
        input=results,
    )
    return final_turn.output_text or ""


if __name__ == "__main__":
    client = genai.Client(http_options={"timeout": 60_000})

    for question in [
        "What is the status of order ORD-1052?",
        "Hi, how are you?",
    ]:
        print(f"\nUser: {question}")
        answer = ask_assistant(client, question)
        print(f"Assistant: {answer}")
