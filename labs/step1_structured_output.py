"""Step 1 Lab: Structured Outputs with Pydantic and the Gemini Interactions API."""

from typing import Literal
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

# Load GEMINI_API_KEY from the local .env file without hardcoding secrets
load_dotenv()


class OrderItem(BaseModel):
    customer_name: str
    quantity: int
    price_usd: float | None = Field(
        default=None,
        description="Unit price in USD if stated in the message. Return null if not mentioned; never guess.",
    )
    priority: Literal["urgent", "normal"]


def extract_order(client: genai.Client, message: str) -> OrderItem:
    """Send a raw customer message to Gemini and return a validated OrderItem."""
    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=message,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": OrderItem.model_json_schema(),
        },
    )
    # Validate the JSON string against Pydantic before downstream math or DB writes
    return OrderItem.model_validate_json(interaction.output_text)


if __name__ == "__main__":
    client = genai.Client(http_options={"timeout": 60_000})

    samples = [
        "Hi, I'm Ali. I need 3 pairs of running shoes urgently, budget is 45 dollars each.",
        "Hello, Sara here. Can you send 2 black backpacks? No rush.",
    ]

    for idx, msg in enumerate(samples, start=1):
        order = extract_order(client, msg)
        print(f"\n--- Sample {idx} ---")
        print("Validated object:", order)
        if order.price_usd is not None:
            print("Calculated total:", order.quantity * order.price_usd)
        else:
            print("Calculated total: skipped (price not provided)")
