"""Step 2 Lab: Nested Pydantic Models (OrderInvoice -> list[LineItem]) with empty-order guard."""

from typing import Literal
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

load_dotenv()


class LineItem(BaseModel):
    product_name: str
    quantity: int = Field(gt=0, description="Positive item count requested by the customer.")
    unit_price_usd: float | None = Field(
        default=None,
        description="Unit price in USD if explicitly stated; null if missing.",
    )


class OrderInvoice(BaseModel):
    customer_name: str | None = Field(
        default=None,
        description="Customer name if stated; null if missing.",
    )
    priority: Literal["urgent", "normal"]
    items: list[LineItem] = Field(
        default_factory=list,
        description="List of ordered products. Return an empty list if the message is not an order.",
    )


def extract_invoice(client: genai.Client, message: str) -> OrderInvoice:
    """Extract a multi-item invoice from raw text and validate it against OrderInvoice."""
    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=message,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": OrderInvoice.model_json_schema(),
        },
    )
    return OrderInvoice.model_validate_json(interaction.output_text)


if __name__ == "__main__":
    client = genai.Client(http_options={"timeout": 60_000})

    samples = [
        "Hi, I'm Reza. Please send 2 pairs of running shoes at $50 each and 3 pairs of socks at $10 each. Urgent!",
        "Hey team, just wanted to say thanks for yesterday's meeting!",
    ]

    for idx, msg in enumerate(samples, start=1):
        invoice = extract_invoice(client, msg)
        print(f"\n--- Sample {idx} ---")

        # Guard against spam or non-order emails before downstream DB/warehouse actions
        if not invoice.items:
            print("Skipped: not a valid order (items list is empty).")
            continue

        print(f"Customer: {invoice.customer_name} | Priority: {invoice.priority}")
        total = 0.0
        for item in invoice.items:
            line_total = item.quantity * item.unit_price_usd if item.unit_price_usd is not None else 0.0
            total += line_total
            print(f"  - {item.product_name}: qty={item.quantity}, unit_price={item.unit_price_usd}")
        print(f"Invoice total: ${total:.2f}")
