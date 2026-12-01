
"""
Day 4: LangChain tool-calling supermarket assistant
Features:
1. Product search
2. Store information
3. Bill calculation
4. Order creation with customer confirmation
5. Pydantic input validation
6. Optional Google Sheets logging
"""

from __future__ import annotations

import os
import uuid
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq

from src.catalog import find_products, calculate_bill
from src.validation import validate_customer_name, validate_quantity
from src.sheets_logger import log_order


# --------------------------------------------------
# 1. INPUT VALIDATION MODELS
# --------------------------------------------------

class SearchInput(BaseModel):
    query: str = Field(
        min_length=1,
        description="Product name, category or product ID"
    )


class BillLineInput(BaseModel):
    product_id: str = Field(
        min_length=1,
        description="Product ID such as P001"
    )

    quantity: int = Field(
        ge=1,
        le=100,
        description="Number of units"
    )


class BillInput(BaseModel):
    items: list[BillLineInput] = Field(min_length=1)


class OrderInput(BaseModel):
    customer: str = Field(min_length=1, max_length=80)

    items: list[BillLineInput] = Field(min_length=1)

    confirmed: bool = Field(
        description="True only after explicit customer confirmation"
    )


# --------------------------------------------------
# 2. CONVERT PYDANTIC OBJECTS INTO DICTIONARIES
# --------------------------------------------------

def convert_items_to_dict(items: list[Any]) -> list[dict]:
    """
    Convert Pydantic objects or dictionaries into
    ordinary dictionaries for catalog.py.
    """

    converted_items = []

    for item in items:

        if isinstance(item, dict):
            data = item

        elif hasattr(item, "model_dump"):
            data = item.model_dump()

        elif hasattr(item, "dict"):
            data = item.dict()

        else:
            raise TypeError("Invalid bill item format.")

        converted_items.append({
            "product_id": data["product_id"],
            "quantity": data["quantity"]
        })

    return converted_items


# --------------------------------------------------
# 3. PRODUCT SEARCH TOOL
# --------------------------------------------------

@tool(args_schema=SearchInput)
def search_products(query: str) -> str:
    """Search products by name, category or product ID."""

    matches = find_products(query)

    if not matches:
        return "No matching products found in the catalogue."

    results = []

    for product in matches:

        availability = (
            "Available"
            if product["stock"] > 0
            else "Out of stock"
        )

        results.append(
            f"Product ID: {product['id']} | "
            f"Name: {product['name']} | "
            f"Category: {product['category']} | "
            f"Price: INR {product['price']:.2f} | "
            f"Stock: {product['stock']} | "
            f"Status: {availability}"
        )

    return "\n".join(results)


# --------------------------------------------------
# 4. STORE INFORMATION TOOL
# --------------------------------------------------

@tool
def get_store_hours() -> str:
    """Return FreshMart supermarket opening hours."""

    return (
        "FreshMart opening hours:\n"
        "Monday to Sunday: 8:00 AM to 9:00 PM."
    )


# --------------------------------------------------
# 5. BILL CALCULATION TOOL
# --------------------------------------------------

@tool(args_schema=BillInput)
def calculate_customer_bill(items: list[BillLineInput]) -> str:
    """
    Calculate a customer's bill using product IDs
    and quantities. This tool does not place an order.
    """

    try:

        # FIX: Convert Pydantic objects into dictionaries.
        safe_items = convert_items_to_dict(items)

        # Calculate the bill using the existing catalogue function.
        bill = calculate_bill(safe_items)

    except (ValueError, TypeError, KeyError, AttributeError) as exc:

        return f"Cannot calculate bill: {exc}"

    lines = []

    for item in bill["items"]:

        lines.append(
            f"{item['name']} x {item['quantity']} = "
            f"INR {item['subtotal']:.2f}"
        )

    lines.append(
        f"TOTAL = INR {bill['total']:.2f}"
    )

    return "\n".join(lines)


# --------------------------------------------------
# 6. ORDER CREATION TOOL
# --------------------------------------------------

@tool(args_schema=OrderInput)
def create_order(
    customer: str,
    items: list[BillLineInput],
    confirmed: bool
) -> str:
    """
    Create an order only after the customer
    explicitly confirms the calculated bill.
    """

    # Check customer confirmation first.
    if not confirmed:

        return (
            "Order not placed. "
            "Ask the customer to review the bill "
            "and explicitly confirm."
        )

    try:

        # Validate customer name.
        safe_customer = validate_customer_name(customer)

        # FIX: Convert Pydantic objects into dictionaries.
        raw_items = convert_items_to_dict(items)

        # Validate quantities.
        safe_items = [
            {
                "product_id": item["product_id"],
                "quantity": validate_quantity(item["quantity"])
            }
            for item in raw_items
        ]

        # Calculate and validate the final bill.
        bill = calculate_bill(safe_items)

    except (ValueError, TypeError, KeyError, AttributeError) as exc:

        return f"Order validation failed: {exc}"

    # Generate a unique order ID.
    order = {
        "order_id": "FM-" + uuid.uuid4().hex[:8].upper(),
        "customer": safe_customer,
        "bill": bill
    }

    # Save order using the optional Google Sheets integration.
    try:

        logged = log_order(order)

    except RuntimeError as exc:

        return (
            "Order was validated but could not be saved "
            f"to Google Sheets: {exc}"
        )

    destination = (
        "Google Sheets"
        if logged
        else "local session only (Sheets not configured)"
    )

    return (
        f"Order {order['order_id']} recorded in {destination}. "
        f"Total: INR {bill['total']:.2f}. "
        "This prototype does not process payment "
        "or reserve stock."
    )


# --------------------------------------------------
# 7. MAIN APPLICATION
# --------------------------------------------------

def main():

    # Load environment variables.
    load_dotenv()

    if not os.getenv("GROQ_API_KEY"):

        raise SystemExit(
            "GROQ_API_KEY is missing. Add it to the .env file."
        )

    # Connect to Groq.
    llm = ChatGroq(
        model=os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-120b"
        ),
        temperature=0
    )

    # Register all available tools.
    tools = [
        search_products,
        get_store_hours,
        calculate_customer_bill,
        create_order
    ]

    # Create the LangChain agent.
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are FreshMart's helpful supermarket assistant.\n\n"

            "RULES:\n"
            "1. Use search_products for product information.\n"
            "2. Use get_store_hours for store opening hours.\n"
            "3. Use calculate_customer_bill for bill calculations.\n"
            "4. Never invent product names, prices or stock.\n"
            "5. Never invent bill totals.\n"
            "6. Before placing an order, calculate and display "
            "the bill to the customer.\n"
            "7. Ask for explicit customer confirmation before "
            "creating an order.\n"
            "8. Only call create_order with confirmed=true "
            "after the customer clearly confirms.\n"
            "9. Never claim payment was taken or stock was reserved.\n"
            "10. Keep responses clear and friendly.\n"
        )
    )

    print("\n====================================")
    print("       FRESHMART AI ASSISTANT")
    print("====================================")
    print("Day 4 Agent Started Successfully!")
    print("Available: Product Search, Store Hours,")
    print("Bill Calculation and Order Management.")
    print("Type 'exit' to stop.")
    print("====================================")

    # Start the customer interaction loop.
    while True:

        question = input("\nYou: ").strip()

        if question.casefold() in {"exit", "quit"}:

            print("Assistant: Thank you for visiting FreshMart!")
            break

        if not question:
            continue

        try:

            result = agent.invoke({
                "messages": [
                    {
                        "role": "user",
                        "content": question
                    }
                ]
            })

            messages = result.get("messages", [])

            answer = next(
                (
                    message.content
                    for message in reversed(messages)
                    if getattr(message, "type", "") == "ai"
                    and message.content
                ),
                "I could not generate a response."
            )

            print("\nAssistant:", answer)

        except Exception as exc:

            print(f"\nAgent request failed: {exc}")


# --------------------------------------------------
# 8. PROGRAM ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
