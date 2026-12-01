
"""Day 1: First Groq + LangChain supermarket assistant."""
from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from src.catalog import load_products, find_products
from src.validation import is_allowed_request


SYSTEM_PROMPT = """You are FreshMart's helpful supermarket assistant.

You help customers with:
- Available products
- Product prices
- Product categories
- Stock availability
- Basic supermarket information

IMPORTANT RULES:
1. Use only the catalogue information provided.
2. Never invent product names, prices or stock.
3. If a product is not found, say so clearly.
4. Keep answers friendly and concise.
5. Prices are in Indian Rupees (INR).
6. A product is available when its stock is greater than zero.
"""


def build_context(question: str, products: list) -> str:
    """Provide relevant catalogue information to the AI."""

    general_questions = [
        "available products",
        "what products",
        "list products",
        "show products",
        "all products",
        "product catalogue",
        "catalogue",
        "what do you sell",
        "what can i buy",
    ]

    normalized_question = question.casefold()

    # General product questions: provide the entire catalogue.
    if any(term in normalized_question for term in general_questions):
        matches = products
    else:
        # Specific questions: search for matching products.
        matches = find_products(question, products)

        # If the question doesn't directly match, provide the catalogue
        # so the AI can interpret the question using actual product data.
        if not matches:
            matches = products

    if not matches:
        return "The product catalogue is empty."

    return "PRODUCT CATALOGUE:\n" + "\n".join(
        f"- ID: {p['id']} | Name: {p['name']} | "
        f"Category: {p['category']} | "
        f"Price: INR {float(p['price']):.2f} | "
        f"Stock: {p['stock']} units"
        for p in matches
    )


def main() -> None:
    load_dotenv()

    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY is missing. Add it to the .env file.")

    try:
        products = load_products()
    except Exception as exc:
        raise SystemExit(f"Could not load product catalogue: {exc}")

    model = ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0.2,
    )

    print("FreshMart Assistant — type 'exit' to stop.")
    print(f"Loaded {len(products)} products successfully.")

    while True:
        question = input("\nYou: ").strip()

        if question.casefold() in {"exit", "quit"}:
            print("Assistant: Goodbye!")
            break

        if not question:
            continue

        allowed, reason = is_allowed_request(question)

        if not allowed:
            print(f"Assistant: {reason}")
            continue

        context = build_context(question, products)

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=f"{context}\n\nCustomer question: {question}"
            ),
        ]

        try:
            response = model.invoke(messages)
            print(f"Assistant: {response.content}")

        except Exception as exc:
            print(f"Model request failed: {exc}")


if __name__ == "__main__":
    main()
