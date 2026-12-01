"""Day 5: FreshMart agent with FAQ RAG, thread memory and response evaluation."""
from __future__ import annotations

import csv
import json
import os
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langgraph.checkpoint.memory import InMemorySaver

from src.catalog import find_products, calculate_bill
from src.validation import validate_customer_name, validate_quantity
from src.sheets_logger import log_order

ROOT = Path(__file__).resolve().parents[1]
FAQ_PATH = ROOT / "data" / "supermarket_faq.json"
CHROMA_PATH = ROOT / "data" / "chroma_faq_db"
TESTS_PATH = ROOT / "Day 5" / "tests.csv"


# ------------------------- Pydantic tool schemas -------------------------
class SearchInput(BaseModel):
    query: str = Field(min_length=1, description="Product name, category or ID")


class BillLineInput(BaseModel):
    product_id: str = Field(min_length=1, description="Product ID, e.g. P004")
    quantity: int = Field(ge=1, le=100, description="Number of units")


class BillInput(BaseModel):
    items: list[BillLineInput] = Field(min_length=1)


class OrderInput(BaseModel):
    customer: str = Field(min_length=1, max_length=80)
    items: list[BillLineInput] = Field(min_length=1)
    confirmed: bool = Field(description="True only after explicit customer confirmation")


class FAQInput(BaseModel):
    question: str = Field(min_length=3, description="A supermarket policy or FAQ question")


def _items_as_dicts(items: list[Any]) -> list[dict[str, Any]]:
    """Normalize nested Pydantic models/dicts for src.catalog.calculate_bill."""
    normalized = []
    for item in items:
        if isinstance(item, dict):
            value = item
        elif hasattr(item, "model_dump"):
            value = item.model_dump()
        elif hasattr(item, "dict"):
            value = item.dict()
        else:
            raise TypeError("Invalid bill item format")
        normalized.append({
            "product_id": str(value["product_id"]),
            "quantity": int(value["quantity"]),
        })
    return normalized


# ------------------------- FAQ vector database -------------------------
def build_faq_store() -> Chroma:
    """Load FAQ JSON into a persistent Chroma vector store on first run."""
    with FAQ_PATH.open("r", encoding="utf-8") as file:
        faq_rows = json.load(file)
    if not isinstance(faq_rows, list) or not faq_rows:
        raise ValueError("The FAQ file must contain a non-empty JSON list.")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    store = Chroma(
        collection_name="freshmart_faq",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PATH),
    )

    # Add documents only when the collection is empty, avoiding duplicates.
    if store._collection.count() == 0:
        documents = [
            Document(
                page_content=f"Question: {row['question']}\nAnswer: {row['answer']}",
                metadata={"topic": row.get("topic", "general")},
            )
            for row in faq_rows
        ]
        store.add_documents(documents)
    return store


faq_store: Chroma | None = None


@tool(args_schema=FAQInput)
def search_supermarket_faq(question: str) -> str:
    """Retrieve supermarket policy and FAQ information from the FAQ knowledge base."""
    if faq_store is None:
        return "The supermarket FAQ knowledge base is not available. Please ask store staff."
    try:
        results = faq_store.similarity_search_with_relevance_scores(question, k=3)
    except Exception as exc:
        return f"FAQ search failed: {exc}"

    relevant = [doc for doc, score in results if score >= 0.25]
    if not relevant:
        return "No relevant answer was found in the supermarket FAQ knowledge base."
    return "\n\n".join(doc.page_content for doc in relevant)


# ------------------------- Day 4 tools retained -------------------------
@tool(args_schema=SearchInput)
def search_products(query: str) -> str:
    """Search the product catalogue by product name, category or product ID."""
    matches = find_products(query)
    if not matches:
        return "No matching products found in the catalogue."
    return "\n".join(
        f"{p['id']} | {p['name']} | {p['category']} | INR {p['price']:.2f} | stock {p['stock']}"
        for p in matches
    )


@tool
def get_store_hours() -> str:
    """Return the sample FreshMart opening hours."""
    return "FreshMart sample hours: Monday to Sunday, 8:00 AM to 9:00 PM."


@tool(args_schema=BillInput)
def calculate_customer_bill(items: list[BillLineInput]) -> str:
    """Calculate a bill using product IDs and quantities; does not place an order."""
    try:
        bill = calculate_bill(_items_as_dicts(items))
    except (ValueError, TypeError, KeyError) as exc:
        return f"Cannot calculate bill: {exc}"
    lines = [
        f"{line['name']} x {line['quantity']} = INR {line['subtotal']:.2f}"
        for line in bill["items"]
    ]
    return "\n".join(lines + [f"TOTAL = INR {bill['total']:.2f}"])


@tool(args_schema=OrderInput)
def create_order(customer: str, items: list[BillLineInput], confirmed: bool) -> str:
    """Record an order only after the customer explicitly confirms the displayed bill."""
    if not confirmed:
        return "Order not placed. Show the bill and ask the customer for explicit confirmation."
    try:
        safe_customer = validate_customer_name(customer)
        safe_items = [
            {"product_id": item["product_id"], "quantity": validate_quantity(item["quantity"])}
            for item in _items_as_dicts(items)
        ]
        bill = calculate_bill(safe_items)
    except (ValueError, TypeError, KeyError) as exc:
        return f"Order validation failed: {exc}"

    order = {
        "order_id": "FM-" + uuid.uuid4().hex[:8].upper(),
        "customer": safe_customer,
        "bill": bill,
    }
    try:
        logged = log_order(order)
    except RuntimeError as exc:
        return f"Order was validated but could not be saved to Google Sheets: {exc}"
    destination = "Google Sheets" if logged else "local session only (Sheets not configured)"
    return (
        f"Order {order['order_id']} recorded in {destination}. Total: INR {bill['total']:.2f}. "
        "This prototype does not process payment or reserve stock."
    )


SYSTEM_PROMPT = """You are FreshMart's friendly supermarket assistant.
Use search_products for catalogue details, get_store_hours for opening hours,
calculate_customer_bill for totals, and search_supermarket_faq for policies.
For policy/FAQ questions, answer only from the retrieved FAQ content. If no relevant
answer is retrieved, say: 'I could not find that in the store FAQ. Please check with
store staff.' Never invent prices, stock, policies, delivery promises or opening hours.
Before create_order, collect the customer's name and items, calculate and show the bill,
then ask for explicit confirmation. Call create_order with confirmed=true only after
an unambiguous confirmation in this conversation. Never claim payment was collected
or inventory was reserved. Keep answers concise and friendly."""


def build_agent():
    global faq_store
    faq_store = build_faq_store()
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("GROQ_API_KEY is missing. Add it to the .env file.")
    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0,
        max_retries=3,
    )
    memory = InMemorySaver()
    agent = create_agent(
        model=llm,
        tools=[search_products, get_store_hours, calculate_customer_bill,
               create_order, search_supermarket_faq],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=memory,
    )
    return agent


def chat(agent, thread_id: str, text: str) -> str:
    """Send a message in a named conversation; same ID retains memory."""
    config = {"configurable": {"thread_id": thread_id}}
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
        messages = result.get("messages", [])
        for message in reversed(messages):
            if getattr(message, "type", "") == "ai" and message.content:
                return str(message.content)
        return "I could not generate a response."
    except Exception as exc:
        print("Agent error:", exc)
        return "Sorry, FreshMart is having trouble right now. Please try again."


def run_agent_tests(agent, path: str | Path = TESTS_PATH) -> None:
    """Run keyword-based smoke tests, each with a fresh memory thread."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    passed = 0
    for index, row in enumerate(rows):
        answer = chat(agent, f"evaluation_{index}", row["question"])
        expected = row["must_include"].casefold()
        ok = expected in answer.casefold()
        passed += int(ok)
        print(("PASS" if ok else "CHECK") + f" | {row['question']} -> {answer[:180]}")
    percentage = (passed / len(rows) * 100) if rows else 0
    print(f"\nKeyword smoke-test score: {passed}/{len(rows)} ({percentage:.0f}%).")
    print("Note: LLM wording varies; CHECK means review the answer, not necessarily a code failure.")


def main() -> None:
    load_dotenv()
    print("Preparing FreshMart FAQ search. The first run may download the embedding model.")
    agent = build_agent()
    print("\nFreshMart Day 5 Agent is ready.")
    print("Use a consistent customer ID as thread ID to retain that customer's chat memory.")
    print("Commands: /new <customer_id>, /test, exit")
    thread_id = "walk_in_customer"
    while True:
        question = input(f"\n[{thread_id}] You: ").strip()
        if question.casefold() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not question:
            continue
        if question.startswith("/new "):
            new_id = question[5:].strip()
            if new_id:
                thread_id = new_id
                print(f"Assistant: Started or resumed conversation '{thread_id}'.")
            else:
                print("Assistant: Usage: /new customer_id")
            continue
        if question == "/test":
            run_agent_tests(agent)
            continue
        print("Assistant:", chat(agent, thread_id, question))


if __name__ == "__main__":
    main()
