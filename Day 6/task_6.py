"""Day 6: FreshMart intent classification and LangGraph routing workflow."""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from typing import Literal, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

ROOT = Path(__file__).resolve().parents[1]
TESTS_PATH = ROOT / "Day 6" / "tests.csv"

# Reuse the FAQ RAG store and tools already created in Day 5.
sys.path.insert(0, str(ROOT / "Day 5"))
try:
    import task_5 as day5
except ImportError as exc:
    raise SystemExit(
        "Could not import Day 5. Keep 'Day 5/task_5.py' in the project root "
        "and install the Day 5 dependencies first."
    ) from exc


# ------------------------- 1. Shared workflow state -------------------------
class SuperMarketState(TypedDict, total=False):
    message: str
    intent: str
    reply: str


# ------------------------- 2. Structured intent schema -------------------------
class Intent(BaseModel):
    intent: Literal["order", "faq", "other"] = Field(
        description=(
            "order = wants to buy products, prepare/calculate a bill, or place/confirm an order; "
            "faq = asks about product details, prices, stock, store hours, delivery/return "
            "policies or supermarket information; "
            "other = greetings or requests unrelated to this supermarket assistant. "
            "If a message asks a store question and also clearly asks to purchase, choose order."
        )
    )


# ------------------------- 3. Build the two specialist agents -------------------------
def build_workflow():
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("GROQ_API_KEY is missing. Add it to your project .env file.")

    # Day 5 creates the Chroma FAQ store and exposes its search tool.
    print("Preparing the Day 5 supermarket FAQ knowledge base...")
    day5.faq_store = day5.build_faq_store()

    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0,
        max_retries=3,
    )
    classifier = llm.with_structured_output(Intent, method="json_mode")

    faq_agent = create_agent(
        model=llm,
        tools=[day5.search_products, day5.get_store_hours, day5.search_supermarket_faq],
        system_prompt=(
            "You are FreshMart's information assistant. Answer questions about products, "
            "prices and stock using search_products; use get_store_hours for store hours; "
            "use search_supermarket_faq for store policies. For policy questions, answer "
            "only from retrieved FAQ content. If no relevant answer is found, say you "
            "could not find it in the store FAQ and suggest asking store staff. Never "
            "invent products, prices, stock, hours or policies. Keep replies concise."
        ),
    )

    order_agent = create_agent(
        model=llm,
        tools=[
            day5.search_products,
            day5.get_store_hours,
            day5.search_supermarket_faq,
            day5.calculate_customer_bill,
            day5.create_order,
        ],
        system_prompt=(
            "You are FreshMart's shopping and order assistant. Use search_products to "
            "identify catalogue products and their product IDs. Use calculate_customer_bill "
            "to calculate totals; never calculate or guess prices yourself. Before creating "
            "an order, collect the customer's name and exact product IDs/quantities, show "
            "the bill, and ask for explicit confirmation. Call create_order with confirmed=true "
            "only after the customer clearly confirms the displayed order in this conversation. "
            "If information is missing, ask a question instead of guessing. Never claim that "
            "payment was collected or stock was reserved. Keep replies concise."
        ),
    )

    # ------------------------- 4. Workflow nodes -------------------------
    def classify_intent(state: SuperMarketState) -> dict:
        prompt = f"""You are an intent classifier. Respond strictly in JSON.
Classify the customer message as exactly one of: order, faq, other.
Return a JSON object with this shape: {{"intent": "order|faq|other"}}.

Definitions:
- order: buying, preparing a bill, or placing/confirming a product order.
- faq: asking about product information, price, stock, store hours or store policies.
- other: greetings or unrelated requests.

Customer message: {state['message']}"""
        try:
            result = classifier.invoke(prompt)
            return {"intent": result.intent}
        except Exception as exc:
            print(f"Intent classification failed: {exc}")
            # Safe fallback: do not start an order when classification fails.
            return {"intent": "other"}

    def ask_specialist(agent, message: str) -> str:
        result = agent.invoke({"messages": [{"role": "user", "content": message}]})
        for item in reversed(result.get("messages", [])):
            if getattr(item, "type", "") == "ai" and item.content:
                return str(item.content)
        return "I could not generate a response. Please try again."

    def answer_faq(state: SuperMarketState) -> dict:
        return {"reply": ask_specialist(faq_agent, state["message"])}

    def handle_order(state: SuperMarketState) -> dict:
        return {"reply": ask_specialist(order_agent, state["message"])}

    def handle_other(state: SuperMarketState) -> dict:
        return {
            "reply": (
                "Hello! I'm FreshMart's supermarket assistant. I can help you find "
                "products, check prices and stock, learn store information, calculate "
                "a bill, and place an order. What would you like to do?"
            )
        }

    def route_by_intent(state: SuperMarketState) -> str:
        return state["intent"]

    # ------------------------- 5. Build the LangGraph -------------------------
    builder = StateGraph(SuperMarketState)
    builder.add_node("classify", classify_intent)
    builder.add_node("faq", answer_faq)
    builder.add_node("order", handle_order)
    builder.add_node("other", handle_other)

    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        route_by_intent,
        {"order": "order", "faq": "faq", "other": "other"},
    )
    builder.add_edge("faq", END)
    builder.add_edge("order", END)
    builder.add_edge("other", END)

    return builder.compile()


# ------------------------- 6. Workflow visualization -------------------------
def save_workflow_diagram(graph) -> None:
    """Save Mermaid source and try to save a PNG if the environment supports it."""
    mermaid_path = ROOT / "Day 6" / "workflow.mmd"
    mermaid_path.write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
    print(f"Workflow Mermaid diagram saved to: {mermaid_path}")
    try:
        png = graph.get_graph().draw_mermaid_png()
        png_path = ROOT / "Day 6" / "workflow.png"
        png_path.write_bytes(png)
        print(f"Workflow PNG saved to: {png_path}")
    except Exception as exc:
        print("PNG rendering is unavailable in this environment.")
        print("You can open workflow.mmd in a Mermaid-compatible Markdown preview.")
        print(f"Rendering detail: {exc}")


# ------------------------- 7. Run workflow tests -------------------------
def run_routing_tests(graph, path: str | Path = TESTS_PATH) -> None:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    passed = 0
    print("\n--- Day 6 intent-routing tests ---")
    for row in rows:
        result = graph.invoke({"message": row["message"]})
        expected = row["expected_intent"].strip().casefold()
        actual = result.get("intent", "").casefold()
        ok = actual == expected
        passed += int(ok)
        print(f"{'PASS' if ok else 'CHECK'} | expected={expected} | actual={actual}")
        print(f"Message: {row['message']}")
        print(f"Reply: {result.get('reply', '')}\n")

    percentage = (passed / len(rows) * 100) if rows else 0
    print(f"Routing score: {passed}/{len(rows)} ({percentage:.0f}%).")
    print("LLM classification can vary; CHECK means review the route, not automatically a code failure.")


def main() -> None:
    graph = build_workflow()
    print("\nFreshMart Day 6 intent-routing workflow is ready.")
    save_workflow_diagram(graph)
    print("Commands: /test, exit")

    while True:
        message = input("\nYou: ").strip()
        if message.casefold() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not message:
            continue
        if message == "/test":
            run_routing_tests(graph)
            continue
        try:
            result = graph.invoke({"message": message})
            print(f"[Intent: {result.get('intent', 'unknown')}]")
            print("FreshMart:", result.get("reply", "I could not generate a response."))
        except Exception as exc:
            print(f"Workflow failed: {exc}")


if __name__ == "__main__":
    main()
