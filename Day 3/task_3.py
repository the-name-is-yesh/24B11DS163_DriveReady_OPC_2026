"""Day 3: LangChain prompt chain, local evaluation and agent preview."""
from __future__ import annotations

import csv
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from src.catalog import find_products

ROOT = Path(__file__).resolve().parents[1]
TEST_FILE = ROOT / "tests.csv"


def make_chain():
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is missing. Add it to .env.")
    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        temperature=0.2,
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are FreshMart's assistant. Answer using only the context. "
                   "If the context does not contain the answer, say you do not know."),
        ("human", "Context:\n{context}\n\nCustomer question: {question}"),
    ])
    return prompt | llm | StrOutputParser()


def catalogue_context(question: str) -> str:
    products = find_products(question)
    if not products:
        return "No matching product was found in the sample catalogue."
    return "\n".join(
        f"{p['name']} ({p['id']}), INR {p['price']:.2f}, stock {p['stock']}"
        for p in products
    )


def run_local_evaluation() -> None:
    passed = 0
    total = 0
    with TEST_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            total += 1
            matches = find_products(row["query"])
            found = any(p["id"] == row["expected_product_id"] for p in matches)
            passed += int(found)
            print(f"{'PASS' if found else 'FAIL'} | {row['query']} | expected {row['expected_product_id']}")
    print(f"\nLocal catalogue retrieval: {passed}/{total} passed")


def show_agent_preview() -> None:
    print(
        "Agent preview: Day 4 implements the complete tool-using agent. "
        "For this day, focus on the prompt chain and the local evaluation first."
    )


def main() -> None:
    print("Day 3 — 1) Chat  2) Local evaluation  3) Agent preview  4) Exit")
    while True:
        choice = input("\nChoose: ").strip()
        if choice == "1":
            try:
                chain = make_chain()
                question = input("You: ").strip()
                print("Assistant:", chain.invoke({
                    "context": catalogue_context(question),
                    "question": question,
                }))
            except Exception as exc:
                print(f"Could not run the chain: {exc}")
        elif choice == "2":
            run_local_evaluation()
        elif choice == "3":
            show_agent_preview()
        elif choice == "4":
            break
        else:
            print("Enter 1, 2, 3 or 4.")


if __name__ == "__main__":
    main()
