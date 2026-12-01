"""Day 2: stateful conversation using Groq's OpenAI-compatible endpoint."""
from __future__ import annotations

import os
from functools import wraps
from time import perf_counter

from dotenv import load_dotenv
from openai import OpenAI

from src.catalog import find_products
from src.validation import is_allowed_request


def log_call(function):
    """Print the function name and execution time."""
    @wraps(function)
    def wrapper(*args, **kwargs):
        started = perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            print(f"[LOG] {function.__name__} completed in {perf_counter() - started:.3f}s")
    return wrapper


@log_call
def get_catalog_context(question: str) -> str:
    products = find_products(question)
    if not products:
        return "No matching catalogue item was found."
    return "\n".join(
        f"{p['name']} ({p['id']}): INR {p['price']:.2f}, stock {p['stock']}"
        for p in products
    )


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("GROQ_API_KEY is missing. Add it to .env.")
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )
    model_name = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    messages = [{
        "role": "system",
        "content": (
            "You are FreshMart's supermarket assistant. Answer product, price, stock and "
            "store questions using supplied context. Never invent catalogue facts."
        ),
    }]
    print("FreshMart Assistant (memory lasts for this session). Type 'reset' or 'exit'.")
    while True:
        question = input("\nYou: ").strip()
        if question.casefold() in {"exit", "quit"}:
            print("Assistant: Goodbye!")
            break
        if question.casefold() == "reset":
            messages = messages[:1]
            print("Assistant: Conversation history cleared.")
            continue
        allowed, reason = is_allowed_request(question)
        if not allowed:
            print(f"Assistant: {reason}")
            continue

        context = get_catalog_context(question)
        messages.append({
            "role": "user",
            "content": f"Relevant catalogue context:\n{context}\n\nQuestion: {question}",
        })
        try:
            result = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.2,
            )
            answer = result.choices[0].message.content or "I could not generate a response."
            print(f"Assistant: {answer}")
            messages.append({"role": "assistant", "content": answer})
            # Keep the system message and the latest 10 conversation messages.
            messages = [messages[0]] + messages[-10:]
        except Exception as exc:
            # Remove the failed user message so history remains consistent.
            messages.pop()
            print(f"Groq request failed: {exc}")


if __name__ == "__main__":
    main()
