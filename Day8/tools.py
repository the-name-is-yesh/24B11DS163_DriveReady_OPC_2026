import csv
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.tools import tool
from langchain_groq import ChatGroq

load_dotenv()
log = logging.getLogger("smartmart")
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
llm = ChatGroq(model=MODEL, temperature=0.2, max_retries=2)

# Demo catalogue only. In the full SmartMart AI application, retrieve prices
# and inventory from the existing database/service layer.
# Price is per listed unit; stock uses the same unit.
PRODUCTS = {
    "Rice": {"price": 65.00, "unit": "kg", "stock": 100.0},
    "Milk": {"price": 30.00, "unit": "litre", "stock": 50.0},
    "Eggs": {"price": 7.00, "unit": "piece", "stock": 300.0},
    "Bread": {"price": 40.00, "unit": "loaf", "stock": 35.0},
    "Chicken": {"price": 200.00, "unit": "kg", "stock": 25.0},
    "Apples": {"price": 160.00, "unit": "kg", "stock": 20.0},
    "Cooking Oil": {"price": 145.00, "unit": "litre", "stock": 30.0},
}

FAQS = {
    "delivery": "This standalone demo does not connect to a delivery service. Confirm delivery options with the real SmartMart application.",
    "payment": "This demo does not take payments or verify payment status. Never claim a payment succeeded without checking the payment provider.",
    "returns": "Return and refund rules are not configured in this demo. Check the official SmartMart policy before promising a return or refund.",
    "stock": "Stock values are sample values from the local demo catalogue and may not reflect live inventory.",
    "orders": "Approved requests are written to a local CSV file only. They are not real orders and do not reserve stock.",
}


def catalogue_summary() -> str:
    """Return demo catalogue products, prices, units and sample stock."""
    lines = ["SmartMart demo catalogue (sample data):"]
    for name, item in PRODUCTS.items():
        lines.append(
            f"- {name}: Rs {item['price']:.2f} per {item['unit']}; "
            f"listed stock {item['stock']:g} {item['unit']}"
        )
    return "\n".join(lines)


@tool
def get_product_details(product_name: str) -> str:
    """Look up a product's price, unit and sample stock in the SmartMart demo catalogue."""
    key = next((name for name in PRODUCTS if name.lower() == product_name.strip().lower()), None)
    if not key:
        return "Product not found. Available products: " + ", ".join(PRODUCTS)
    item = PRODUCTS[key]
    return (
        f"{key}: Rs {item['price']:.2f} per {item['unit']}; "
        f"sample stock {item['stock']:g} {item['unit']}."
    )


@tool
def search_smartmart_faq(query: str) -> str:
    """Answer basic SmartMart demo questions about delivery, payment, returns, stock and order status."""
    words = set(query.lower().replace("?", " ").replace(",", " ").split())
    scored = []
    for key, answer in FAQS.items():
        score = len(words & set((key + " " + answer).lower().split()))
        if score:
            scored.append((score, answer))
    scored.sort(reverse=True)
    return "\n".join(answer for _, answer in scored[:3]) if scored else (
        "No matching demo policy found. Check the official SmartMart policy or service records."
    )


def save_order_request_csv(order: dict, path: str = "data/order_requests.csv") -> None:
    """Append an owner-approved demo order request to a local CSV file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "customer_name", "email", "phone", "product_name", "quantity",
        "unit", "unit_price", "total",
    ]
    exists = target.exists() and target.stat().st_size > 0
    with target.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({key: order.get(key, "") for key in fields})
    log.info("Owner-approved SmartMart demo order request saved")
