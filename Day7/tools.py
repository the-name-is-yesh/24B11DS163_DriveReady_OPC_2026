import csv
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()
log = logging.getLogger("smartmart")
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
llm = ChatGroq(model=MODEL, temperature=0.2, max_retries=2)

# Demo catalogue only. In the full SmartMart AI application, retrieve product
# prices and inventory from the existing SQLAlchemy/SQLite database.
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


def catalogue_summary() -> str:
    """Return the current demo catalogue with prices, units, and listed stock."""
    lines = ["SmartMart demo catalogue:"]
    for name, item in PRODUCTS.items():
        lines.append(
            f"- {name}: Rs {item['price']:.2f} per {item['unit']}; "
            f"listed stock {item['stock']:g} {item['unit']}"
        )
    return "\n".join(lines)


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
