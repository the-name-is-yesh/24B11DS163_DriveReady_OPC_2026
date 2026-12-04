import logging
from typing import Optional

from pydantic import BaseModel, Field, EmailStr
from langchain.agents import create_agent
from langgraph.types import interrupt

from tools import (
    llm,
    PRODUCTS,
    get_product_details,
    search_smartmart_faq,
    save_order_request_csv,
)

log = logging.getLogger("smartmart")


class SupermarketOrder(BaseModel):
    customer_name: str = Field(description="Customer's full name", min_length=2)
    email: EmailStr = Field(description="Customer's valid email address")
    phone: str = Field(description="Customer's contact number")
    product_name: str = Field(description="One product from the SmartMart demo catalogue")
    quantity: float = Field(description="Quantity in the product's listed unit", gt=0)


class OrderRequestCheck(BaseModel):
    complete: bool = Field(
        description="True only when customer name, email, phone, product and positive quantity are all present"
    )
    order: Optional[SupermarketOrder] = Field(default=None)


SALES_PROMPT = """You are the SmartMart AI Customer Support and Order Intake agent.
Use get_product_details for product facts and search_smartmart_faq for demo policies.
Never invent prices, stock, delivery promises, payment status, discounts or return policies.
The local catalogue is sample data, not live inventory.
For an order request, collect the customer's full name, email, phone, exact catalogue product and quantity.
Ask only for missing details. Do not claim an order is complete; explain that the Owner must approve the demo request.
Do not reveal private customer data. Keep replies under 80 words."""

sales_agent = create_agent(
    model=llm,
    tools=[get_product_details, search_smartmart_faq],
    system_prompt=SALES_PROMPT,
)
checker = llm.with_structured_output(OrderRequestCheck, method="json_schema")


def sales(state: dict) -> dict:
    """Answer a customer question and extract an order only when all fields are present."""
    result = sales_agent.invoke(
        {"messages": [{"role": "user", "content": state["message"]}]}
    )
    update = {
        "reply": result["messages"][-1].content,
        "done": state.get("done", []) + ["sales"],
    }
    try:
        check = checker.invoke(state["message"])
        if check and check.complete and check.order:
            order = check.order.model_dump()
            requested_name = order["product_name"].strip().lower()
            product_key = next(
                (name for name in PRODUCTS if name.lower() == requested_name),
                None,
            )
            if product_key is None:
                update["reply"] = (
                    f"That product is not in the demo catalogue. Available products: "
                    f"{', '.join(PRODUCTS)}. Please choose one of these."
                )
            else:
                product = PRODUCTS[product_key]
                quantity = float(order["quantity"])
                if quantity > product["stock"]:
                    update["reply"] = (
                        f"Only {product['stock']:g} {product['unit']} of {product_key} "
                        "are listed in the demo catalogue. Please request a smaller quantity."
                    )
                else:
                    order["product_name"] = product_key
                    order["quantity"] = quantity
                    order["unit"] = product["unit"]
                    order["unit_price"] = product["price"]
                    order["total"] = round(product["price"] * quantity, 2)
                    update["order"] = order
                    update["reply"] = (
                        f"I've prepared a demo request for {order['customer_name']}: "
                        f"{quantity:g} {product['unit']} {product_key}, total Rs {order['total']:.2f}. "
                        "The request requires Owner approval before it is saved."
                    )
    except Exception as exc:
        log.warning("structured order extraction unavailable: %s", type(exc).__name__)
    log.info("sales completed; structured order=%s", bool(update.get("order")))
    return update


def marketing(state: dict) -> dict:
    """Draft a promotional post only for the demo Owner role."""
    post = llm.invoke([
        (
            "system",
            "You write a short, friendly promotional post for SmartMart supermarket. "
            "Never invent prices, discounts, stock, delivery promises or offers. "
            "Use only facts explicitly supplied in the Owner's request or the demo catalogue. "
            "Keep it under 45 words and label it as a draft for review.",
        ),
        ("human", state["message"]),
    ]).content
    log.info("SmartMart marketing draft created")
    return {
        "post": post,
        "reply": "Promotion draft for Owner review:\n" + post,
        "done": state.get("done", []) + ["marketing"],
    }


def owner_approval(state: dict) -> dict:
    """Pause execution until the Owner approves or rejects the demo order."""
    decision = interrupt({
        "question": "Approve this demo SmartMart order request?",
        "order": state["order"],
    })
    approved = str(decision).strip().lower() in ("yes", "y", "approve")
    log.info("owner approval decision=%s", approved)
    return {"approved": approved}


def operations(state: dict) -> dict:
    """Save only after the approval interrupt resumes with an affirmative decision."""
    order = state["order"]
    save_order_request_csv(order)
    receipt = (
        "SMARTMART AI — DEMO ORDER REQUEST\n"
        f"Customer: {order['customer_name']}\n"
        f"Product: {order['product_name']} ({order['quantity']:g} {order['unit']})\n"
        f"Unit price: Rs {order['unit_price']:.2f}\n"
        f"Demo total: Rs {order['total']:.2f}"
    )
    log.info("approved demo order request saved")
    return {
        "invoice": receipt,
        "reply": (
            "Owner approved the demo request.\n" + receipt +
            "\nNote: this is a CSV demo record, not a live order or payment."
        ),
        "done": state.get("done", []) + ["operations"],
    }


def decline(state: dict) -> dict:
    log.info("SmartMart demo order request declined")
    return {
        "reply": "The Owner did not approve this request. No demo order record was saved.",
        "done": state.get("done", []) + ["decline"],
    }
