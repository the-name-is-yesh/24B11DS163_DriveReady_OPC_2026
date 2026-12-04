from typing import TypedDict
from pydantic import BaseModel, Field, EmailStr
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt
from tools import llm, PRODUCTS, save_order_request_csv


class SupermarketOrder(BaseModel):
    """Validated details extracted from a prospective customer's supermarket order."""
    customer_name: str = Field(description="Customer's full name", min_length=2)
    email: EmailStr = Field(description="Customer's email address")
    phone: str = Field(description="Customer's contact number")
    product_name: str = Field(description="One product from the SmartMart demo catalogue")
    quantity: float = Field(description="Quantity to order, in the product's listed unit", gt=0)


class SmartMartState(TypedDict, total=False):
    message: str
    order: dict
    approved: bool
    reply: str


extractor = llm.with_structured_output(SupermarketOrder)


def order_intake(state: SmartMartState) -> dict:
    """Extract and validate order details; do not save anything here."""
    request = extractor.invoke(state["message"])
    data = request.model_dump()

    requested_name = data["product_name"].strip().lower()
    product_key = next(
        (key for key in PRODUCTS if key.lower() == requested_name),
        None,
    )
    if product_key is None:
        available = ", ".join(PRODUCTS)
        raise ValueError(
            f"Product '{data['product_name']}' is not in the demo catalogue. "
            f"Available products: {available}"
        )

    product = PRODUCTS[product_key]
    quantity = float(data["quantity"])
    if quantity > product["stock"]:
        raise ValueError(
            f"Only {product['stock']} {product['unit']} of {product_key} "
            "are currently listed as available in the demo catalogue."
        )

    data["product_name"] = product_key
    data["quantity"] = quantity
    data["unit"] = product["unit"]
    data["unit_price"] = product["price"]
    data["total"] = round(product["price"] * quantity, 2)
    return {"order": data}


def owner_approval(state: SmartMartState) -> dict:
    """Pause the graph until an owner approves or declines the demo order."""
    decision = interrupt({
        "question": "Approve this demo supermarket order request?",
        "order": state["order"],
    })
    approved = str(decision).strip().lower() in ("yes", "y", "approve")
    return {"approved": approved}


def operations(state: SmartMartState) -> dict:
    """Persist only after the owner resumes the graph with an approval."""
    order = state["order"]
    save_order_request_csv(order)
    return {
        "reply": (
            f"Owner-approved demo order saved for {order['customer_name']}: "
            f"{order['quantity']:g} {order['unit']} {order['product_name']} "
            f"for Rs {order['total']:.2f}. This is a CSV demo request, "
            "not a live SmartMart order or payment."
        )
    }


def decline(state: SmartMartState) -> dict:
    return {"reply": "The order request was not approved. No order request was saved."}


def after_approval(state: SmartMartState) -> str:
    return "operations" if state.get("approved") else "decline"


builder = StateGraph(SmartMartState)
for name, fn in [
    ("order_intake", order_intake),
    ("owner_approval", owner_approval),
    ("operations", operations),
    ("decline", decline),
]:
    builder.add_node(name, fn)

builder.add_edge(START, "order_intake")
builder.add_edge("order_intake", "owner_approval")
builder.add_conditional_edges(
    "owner_approval",
    after_approval,
    {"operations": "operations", "decline": "decline"},
)
builder.add_edge("operations", END)
builder.add_edge("decline", END)

graph = builder.compile(checkpointer=InMemorySaver())
