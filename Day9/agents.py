
import logging
from typing import Literal, Optional

from pydantic import BaseModel, Field, EmailStr
from langchain.agents import create_agent
from langgraph.types import interrupt

from tools import (
    llm,
    get_product_details,
    check_inventory,
    search_smartmart_faq,
    save_customer_request_csv,
)

log = logging.getLogger("smartmart")


class CustomerRequest(BaseModel):
    name: str = Field(description="Customer's full name", min_length=2)
    email: EmailStr
    phone: str
    product: str = Field(description="Requested product name", min_length=1)
    quantity: int = Field(description="Requested quantity", gt=0)


class CustomerRequestCheck(BaseModel):
    complete: bool = Field(
        description=(
            "True only when the customer's name, email, phone, "
            "product and quantity are all available"
        )
    )
    customer: Optional[CustomerRequest] = Field(default=None)


SALES_PROMPT = """
You are the SmartMart AI Sales and Customer Support agent.

Use get_product_details, check_inventory and search_smartmart_faq
for verified product, inventory and store information.

Never invent product prices, stock quantities, discounts or policies.
If a customer wants to request a product, collect their full name,
email, phone, product name and quantity. Ask only for missing details.

Do not claim an order or purchase is complete.
Explain that an Owner approval is required before the demo request
can be processed.

Keep replies under 70 words.
Never reveal another customer's private data.
"""

sales_agent = create_agent(
    model=llm,
    tools=[
        get_product_details,
        check_inventory,
        search_smartmart_faq,
    ],
    system_prompt=SALES_PROMPT,
)

checker = llm.with_structured_output(
    CustomerRequestCheck,
    method="json_schema",
)


def sales(state: dict) -> dict:
    result = sales_agent.invoke(
        {
            "messages": [
                {"role": "user", "content": state["message"]}
            ]
        }
    )

    update = {
        "reply": result["messages"][-1].content,
        "done": state.get("done", []) + ["sales"],
    }

    try:
        check = checker.invoke(state["message"])

        if check and check.complete and check.customer:
            customer = check.customer.model_dump()
            update["customer"] = customer

    except Exception as exc:
        log.warning(
            "Customer request extraction unavailable: %s",
            type(exc).__name__,
        )

    log.info(
        "Sales completed; structured customer request=%s",
        bool(update.get("customer")),
    )
    return update


def marketing(state: dict) -> dict:
    post = llm.invoke(
        [
            (
                "system",
                "You write a short, friendly promotional post for "
                "SmartMart. Never invent prices, discounts, stock "
                "availability or offers. Use only information supplied "
                "in the owner's request or verified store facts. "
                "Keep it under 45 words.",
            ),
            ("human", state["message"]),
        ]
    ).content

    log.info("Marketing draft created")

    return {
        "post": post,
        "reply": "Draft for Owner review:\n" + post,
        "done": state.get("done", []) + ["marketing"],
    }


def owner_approval(state: dict) -> dict:
    decision = interrupt(
        {
            "question": "Approve this demo customer request?",
            "customer": state["customer"],
        }
    )

    approved = (
        str(decision).strip().lower()
        in ("yes", "y", "approve")
    )

    log.info("Owner approval decision=%s", approved)
    return {"approved": approved}


def operations(state: dict) -> dict:
    customer = state["customer"]

    save_customer_request_csv(customer)

    receipt = (
        "SMARTMART AI — DEMO CUSTOMER REQUEST\n"
        f"Customer: {customer['name']}\n"
        f"Product: {customer['product']}\n"
        f"Quantity: {customer['quantity']}"
    )

    log.info("Approved demo customer request saved")

    return {
        "invoice": receipt,
        "reply": (
            "Owner approved the demo request.\n"
            + receipt
            + "\nNote: this example writes to CSV, "
              "not the live SmartMart database."
        ),
        "done": state.get("done", []) + ["operations"],
    }


def decline(state: dict) -> dict:
    log.info("Customer request declined")

    return {
        "reply": (
            "The Owner did not approve this request. "
            "No demo customer record was saved."
        )
    }
