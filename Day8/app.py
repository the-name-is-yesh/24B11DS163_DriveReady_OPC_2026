import logging
import uuid

from langgraph.types import Command
from langgraph.errors import GraphRecursionError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("smartmart.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)

from team import graph


print(
    "SMARTMART AI Day 8 — ask a product question, use 'Owner:' to draft a demo "
    "promotion, or type 'quit'."
)
print("Reminder: the Owner: prefix is a local demo shortcut, not real authentication.")

while True:
    msg = input("\n> ").strip()
    if msg.lower() == "quit":
        break
    if not msg:
        print("SMARTMART: Please enter a message.")
        continue

    # CLI demo only: this prefix simulates an Owner role and is not secure.
    caller_role = "owner" if msg.lower().startswith("owner:") else "customer"
    if caller_role == "owner":
        msg = msg.split(":", 1)[1].strip()
    if not msg:
        print("SMARTMART: Please enter a request after 'Owner:'.")
        continue

    config = {
        "configurable": {"thread_id": str(uuid.uuid4())},
        "recursion_limit": 12,
    }

    try:
        result = graph.invoke(
            {"message": msg, "done": [], "caller_role": caller_role},
            config,
        )
        if "__interrupt__" in result:
            order = result["__interrupt__"][0].value["order"]
            print("\nOWNER APPROVAL REQUIRED")
            print(f"Customer : {order['customer_name']}")
            print(f"Product  : {order['product_name']}")
            print(f"Quantity : {order['quantity']:g} {order['unit']}")
            print(f"Unit price: Rs {order['unit_price']:.2f}")
            print(f"Demo total: Rs {order['total']:.2f}")
            result = graph.invoke(
                Command(resume=input("Approve this demo order? yes / no: ").strip()),
                config,
            )
        print("SMARTMART:", result.get("reply", "Request completed."))
    except GraphRecursionError:
        print("SMARTMART: Workflow exceeded its step limit. No success should be assumed; inspect smartmart.log.")
    except Exception as exc:
        logging.getLogger("smartmart").exception("request failed")
        print(
            f"SMARTMART: Request failed ({type(exc).__name__}). "
            "Check required fields, API configuration and smartmart.log."
        )
