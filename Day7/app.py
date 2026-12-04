import uuid
from langgraph.types import Command
from graph import graph

print("SMARTMART AI - Day 7: Owner approval for a demo supermarket order")
print("Type a customer order request, or 'quit' to exit.")

while True:
    msg = input("\nCustomer order message: ").strip()
    if msg.lower() == "quit":
        break
    if not msg:
        print("SMARTMART: Please enter an order request.")
        continue

    # Each request gets its own thread; the same config is reused to resume approval.
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    try:
        result = graph.invoke({"message": msg}, config)

        if "__interrupt__" in result:
            interrupt_value = result["__interrupt__"][0].value
            order = interrupt_value["order"]
            print("\nOWNER APPROVAL REQUIRED")
            print(f"Customer : {order['customer_name']}")
            print(f"Product  : {order['product_name']}")
            print(f"Quantity : {order['quantity']} {order['unit']}")
            print(f"Unit price: Rs {order['unit_price']:.2f}")
            print(f"Total    : Rs {order['total']:.2f}")
            answer = input("Approve this demo order? yes / no: ").strip()
            result = graph.invoke(Command(resume=answer), config)

        print("SMARTMART:", result.get("reply", "Request completed."))
    except Exception as exc:
        print("SMARTMART: Could not process this request.")
        print("Check that the request includes customer details, a supported product, and a valid quantity.")
        print("Technical detail:", type(exc).__name__, str(exc))
