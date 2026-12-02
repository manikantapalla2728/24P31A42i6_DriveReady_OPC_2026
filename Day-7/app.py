"""
app.py - run it from the terminal:  python app.py

The customer writes a message. The graph prepares the order and PAUSES. You are the owner: type yes or no.
Only a yes saves the order to data/orders.csv.

(File 3 of the Day 7 project: tools.py, graph.py, app.py.)
"""

import uuid

from langgraph.types import Command

from graph import graph as default_graph


def describe_order(order: dict) -> str:
    """One clear line for the owner: who, what, how many, when, how much."""
    return (f"{order['name']} · {order['qty']} x {order['item']} · {order['date']} · "
            f"eggless={order['eggless']} · Rs {order['total']}")


def handle_message(graph, message: str, ask_owner=None, say=print) -> str:
    """Run one customer message through the graph and return the reply.

    ask_owner is a function that returns the owner's answer (input() in the terminal; tests pass a stub).
    """
    ask_owner = ask_owner or input
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}      # one thread per order
    result = graph.invoke({"message": message}, config)              # runs until the interrupt, then stops
    if "__interrupt__" in result:
        order = result["__interrupt__"][0].value["order"]
        say(f"OWNER, approve? {describe_order(order)}")
        answer = ask_owner("yes / no: ")
        result = graph.invoke(Command(resume=answer), config)        # same config = same thread
    return result["reply"]


def run_app(graph=default_graph) -> None:
    while True:
        message = input("\nCustomer (or 'quit'): ").strip()
        if message.lower() == "quit":
            break
        if not message:
            continue
        try:
            print("Bot:", handle_message(graph, message))
        except Exception as error:  # the customer sees a polite line; the error is for you, the developer
            print("Bot: Sorry, I couldn't read that order. Please send name, item, quantity and date.")
            print("   (developer log:", error, ")")


if __name__ == "__main__":
    run_app()
