import logging, uuid
from langgraph.types import Command
from langgraph.errors import GraphRecursionError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler("team.log", encoding="utf-8"), logging.StreamHandler()])
from team import graph


def handle(msg: str, ask_owner=input) -> str:
    """Run one request through the team. ask_owner(prompt) returns the owner's answer."""
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 15}
    try:
        result = graph.invoke({"message": msg, "done": []}, config)
        if "__interrupt__" in result:
            o = result["__interrupt__"][0].value["order"]
            print(f"OWNER, approve? {o['name']} · {o['qty']} x {o['item']} · {o['date']} · "
                  f"eggless={o['eggless']} · Rs {o['total']}")
            result = graph.invoke(Command(resume=ask_owner("yes / no: ")), config)
        return result.get("reply", "Sorry, I couldn't help with that. The owner will reply personally.")
    except GraphRecursionError:
        return "Sorry, that took longer than expected. The owner will reply personally."
    except Exception:
        logging.getLogger("team").exception("error")
        return "Sorry, something went wrong. Please try again."


if __name__ == "__main__":
    print("Type a customer message, or start with 'Owner:' for owner requests. 'quit' to stop.")
    while True:
        msg = input("\n> ").strip()
        if msg.lower() == "quit":
            break
        if msg:
            print("Bot:", handle(msg))
