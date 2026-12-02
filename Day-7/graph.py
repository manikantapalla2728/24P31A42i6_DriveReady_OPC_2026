"""
graph.py - state, nodes and the owner-approval step.

    START -> sales -> owner_approval --yes--> operations -> END
                                     --no---> decline    -> END

Sales & Support prepares a checked draft order. The owner decides (the graph PAUSES with interrupt()).
Operations saves only after a yes. There is no road to saving except through the owner.

(File 2 of the Day 7 project: tools.py, graph.py, app.py.)
"""

import re
import unicodedata
from functools import lru_cache
from typing import Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field, field_validator
from typing_extensions import TypedDict

from tools import MENU, get_llm, save_order


# --------------------------------------------------------------------------- #
# The hand-off: a CHECKED order (Pydantic) crosses from Sales to Operations
# --------------------------------------------------------------------------- #
class Order(BaseModel):
    """A cake order taken from a customer's message."""

    name: str = Field(description="Customer's first name, letters only")
    item: Literal["plum cake", "chocolate cake", "cupcake"] = Field(description="Menu item")
    qty: int = Field(description="How many", ge=1, le=200)
    date: str = Field(description="Pickup date as the customer said it")
    eggless: bool = Field(description="True if the customer asked for eggless")

    @field_validator("name")
    @classmethod
    def name_must_be_a_name(cls, value: str) -> str:
        """Letters (any language), spaces, dots, hyphens and apostrophes only: '0543' is not a name."""
        value = value.strip()
        allowed = lambda ch: unicodedata.category(ch)[0] in ("L", "M") or ch in " .'-"
        if not (2 <= len(value) <= 40) or not unicodedata.category(value[0]).startswith("L") \
                or not all(allowed(ch) for ch in value):
            raise ValueError("name must be 2-40 letters (no digits or symbols)")
        return value.title()

    @field_validator("date")
    @classmethod
    def date_must_be_present(cls, value: str) -> str:
        value = value.strip()
        if not (2 <= len(value) <= 40):
            raise ValueError("pickup date is missing or too long")
        return value


class BakeryState(TypedDict, total=False):  # total=False: keys are filled in later, step by step
    message: str    # from the customer
    order: dict     # written by Sales & Support: name, item, qty, date, eggless, total
    approved: bool  # written by the owner-approval step
    reply: str      # written by Operations (or the decline step)


# --------------------------------------------------------------------------- #
# Two ways to read a message into an Order
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _llm_extractor():
    return get_llm().with_structured_output(Order)


def extract_with_llm(message: str) -> Order:
    """The real Sales step: the model fills the Order form; Pydantic checks every field."""
    return _llm_extractor().invoke(message)


_OFFLINE_PATTERN = re.compile(
    r"i'?m\s+(?P<name>\w+),?\s+(?P<qty>\d+)\s+(?P<eggless>eggless\s+)?(?P<item>[a-z ]+?)s?\s+for\s+(?P<date>.+)",
    re.IGNORECASE,
)


def offline_extract(message: str) -> Order:
    """A tiny rule-based reader for 'I'm Ravi, 2 eggless plum cakes for 24 Dec' (no API key needed).

    It lets demos and tests run anywhere. The same Pydantic checks apply, so a donut, 0 cupcakes or
    the 'name' 0543 are still rejected.
    """
    match = _OFFLINE_PATTERN.search(message.strip())
    if not match:
        raise ValueError("could not find name, quantity, item and date in this message")
    return Order(
        name=match["name"],
        item=match["item"].strip().lower(),
        qty=int(match["qty"]),
        date=match["date"],
        eggless=bool(match["eggless"]),
    )


# --------------------------------------------------------------------------- #
# The graph
# --------------------------------------------------------------------------- #
def is_yes(decision) -> bool:
    """Only a clear yes approves. Anything unclear counts as no (the safe default)."""
    return str(decision).strip().lower().rstrip(".!") in ("yes", "y")


def build_graph(extract=None, save=None, checkpointer=None, broken: bool = False):
    """Build the approval graph.

    extract      function(message) -> Order        (default: the model)
    save         function(order_dict) -> None      (default: tools.save_order -> data/orders.csv)
    checkpointer where paused runs are stored      (default: InMemorySaver)
    broken       True = the 'break it on purpose' version: saving placed BEFORE interrupt()
    """
    extract = extract or extract_with_llm
    save = save or save_order

    def sales(state: BakeryState) -> dict:                 # Sales & Support: prepare a draft
        order = extract(state["message"])
        return {"order": {**order.model_dump(), "total": MENU[order.item] * order.qty}}

    def owner_approval(state: BakeryState) -> dict:        # pause and ask the owner
        if broken:
            save(state["order"])                           # BUG: runs before the pause AND again on resume
        decision = interrupt({"question": "Approve this order?", "order": state["order"]})
        return {"approved": is_yes(decision)}

    def operations(state: BakeryState) -> dict:            # Operations: save only after a yes
        o = state["order"]
        if not broken:
            save(o)                                        # its own node, AFTER the interrupt
        return {"reply": f"Confirmed, {o['name']}! {o['qty']} x {o['item']} for {o['date']}, Rs {o['total']}."}

    def decline(state: BakeryState) -> dict:
        return {"reply": "Sorry, we can't confirm this order right now. The owner will contact you shortly."}

    def after_approval(state: BakeryState) -> str:
        return "operations" if state.get("approved") else "decline"

    builder = StateGraph(BakeryState)
    builder.add_node("sales", sales)
    builder.add_node("owner_approval", owner_approval)
    builder.add_node("operations", operations)
    builder.add_node("decline", decline)
    builder.add_edge(START, "sales")
    builder.add_edge("sales", "owner_approval")
    builder.add_conditional_edges(
        "owner_approval", after_approval, {"operations": "operations", "decline": "decline"}
    )
    builder.add_edge("operations", END)
    builder.add_edge("decline", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


# The graph used by app.py (importing this file needs no API key; the model is created on first use)
graph = build_graph()
