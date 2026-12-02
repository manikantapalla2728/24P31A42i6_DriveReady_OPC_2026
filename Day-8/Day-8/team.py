import json, logging
from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from tools import llm
from agents import sales, marketing, owner_approval, operations, decline
from checks import rule_next, safe_choice

log = logging.getLogger("team")


class TeamState(TypedDict, total=False):
    message: str
    reply: str
    order: dict
    approved: bool
    invoice: str
    post: str
    done: list
    next: str


class Decision(BaseModel):
    next: Literal["marketing", "sales", "operations", "FINISH"]
    reason: str = Field(description="One short reason")


SUPERVISOR_PROMPT = """You manage the Sweet Crumbs team. Choose who works next.
- marketing: the OWNER asks for a post, offer or promotion text (messages starting "Owner:").
- sales: a CUSTOMER asks a question or wants to order.
- operations: a complete order exists (has_order is true) and hasn't been processed.
- FINISH: the request has been fully handled.
Each worker acts at most once per request."""

decider = llm.with_structured_output(Decision)


def supervisor(state: TeamState) -> dict:
    ruled = rule_next(state)                      # code decides the clear cases
    if ruled:
        nxt, why = ruled
    else:                                         # the model only decides what is left (owner messages)
        summary = {"message": state["message"], "done": state.get("done", []), "has_order": "order" in state}
        d = decider.invoke([("system", SUPERVISOR_PROMPT), ("human", json.dumps(summary))])
        nxt, why = safe_choice(d.next, state), d.reason
    log.info("supervisor -> %s (%s)", nxt, why)
    return {"next": nxt}


def route(state: TeamState) -> str:
    return state["next"]


def after_approval(state: TeamState) -> str:
    return "operations" if state["approved"] else "decline"


builder = StateGraph(TeamState)
for name, fn in [("supervisor", supervisor), ("sales", sales), ("marketing", marketing),
                 ("owner_approval", owner_approval), ("operations", operations), ("decline", decline)]:
    builder.add_node(name, fn)
builder.add_edge(START, "supervisor")
builder.add_conditional_edges("supervisor", route, {
    "sales": "sales", "marketing": "marketing",
    "operations": "owner_approval",               # operations ALWAYS goes through the owner
    "FINISH": END})
builder.add_conditional_edges("owner_approval", after_approval,
                              {"operations": "operations", "decline": "decline"})
for name in ["sales", "marketing", "operations", "decline"]:
    builder.add_edge(name, "supervisor")          # everyone reports back
graph = builder.compile(checkpointer=InMemorySaver())
