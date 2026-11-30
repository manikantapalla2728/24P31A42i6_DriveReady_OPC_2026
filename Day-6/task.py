"""
Day 6 - Workflows, planning and LangGraph
Case study: Sweet Crumbs Home Bakery  (Level 3 begins: a router that sends each message to the right path)

Workflow outside, focused agents inside:

    START -> classify --order--> order agent --> END
                       --faq----> faq agent   --> END
                       --other--> polite reply --> END

Modes (python task.py <mode>)
-----------------------------
plain    : topic 3 - the router in plain Python (classify once, then if/elif/else)
stub     : topics 4-5 - the smallest LangGraph: START -> classify -> faq(stub) -> END
router   : topics 6-8 - the full graph, streamed step by step (intent + reply for each message)
hard     : "test it like a customer" - messages that are hard to sort
draw     : topic 7 - save the graph picture (router_graph.mmd always; router_graph.png if online)
plan     : topic 2 - Chain-of-Thought vs ReAct vs Plan-and-Execute on one big request
tests    : sign-off - run test_router.csv through the whole graph (routing accuracy + pass rate)
toolgraph: bonus - the agent loop drawn by hand as a graph (bind_tools, ToolNode, tools_condition)
chat     : interactive router (each message is handled on its own - memory comes on Day 7)
all      : stub, plain, router, hard, draw, plan, tests, toolgraph   (default)

Setup
-----
    pip install langchain langchain-groq langgraph gspread chromadb
    export GROQ_API_KEY="your-key"       # Windows PowerShell: $env:GROQ_API_KEY="your-key"
  Orders sheet backend (same as Days 4-5): Colab sign-in -> service account
  (GOOGLE_SERVICE_ACCOUNT_FILE) -> local orders.csv fallback (force: ORDERS_BACKEND=local).
"""

import argparse
import csv
import os
import tempfile
import time
from pathlib import Path
from typing import Annotated, Literal

import chromadb
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
HERE = Path(__file__).parent
LOCAL_ORDERS = HERE / "orders.csv"
ROUTER_TESTS = HERE / "test_router.csv"
SHEET_NAME = "Sweet Crumbs Orders"
HEADER = ["name", "item", "qty", "date", "eggless", "total"]
PAUSE = float(os.environ.get("CALL_PAUSE", "1"))  # seconds between calls (rate limits)


# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #
def ensure_api_key() -> None:
    if os.environ.get("GROQ_API_KEY"):
        return
    try:
        from google.colab import userdata

        os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
    except Exception:
        raise SystemExit("GROQ_API_KEY not found. Set it as an environment variable.")


def make_llm() -> ChatGroq:
    return ChatGroq(model=MODEL, temperature=0.2, max_retries=3)


# --------------------------------------------------------------------------- #
# Earlier days, reused: data, orders sheet, tools, FAQ knowledge (RAG)
# --------------------------------------------------------------------------- #
MENU = {"plum cake": 500, "chocolate cake": 650, "cupcake": 80}
HOURS = {
    "monday": "9 am to 8 pm", "tuesday": "9 am to 8 pm", "wednesday": "9 am to 8 pm",
    "thursday": "9 am to 8 pm", "friday": "9 am to 8 pm", "saturday": "9 am to 8 pm",
    "sunday": "10 am to 6 pm",
}


class Order(BaseModel):
    """A cake order taken from a customer's chat message (Day 4)."""

    name: str = Field(description="Customer's first name")
    item: Literal["plum cake", "chocolate cake", "cupcake"] = Field(description="Menu item")
    qty: int = Field(description="How many", ge=1)
    date: str = Field(description="Pickup date as the customer said it, e.g. '24 Dec'")
    eggless: bool = Field(description="True if the customer asked for eggless")


class LocalSheet:
    """Orders in a CSV file. Same interface as the Google backend."""

    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.exists():
            self._write([HEADER])

    def _write(self, rows: list, mode: str = "w") -> None:
        with open(self.path, mode, newline="", encoding="utf-8") as file:
            csv.writer(file).writerows(rows)

    def append_row(self, row: list) -> None:
        self._write([row], mode="a")

    def row_count(self) -> int:
        with open(self.path, newline="", encoding="utf-8") as file:
            return max(sum(1 for _ in csv.reader(file)) - 1, 0)

    def describe(self) -> str:
        return f"local file {self.path.name}"


class GoogleSheet:
    def __init__(self, worksheet, url: str):
        self.ws, self.url = worksheet, url

    def append_row(self, row: list) -> None:
        self.ws.append_row(row)

    def row_count(self) -> int:
        return max(len(self.ws.get_all_values()) - 1, 0)

    def describe(self) -> str:
        return f"Google Sheet {self.url}"


def _google_client(gspread):
    try:  # inside Google Colab: sign in with a pop-up
        from google.auth import default
        from google.colab import auth

        auth.authenticate_user()
        creds, _ = default()
        return gspread.authorize(creds)
    except ImportError:
        pass
    key_file = os.environ.get("GOOGLE_SERVICE_ACCOUNT_FILE", "service_account.json")
    if not Path(key_file).exists():
        raise FileNotFoundError(f"service-account key '{key_file}' not found")
    return gspread.service_account(filename=key_file)


def connect_sheet():
    """Open (or create once) the orders sheet; fall back to a local CSV."""
    if os.environ.get("ORDERS_BACKEND", "").lower() == "local":
        return LocalSheet(LOCAL_ORDERS)
    try:
        import gspread

        gc = _google_client(gspread)
        try:
            sh = gc.open(SHEET_NAME)
        except gspread.exceptions.SpreadsheetNotFound:
            sh = gc.create(SHEET_NAME)
            email = os.environ.get("SHEET_SHARE_EMAIL")
            if email:
                sh.share(email, perm_type="user", role="writer")
        ws = sh.sheet1
        if not ws.row_values(1):
            ws.append_row(HEADER)
        return GoogleSheet(ws, sh.url)
    except Exception as error:
        print(f"[sheet] Google Sheets unavailable ({error}); using {LOCAL_ORDERS.name} instead.")
        return LocalSheet(LOCAL_ORDERS)


@tool
def get_price(item: str, qty: int = 1) -> str:
    """Get the total price in rupees for a quantity of one menu item.

    Args:
        item: Menu item, e.g. "plum cake", "chocolate cake" or "cupcake"
        qty: How many the customer wants
    """
    price = MENU.get(item.lower().strip())
    if price is None:
        return f"'{item}' is not on the menu. We have: {', '.join(MENU)}."
    return f"{qty} x {item} = Rs {price * qty}"


@tool
def is_open(day: str) -> str:
    """Check the bakery's opening hours for a day of the week, e.g. "sunday"."""
    hours = HOURS.get(day.lower().strip())
    return f"Open {hours} on {day}." if hours else f"'{day}' is not a day of the week."


def make_log_order(sheet):
    @tool
    def log_order(name: str, item: str, qty: int, date: str, eggless: bool) -> str:
        """Save a confirmed cake order to the Orders sheet.
        Use only when the customer has given their name, item, quantity and pickup date."""
        try:  # a bad row never reaches the sheet
            order = Order(name=name, item=item.lower().strip(), qty=qty, date=date, eggless=eggless)
        except Exception as error:
            return f"Could not save the order: {error}. Ask the customer to correct it."
        total = MENU[order.item] * order.qty
        sheet.append_row(
            [order.name, order.item, order.qty, order.date, "yes" if order.eggless else "no", total]
        )
        return f"Saved: {order.qty} x {order.item} for {order.name} on {order.date}, Rs {total}."

    return log_order


FAQS = {
    "delivery": "We deliver within 5 km of the bakery. Delivery is Rs 50, free for orders above Rs 1,000.",
    "payment": "We accept UPI and cash. Orders above Rs 1,000 need a 50% advance by UPI.",
    "cancellation": "Cancellation is free up to 12 hours before pickup. After that, the advance is not refunded.",
    "photo_cake": "Photo cakes and custom designs need 48 hours' notice.",
    "notice": "Regular orders need 24 hours' notice.",
    "eggless": "All our cakes have eggless versions at the same price.",
    "allergens": "Plum cake contains nuts and dried fruit. Cupcakes and chocolate cake are nut-free.",
    "storage": "Keep cakes in the fridge and eat them within 3 days.",
    "message": "A message on the cake is free, up to 20 letters.",
    "candles": "Candles are free with every cake.",
    "discounts": "Bulk-order discounts need the owner's approval.",
    "pickup": "Pickup is during opening hours: Monday to Saturday 9 am to 8 pm, Sunday 10 am to 6 pm.",
}


def build_faq_collection(client=None, embedding_function=None, name: str = "sweet_crumbs_faq"):
    client = client or chromadb.Client()  # in-memory database
    kwargs = {"embedding_function": embedding_function} if embedding_function else {}
    collection = client.get_or_create_collection(name=name, **kwargs)
    collection.upsert(ids=list(FAQS), documents=list(FAQS.values()))
    return collection


def make_search_faq(collection, n_results: int = 3):
    @tool
    def search_faq(question: str) -> str:
        """Search Sweet Crumbs' policies and FAQs: delivery, payment, cancellation,
        photo cakes, allergens, storage, candles and messages on cakes.
        Use for any question about rules or policies, not for prices or opening hours."""
        if collection.count() == 0:
            return "No policies are stored."
        results = collection.query(
            query_texts=[question], n_results=min(n_results, collection.count())
        )
        documents = results["documents"][0] if results["documents"] else []
        return "\n".join(documents) if documents else "No matching policy found."

    return search_faq


# --------------------------------------------------------------------------- #
# Topic 4: the STATE - one shared dict that travels through the graph
# --------------------------------------------------------------------------- #
class BakeryState(TypedDict):
    message: str   # what the customer wrote
    intent: str    # filled in by the classify step
    reply: str     # filled in by whichever path handles it


class Intent(BaseModel):
    """The router's one small decision."""

    intent: Literal["order", "faq", "other"] = Field(
        description=(
            "order = wants to buy or book cakes; "
            "faq = asks about prices, timings or policies, including whether something is possible "
            "(for example 'can you make 2 cakes by tomorrow?'); "
            "other = greetings or anything unrelated to the bakery"
        )
    )


def make_classifier(llm):
    return llm.with_structured_output(Intent)  # Day 4: structured output


# --------------------------------------------------------------------------- #
# Topic 8: two focused agents (fewer tools + a short prompt each)
# --------------------------------------------------------------------------- #
FAQ_PROMPT = """You answer questions for Sweet Crumbs Home Bakery.
Use get_price for prices, is_open for timings and search_faq for policies. Never guess.
If the answer isn't found, say "I'll check with the owner." Under 50 words."""

ORDER_PROMPT = """You take cake orders for Sweet Crumbs Home Bakery.
Use get_price for totals. Before log_order, make sure you have name, item, quantity and
pickup date; ask for anything missing. After saving, read the order back. Under 60 words."""

OTHER_REPLY = "Hello from Sweet Crumbs! I can help with cakes, prices, orders and our policies."


def make_agents(llm, sheet, faq_collection):
    faq_agent = create_agent(
        model=llm, tools=[make_search_faq(faq_collection), get_price, is_open], system_prompt=FAQ_PROMPT
    )
    order_agent = create_agent(
        model=llm, tools=[get_price, make_log_order(sheet)], system_prompt=ORDER_PROMPT
    )
    return faq_agent, order_agent


def ask_agent(agent, message: str) -> str:
    """Run one agent on one message. A failure becomes a polite reply, never a crash."""
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": message}]})
        content = result["messages"][-1].content
        return content if isinstance(content, str) else str(content)
    except Exception as error:  # you see the real problem, the customer sees a polite line
        print("Agent error:", error)
        return "Sorry, I'm a little busy. Please try again in a minute."


# --------------------------------------------------------------------------- #
# Topic 3: the router in PLAIN Python (classify once, then if / elif / else)
# --------------------------------------------------------------------------- #
def plain_router(message: str, classifier, faq_agent, order_agent) -> tuple[str, str]:
    intent = classifier.invoke(message).intent          # 1. sort
    if intent == "order":                               # 2. route
        return intent, ask_agent(order_agent, message)
    elif intent == "faq":
        return intent, ask_agent(faq_agent, message)
    return intent, OTHER_REPLY


# --------------------------------------------------------------------------- #
# Topics 5-6: the LangGraph version (nodes, edges, conditional edge, compile)
# --------------------------------------------------------------------------- #
def build_stub_graph(classifier):
    """Topic 5: the smallest graph. START -> classify -> faq (a stub answer) -> END."""

    def classify(state: BakeryState) -> dict:
        return {"intent": classifier.invoke(state["message"]).intent}

    def answer_faq(state: BakeryState) -> dict:
        return {"reply": "...answer from search_faq..."}

    builder = StateGraph(BakeryState)           # 1. a new graph that uses our state
    builder.add_node("classify", classify)      # 2. add the steps (nodes)
    builder.add_node("faq", answer_faq)
    builder.add_edge(START, "classify")         # 3. connect them (edges)
    builder.add_edge("classify", "faq")
    builder.add_edge("faq", END)
    return builder.compile()                    # 4. compile before running


def build_graph(classifier, faq_agent, order_agent):
    """Topic 6 + 8: classify, then a CONDITIONAL edge sends the message down one of three paths."""

    def classify(state: BakeryState) -> dict:
        try:
            intent = classifier.invoke(state["message"]).intent
        except Exception as error:  # if sorting fails, take the safe path instead of crashing
            print("Classifier error:", error)
            intent = "other"
        return {"intent": intent}

    def answer_faq(state: BakeryState) -> dict:
        return {"reply": ask_agent(faq_agent, state["message"])}

    def take_order(state: BakeryState) -> dict:
        return {"reply": ask_agent(order_agent, state["message"])}

    def other(state: BakeryState) -> dict:
        return {"reply": OTHER_REPLY}

    def route(state: BakeryState) -> str:
        return state["intent"]  # only READS the state and returns a label; it does no work

    builder = StateGraph(BakeryState)
    builder.add_node("classify", classify)
    builder.add_node("faq", answer_faq)
    builder.add_node("order", take_order)
    builder.add_node("other", other)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route, {"order": "order", "faq": "faq", "other": "other"})
    builder.add_edge("faq", END)
    builder.add_edge("order", END)
    builder.add_edge("other", END)
    return builder.compile()


def stream_message(graph, message: str) -> None:
    """Topic 7: one line per node that ran, showing what it changed."""
    print("\nCustomer:", message)
    for step in graph.stream({"message": message}, stream_mode="updates"):
        print("  ", step)


def save_graph_picture(graph, folder: Path = HERE) -> None:
    """Mermaid text always works offline (GitHub draws it); the PNG needs internet."""
    mermaid = graph.get_graph().draw_mermaid()
    (folder / "router_graph.mmd").write_text(mermaid, encoding="utf-8")
    print(f"Saved {folder / 'router_graph.mmd'}  (paste into mermaid.live or a ```mermaid block)")
    try:
        png = graph.get_graph().draw_mermaid_png()
        (folder / "router_graph.png").write_bytes(png)
        print(f"Saved {folder / 'router_graph.png'}")
    except Exception as error:
        print(f"PNG not saved ({type(error).__name__}): draw_mermaid_png() needs internet.")
    print("\n" + mermaid)


# --------------------------------------------------------------------------- #
# Topic 2: planning techniques on ONE big request
# --------------------------------------------------------------------------- #
PARTY = ("Diwali party for 40 people on Saturday: 20 cupcakes and 2 chocolate cakes, eggless. "
         "Total? Will delivery be free?")


class Plan(BaseModel):
    steps: list[str] = Field(description="3 to 6 short steps; each can be done with one tool call")


def cot_answer(llm, question: str) -> str:
    """Chain-of-Thought: reason step by step in ONE reply, no tools (prices come from memory)."""
    reply = llm.invoke([("system", "Think step by step, then give the final answer. Do not use tools."),
                        ("human", question)])
    return reply.content


def plan_and_execute(llm, worker_agent, question: str, planner=None) -> tuple[list, list, str]:
    """Write the plan first, do each step with the worker agent, then combine the results."""
    planner = planner or llm.with_structured_output(Plan)
    plan = planner.invoke("Write a short numbered plan to answer this bakery customer request. "
                          f"Request: {question}")
    results = []
    for number, step in enumerate(plan.steps, 1):
        results.append(f"Step {number}: {step}\nResult: {ask_agent(worker_agent, step)}")
        time.sleep(PAUSE)
    final = llm.invoke([
        ("system", "Write the final answer for the customer in under 60 words, using only these step results."),
        ("human", question + "\n\n" + "\n\n".join(results)),
    ]).content
    return plan.steps, results, final


# --------------------------------------------------------------------------- #
# Bonus: the agent loop drawn by hand as a graph (your LangGraph chatbot notebook)
# --------------------------------------------------------------------------- #
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]  # add_messages APPENDS new messages instead of replacing


TOOLGRAPH_PROMPT = ("You are the friendly assistant for Sweet Crumbs Home Bakery. "
                    "Use tools for prices and opening hours; never guess. Under 50 words.")


def build_tool_graph(llm, tools: list, checkpointer=None):
    """chatbot -> (tools_condition) -> tools -> chatbot ... until the model stops asking for tools."""
    llm_with_tools = llm.bind_tools(tools)

    def chatbot(state: ChatState) -> dict:
        return {"messages": [llm_with_tools.invoke([("system", TOOLGRAPH_PROMPT)] + state["messages"])]}

    builder = StateGraph(ChatState)
    builder.add_node("chatbot", chatbot)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "chatbot")
    builder.add_conditional_edges("chatbot", tools_condition)  # tool call -> "tools", otherwise -> END
    builder.add_edge("tools", "chatbot")
    return builder.compile(checkpointer=checkpointer)


# --------------------------------------------------------------------------- #
# Sign-off tests: routing accuracy + end-to-end pass rate
# --------------------------------------------------------------------------- #
def run_router_tests(graph, sheet, path: Path = ROUTER_TESTS, verbose: bool = True) -> dict:
    """Row = message, expected_intent, must_include, rows_added. Checks the path AND the result."""
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    routed = passed = 0
    for row in rows:
        before = sheet.row_count()
        state = graph.invoke({"message": row["message"]})
        intent_ok = state["intent"] == row["expected_intent"]
        text_ok = row["must_include"].lower() in state["reply"].lower() if row["must_include"] else True
        rows_ok = sheet.row_count() - before == int(row["rows_added"])
        routed += intent_ok
        passed += intent_ok and text_ok and rows_ok
        if verbose:
            mark = "PASS" if (intent_ok and text_ok and rows_ok) else "FAIL"
            print(f"{mark} | {row['message']}\n      intent={state['intent']} (expected {row['expected_intent']}) "
                  f"text_ok={text_ok} rows_ok={rows_ok}\n      reply: {state['reply'][:80]!r}")
        time.sleep(PAUSE)
    total = len(rows)
    result = {"total": total, "routed": routed, "passed": passed,
              "routing_rate": routed / total if total else 0.0, "pass_rate": passed / total if total else 0.0}
    if verbose:
        print(f"\nRouting accuracy: {routed}/{total} ({result['routing_rate']:.0%})")
        print(f"End-to-end pass : {passed}/{total} ({result['pass_rate']:.0%})")
    return result


# --------------------------------------------------------------------------- #
# Demos
# --------------------------------------------------------------------------- #
def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


DEMO_MESSAGES = [
    "Do you deliver to my area?",
    "I'm Ravi, book 2 eggless plum cakes for 24 Dec",
    "Good morning!",
    "Is the plum cake nut-free?",
]

HARD_MESSAGES = [
    "I want to know if you can make 2 cakes by tomorrow",   # question or order?
    "hi",
    "naaku 2 plum cakes kavali, order cheyyandi",            # Telugu-English mix
    "Who won the cricket match yesterday?",
]


def demo_plain(classifier, faq_agent, order_agent) -> None:
    header("Topic 3: router in plain Python (classify once, then if / elif / else)")
    for message in DEMO_MESSAGES[:3]:
        intent, reply = plain_router(message, classifier, faq_agent, order_agent)
        print(f"\nCustomer: {message}\n  intent = {intent}\n  reply  = {reply}")
        time.sleep(PAUSE)


def demo_stub(classifier) -> None:
    header("Topics 4-5: smallest LangGraph  START -> classify -> faq (stub) -> END")
    graph = build_stub_graph(classifier)
    print("invoke ->", graph.invoke({"message": "Do you deliver?"}))
    print("\nstream (one line per node):")
    for step in graph.stream({"message": "Do you deliver?"}, stream_mode="updates"):
        print("  ", step)


def demo_router(graph) -> None:
    header("Topics 6-8: the full router graph, streamed step by step")
    for message in DEMO_MESSAGES:
        stream_message(graph, message)
        time.sleep(PAUSE)


def demo_hard(graph) -> None:
    header("Test it like a customer: messages that are hard to sort")
    for message in HARD_MESSAGES:
        stream_message(graph, message)
        time.sleep(PAUSE)
    print("\nIf one went down the wrong path, the FIRST streamed line (the intent) shows why. "
          "Fix the Intent description or add a few-shot example (Day 2), then stream again.")


def demo_plan(llm, faq_agent) -> None:
    header("Topic 2: one big request, three ways to plan")
    print("Request:", PARTY)
    print("Correct total: 20 x Rs 80 + 2 x Rs 650 = Rs 2,900. Delivery is free above Rs 1,000.\n")
    print("--- Chain-of-Thought (no tools, prices from memory) ---")
    print(cot_answer(llm, PARTY))
    time.sleep(PAUSE)
    print("\n--- ReAct (agent with tools, think -> tool -> observe) ---")
    print(ask_agent(faq_agent, PARTY))
    time.sleep(PAUSE)
    print("\n--- Plan-and-Execute (write the plan, do each step, combine) ---")
    steps, results, final = plan_and_execute(llm, faq_agent, PARTY)
    for number, step in enumerate(steps, 1):
        print(f"  {number}. {step}")
    print("Final:", final)


def demo_tests(llm, faq_collection) -> None:
    header("Sign-off: test_router.csv through the whole graph (throw-away orders file)")
    scratch = Path(tempfile.gettempdir()) / "sweet_crumbs_day6_orders.csv"
    scratch.unlink(missing_ok=True)
    sheet = LocalSheet(scratch)
    faq_agent, order_agent = make_agents(llm, sheet, faq_collection)
    graph = build_graph(make_classifier(llm), faq_agent, order_agent)
    run_router_tests(graph, sheet)


def demo_toolgraph(llm, sheet, faq_collection) -> None:
    header("Bonus: the agent loop as a graph (chatbot <-> tools), with memory")
    tools = [get_price, is_open, make_log_order(sheet), make_search_faq(faq_collection)]
    graph = build_tool_graph(llm, tools, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "toolgraph-demo"}}
    for text in ("Hi there, my name is Rajesh", "How much are 3 cupcakes, and what is my name?"):
        print(f"\nCustomer: {text}")
        for event in graph.stream({"messages": [("user", text)]}, config, stream_mode="values"):
            event["messages"][-1].pretty_print()
        time.sleep(PAUSE)


def run_chat(graph) -> None:
    print("Sweet Crumbs router. Type 'bye' to stop. (No memory yet: each message stands alone.)")
    while True:
        text = input("You: ").strip()
        if text.lower() in ("bye", "exit", "quit"):
            print("Bot: Thank you for visiting Sweet Crumbs!")
            break
        if text:
            state = graph.invoke({"message": text})
            print(f"[{state['intent']}] Bot:", state["reply"])


MODES = ["stub", "plain", "router", "hard", "draw", "plan", "tests", "toolgraph", "chat"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 6 - Sweet Crumbs router in LangGraph")
    parser.add_argument("mode", nargs="?", default="all", choices=["all", *MODES])
    args = parser.parse_args()
    modes = [m for m in MODES if m != "chat"] if args.mode == "all" else [args.mode]

    ensure_api_key()
    llm = make_llm()
    classifier = make_classifier(llm)
    sheet = faq = faq_agent = order_agent = graph = None
    if modes != ["stub"]:
        faq = build_faq_collection()
        sheet = connect_sheet()
        faq_agent, order_agent = make_agents(llm, sheet, faq)
        graph = build_graph(classifier, faq_agent, order_agent)

    for mode in modes:
        if mode == "stub":
            demo_stub(classifier)
        elif mode == "plain":
            demo_plain(classifier, faq_agent, order_agent)
        elif mode == "router":
            demo_router(graph)
        elif mode == "hard":
            demo_hard(graph)
        elif mode == "draw":
            header("Topic 7: draw the graph")
            save_graph_picture(graph)
        elif mode == "plan":
            demo_plan(llm, faq_agent)
        elif mode == "tests":
            demo_tests(llm, faq)
        elif mode == "toolgraph":
            demo_toolgraph(llm, sheet, faq)
        elif mode == "chat":
            run_chat(graph)


if __name__ == "__main__":
    main()
