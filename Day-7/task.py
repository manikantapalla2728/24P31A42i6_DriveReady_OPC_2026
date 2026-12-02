"""
Day 7 - VS Code, hand-offs and owner approval
Case study: Sweet Crumbs Home Bakery

The project (tools.py + graph.py + app.py) runs from the terminal. This file is the single entry point
for everything Day 7 asks you to do, test and explain.

Modes (python task.py <mode> [--offline])
-----------------------------------------
app     : the real app - you are the owner, type yes / no  (same as: python app.py)
demo    : "test it like the owner" - approve (file +1), reject (file unchanged), donut (stopped before the owner)
tests   : tests/test_approval.csv through the whole graph (outcome + rows added + owner asked or not)
break   : "break it on purpose" - save_order ABOVE interrupt(): count the rows, then compare with the fix
draw    : save the approval graph picture (approval_graph.mmd always; approval_graph.png if online)
pause   : start an order and STOP at the owner's question; the paused run is saved in data/checkpoints.sqlite
resume  : python task.py resume <thread_id> yes|no   - continue the saved run (even after closing Python)
all     : demo, tests, break, draw   (default)

--offline uses a small rule-based reader instead of the model, so everything runs with NO API key.
It understands messages like: I'm Ravi, 2 eggless plum cakes for 24 Dec

Setup (inside the project folder, see README.md):
    python -m venv .venv
    .venv\\Scripts\\activate            # Windows   (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    copy .env.example .env             # then put your GROQ_API_KEY in .env
"""

import argparse
import csv
import sqlite3
import tempfile
import uuid
from pathlib import Path

from langgraph.types import Command
from pydantic import ValidationError

from app import describe_order, handle_message, run_app
from graph import build_graph, extract_with_llm, offline_extract
from tools import BASE_DIR, ORDERS_FILE, count_orders, save_order

APPROVAL_TESTS = BASE_DIR / "tests" / "test_approval.csv"
CHECKPOINT_DB = BASE_DIR / "data" / "checkpoints.sqlite"
DEFAULT_MESSAGE = "I'm Ravi, 2 eggless plum cakes for 24 Dec"


def header(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def fresh_orders_file() -> Path:
    """A throw-away orders file, so demos and tests never touch your real data/orders.csv."""
    return Path(tempfile.mkdtemp()) / "orders.csv"


class ScriptedOwner:
    """Stands in for the owner: returns a fixed answer and remembers whether it was asked at all."""

    def __init__(self, answer):
        self.answer, self.asked = answer, False

    def __call__(self, prompt: str = "") -> str:
        self.asked = True
        return self.answer


def short_reason(exc: Exception) -> str:
    """One readable line for the developer log (Pydantic errors become 'field: what is wrong')."""
    if isinstance(exc, ValidationError):
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"]) or "order"
        return f"{field}: {first['msg']}"
    return (str(exc).strip().splitlines() or [repr(exc)])[0][:110]


def run_one(graph, message: str, owner_answer, orders_file: Path) -> dict:
    """Send one message through the graph. Outcome: saved, declined or blocked (stopped before the owner)."""
    owner = ScriptedOwner(owner_answer)
    before = count_orders(orders_file)
    try:
        reply = handle_message(graph, message, ask_owner=owner, say=lambda *_: None)
        outcome = "saved" if reply.startswith("Confirmed") else "declined"
        error = ""
    except Exception as exc:  # the real app shows a polite line; here we keep the reason
        reply, outcome, error = "", "blocked", short_reason(exc)
    return {"outcome": outcome, "reply": reply, "error": error, "asked": owner.asked,
            "rows_added": count_orders(orders_file) - before}


def make_graph(extract, orders_file: Path, checkpointer=None, broken: bool = False):
    return build_graph(extract=extract, save=lambda order: save_order(order, orders_file),
                       checkpointer=checkpointer, broken=broken)


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #
def demo(extract) -> None:
    header("Test it like the owner (throw-away orders file)")
    orders = fresh_orders_file()
    graph = make_graph(extract, orders)
    scenarios = [
        ("APPROVE  -> the file must grow by 1", DEFAULT_MESSAGE, "yes"),
        ("REJECT   -> the file must NOT change", "I'm Asha, 6 cupcakes for Sunday", "no"),
        ("DONUT    -> stopped by the checks BEFORE the owner is asked", "3 donuts for Friday", "yes"),
    ]
    for label, message, answer in scenarios:
        result = run_one(graph, message, answer, orders)
        print(f"\n{label}\n  Customer: {message}")
        print(f"  Owner asked: {result['asked']}   outcome: {result['outcome']}   rows added: {result['rows_added']}")
        print("  Bot:", result["reply"] or "Sorry, I couldn't read that order. Please send name, item, quantity and date.")
        if result["error"]:
            print("  (developer log:", result["error"], ")")
    print(f"\nFile now has {count_orders(orders)} order(s). Expected: 1 (only the approved one).")


def tests(extract) -> dict:
    header("Approval tests: tests/test_approval.csv (throw-away orders file)")
    with open(APPROVAL_TESTS, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    orders = fresh_orders_file()
    graph = make_graph(extract, orders)
    passed = 0
    for row in rows:
        result = run_one(graph, row["message"], row["owner_answer"] or None, orders)
        text_ok = row["must_include"].lower() in result["reply"].lower() if row["must_include"] else True
        asked_ok = (not result["asked"]) if row["expect"] == "blocked" else result["asked"]
        ok = (result["outcome"] == row["expect"] and result["rows_added"] == int(row["rows_added"])
              and text_ok and asked_ok)
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} | {row['message']!r}\n"
              f"      owner said {row['owner_answer'] or '-':5} outcome={result['outcome']} (expected {row['expect']}) "
              f"rows_added={result['rows_added']} owner_asked={result['asked']} text_ok={text_ok}")
        if result["error"]:
            print(f"      reason: {result['error']}")
    print(f"\n{passed}/{len(rows)} passed ({passed / len(rows):.0%})")
    print("Note: with the live model, an unknown item such as a donut may be mapped to the nearest menu "
          "item instead of being rejected. That is exactly why the owner approval exists.")
    return {"passed": passed, "total": len(rows)}


def break_it() -> None:
    header("Break it on purpose: save_order ABOVE interrupt() (offline, deterministic)")
    print("Same message every time. 'rows' = lines in the orders file after ONE owner answer.\n")
    print(f"{'version':34} {'owner says':11} {'rows saved':11} verdict")
    for broken in (False, True):
        for answer in ("yes", "no"):
            orders = fresh_orders_file()
            graph = make_graph(offline_extract, orders, broken=broken)
            run_one(graph, DEFAULT_MESSAGE, answer, orders)
            rows = count_orders(orders)
            expected = 1 if answer == "yes" else 0
            verdict = "correct" if rows == expected else f"WRONG (expected {expected})"
            name = "BROKEN (save above interrupt)" if broken else "FIXED (save in own node)"
            print(f"{name:34} {answer:11} {rows:<11} {verdict}")
    print("\nWhat happened in the broken version:")
    print("  1. The approval node ran, SAVED the order, then paused at interrupt() - before the owner answered.")
    print("  2. After the answer, the node ran AGAIN from its first line (a resumed node restarts), so it")
    print("     SAVED a second time. One approval = 2 rows, and even a 'no' leaves 2 rows in the file.")
    print("Rule: code before interrupt() must be safe to repeat. Saving happens in its own node, after approval.")


def draw() -> None:
    header("The approval graph")
    graph = build_graph()
    mermaid = graph.get_graph().draw_mermaid()
    (BASE_DIR / "approval_graph.mmd").write_text(mermaid, encoding="utf-8")
    print(f"Saved {BASE_DIR / 'approval_graph.mmd'}  (paste into mermaid.live to see the picture)")
    try:
        (BASE_DIR / "approval_graph.png").write_bytes(graph.get_graph().draw_mermaid_png())
        print(f"Saved {BASE_DIR / 'approval_graph.png'}")
    except Exception as error:
        print(f"PNG not saved ({type(error).__name__}): draw_mermaid_png() needs internet.")
    print("\n" + mermaid)


def sqlite_checkpointer():
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError:
        raise SystemExit("Install the durable saver first:  pip install langgraph-checkpoint-sqlite")
    CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(CHECKPOINT_DB, check_same_thread=False))


def pause(extract, message: str) -> None:
    header("Pause: the run stops at the owner's question and is SAVED to disk")
    graph = build_graph(extract=extract, checkpointer=sqlite_checkpointer())
    thread_id = f"order-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"message": message}, config)
    if "__interrupt__" not in result:
        print("The graph finished without asking the owner:", result.get("reply"))
        return
    order = result["__interrupt__"][0].value["order"]
    print(f"Customer: {message}")
    print(f"OWNER, approve? {describe_order(order)}")
    print(f"Next step waiting: {graph.get_state(config).next}   saved in {CHECKPOINT_DB.name}")
    print(f"\nYou can close this window now. Later, in ANY new terminal:")
    print(f"    python task.py resume {thread_id} yes      (or: no)")


def resume(thread_id: str, answer: str) -> None:
    header(f"Resume thread {thread_id} with the owner's answer: {answer!r}")
    graph = build_graph(checkpointer=sqlite_checkpointer())   # a NEW program; no model needed to resume
    config = {"configurable": {"thread_id": thread_id}}
    state = graph.get_state(config)
    if not state.next:
        raise SystemExit("Nothing to resume for this thread id (wrong id, or it already finished).")
    print("Found the saved run. Waiting at:", state.next)
    result = graph.invoke(Command(resume=answer), config)     # same thread_id finds the paused run
    print("Bot:", result["reply"])
    print(f"Orders in {ORDERS_FILE.name}: {count_orders()}")


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Day 7 - owner approval with LangGraph interrupt()")
    parser.add_argument("mode", nargs="?", default="all",
                        choices=["all", "app", "demo", "tests", "break", "draw", "pause", "resume"])
    parser.add_argument("extra", nargs="*", help="pause: the customer message | resume: THREAD_ID yes|no")
    parser.add_argument("--offline", action="store_true", help="no API key needed (rule-based reader)")
    args = parser.parse_intermixed_args()
    extract = offline_extract if args.offline else extract_with_llm

    if args.mode == "app":
        from graph import graph as live_graph

        run_app(build_graph(extract=extract) if args.offline else live_graph)
    elif args.mode == "demo":
        demo(extract)
    elif args.mode == "tests":
        tests(extract)
    elif args.mode == "break":
        break_it()
    elif args.mode == "draw":
        draw()
    elif args.mode == "pause":
        pause(extract, " ".join(args.extra) or DEFAULT_MESSAGE)
    elif args.mode == "resume":
        if len(args.extra) != 2:
            raise SystemExit("Usage: python task.py resume <thread_id> yes|no")
        resume(args.extra[0], args.extra[1])
    else:
        demo(extract)
        tests(extract)
        break_it()
        draw()


if __name__ == "__main__":
    main()
