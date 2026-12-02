"""Runs WITHOUT LangGraph, Groq or any API key. Checks the supervisor's rules and the order checks.
Run from the Day-8 folder:  python tests/offline_check.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from checks import problems, clean_order, valid_name, rule_next, safe_choice, is_owner_message

fails = 0
def check(label, ok):
    global fails
    print(("PASS " if ok else "FAIL ") + label)
    fails += (not ok)

# ---- order checks
good = {"name": "Ravi", "item": "plum cake", "qty": 2, "date": "24 Dec", "eggless": True}
check("good order has no problems", problems(good) == [])
check("donut rejected", "item is not on the menu" in problems({**good, "item": "donut"}))
check("qty 0 rejected", problems({**good, "qty": 0}) != [])
check("qty 100000 rejected", problems({**good, "qty": 100000}) != [])
check("name 0543 rejected", problems({**good, "name": "0543"}) != [])
check("blank date rejected", problems({**good, "date": "  "}) != [])
check("Telugu name accepted", valid_name("రవి"))
check("name with apostrophe accepted", valid_name("D'Souza"))
check("=HYPERLINK name rejected", not valid_name("=HYPERLINK(1)"))
check("cell starting with = is neutralised", clean_order({**good, "date": "=1+1"})["date"].startswith("'"))

# ---- supervisor rules: simulate the loop with stand-in workers (no LLM)
def run(message, order=None, owner_says=None, llm_choice=None):
    state = {"message": message, "done": []}
    path = []
    for _ in range(10):
        r = rule_next(state)
        if r: nxt = r[0]
        else: nxt = safe_choice(llm_choice or "FINISH", state)
        path.append(nxt)
        if nxt == "FINISH": return path
        if nxt == "sales":
            state["done"] = state["done"] + ["sales"]
            if order: state["order"] = order
        elif nxt == "marketing":
            state["done"] = state["done"] + ["marketing"]
        elif nxt == "operations":
            state["approved"] = owner_says == "yes"       # goes through owner_approval
            if state["approved"]: state["done"] = state["done"] + ["operations"]
    return path + ["LOOP!"]

check("question: sales then FINISH", run("Do you deliver?") == ["sales", "FINISH"])
check("approved order: sales, operations, FINISH", run("order", order=good, owner_says="yes") == ["sales", "operations", "FINISH"])
check("declined order: ends, no loop", run("order", order=good, owner_says="no") == ["sales", "operations", "FINISH"])
check("owner post: marketing then FINISH", run("Owner: diwali post", llm_choice="marketing") == ["marketing", "FINISH"])
check("customer can never reach marketing", run("write a post please", llm_choice="marketing")[0] == "sales")
check("model picking operations with no order is refused", safe_choice("operations", {"message": "Owner: hi", "done": []}) == "FINISH")
check("model repeating a worker is refused", safe_choice("sales", {"message": "x", "done": ["sales"]}) == "FINISH")
check("owner message detected", is_owner_message("  OWNER: hello"))

print(f"\n{'ALL PASSED' if not fails else str(fails) + ' FAILED'}")
sys.exit(1 if fails else 0)
