"""Day 8 task: an AI workforce with a supervisor (Sweet Crumbs).

Run from this folder:
  python task.py offline   # no API key needed: checks the supervisor rules and order checks
  python task.py chat      # talk to the team (needs GROQ_API_KEY in .env)
  python task.py demo      # runs 4 example requests, owner answers automatically
  python task.py tests     # runs tests/test_team.csv with the live model and prints a pass rate
  python task.py draw      # saves team_graph.mmd (Mermaid text of the graph)
In Colab use:  %run task.py chat
"""
import csv, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)


def rows_in_orders() -> int:
    p = "data/orders.csv"
    if not os.path.exists(p):
        return 0
    with open(p, encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)


def demo():
    from app import handle
    cases = [("Do you deliver?", "no"),
             ("I'm Ravi, 2 eggless plum cakes for 24 Dec", "yes"),
             ("I'm Sravani, 1 chocolate cake for 25 Dec", "no"),
             ("Owner: write a short post for our Diwali plum cakes", "no")]
    for msg, owner in cases:
        print(f"\n> {msg}")
        print("Bot:", handle(msg, ask_owner=lambda _p, o=owner: (print(f'(owner answers: {o})'), o)[1]))


def tests():
    from app import handle
    passed = 0
    with open("tests/test_team.csv", newline="", encoding="utf-8") as f:
        cases = list(csv.DictReader(f))
    for i, c in enumerate(cases, 1):
        before = rows_in_orders()
        reply = handle(c["message"], ask_owner=lambda _p, a=c["owner_answer"]: a or "no")
        added = rows_in_orders() - before
        ok = added == int(c["expect_rows"]) and c["expect_in_reply"].lower() in reply.lower()
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} {i:2}. {c['message'][:45]!r:48} rows+{added} | {reply[:60]!r}")
    pct = 100 * passed // len(cases)
    print(f"\n{passed}/{len(cases)} passed ({pct}%). Goal: 80% or more.")


def draw():
    from team import graph
    open("team_graph.mmd", "w", encoding="utf-8").write(graph.get_graph().draw_mermaid())
    print("Saved team_graph.mmd")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "chat"
    if mode == "offline":
        sys.exit(subprocess.call([sys.executable, "-I", "tests/offline_check.py"]))
    elif mode == "chat":
        from app import handle
        print("Type a customer message, or start with 'Owner:' for owner requests. 'quit' to stop.")
        while True:
            m = input("\n> ").strip()
            if m.lower() == "quit":
                break
            if m:
                print("Bot:", handle(m))
    elif mode in ("demo", "tests", "draw"):
        {"demo": demo, "tests": tests, "draw": draw}[mode]()
    else:
        print(__doc__)
