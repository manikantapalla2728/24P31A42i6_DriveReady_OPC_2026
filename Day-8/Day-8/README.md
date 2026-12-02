# Day 8: An AI workforce with a supervisor

Case study: **Sweet Crumbs Home Bakery**. Three workers (Sales & Support, Marketing, Operations) are managed by one **supervisor**, and the owner's approval sits in front of Operations.

## How it works
```
START -> supervisor -> sales / marketing / owner_approval -> operations or decline
            ^______________ every worker reports back ______________|
```
- **supervisor** (`team.py`): decides who works next. Clear cases are decided by code (`checks.rule_next`); the model only decides what is left (owner requests). A model choice that breaks a rule is refused (`checks.safe_choice`).
- **sales** (`agents.py`): a tool-using agent (price, hours, FAQ). When an order is complete it is checked (Pydantic + `checks.problems`) and written to `state["order"]`.
- **marketing**: drafts a short post for the owner only (messages starting `Owner:`). It never invents prices.
- **owner_approval**: `interrupt()` pauses and asks the owner; anything but yes/y counts as no.
- **operations**: saves the order and makes the invoice. The only road to it goes through the owner.
- **decline**: polite reply when the owner says no.
- Safety: `recursion_limit=15` stops endless loops; every worker acts at most once per request.

## Files
`checks.py` rules and validation · `tools.py` model, menu, FAQ, tools, save · `agents.py` workers · `team.py` supervisor and graph · `app.py` terminal app · `task.py` one entry point · `tests/` test cases.

## Run
```
python -m venv .venv
.venv\Scripts\activate          # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          # then put your own key in .env
python task.py offline          # works without a key
python task.py demo
python task.py tests
```

## What I changed from the lesson code (and why)
| Change | Reason |
|---|---|
| Supervisor decides clear cases by code | A model can pick the wrong worker or loop; code cannot |
| `safe_choice` refuses operations with no order, repeated workers, customers reaching marketing | Anyone could type "write a post" and reach the owner-only worker |
| Order checks (name letters only, qty 1-500, date present) | Day 7 showed a name like `0543` getting saved |
| Cells starting with `= + - @` are neutralised | Stops spreadsheet formula injection |
| `app.py` falls back if no `reply` exists | Avoids a crash on an empty path |

## Known limits
- Anyone can type `Owner:`; a real bot (Day 9) must check the owner's Telegram ID.
- One message = one request; there is no chat memory between messages yet.

## My results (fill in after running live)
| Test | Result | Notes |
|---|---|---|
| `python task.py offline` | | |
| `python task.py tests` pass rate | | |
| Hardest message for the supervisor | | |
