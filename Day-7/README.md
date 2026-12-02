# Day 7 – VS Code, hand-offs and owner approval

**Program:** Drive Ready – AI Agents | One Person Company (OPC) Initiative
**Level 3 · Multi-agent · Session 2 of 3 · Offline lab (VS Code)**
**Case study:** Sweet Crumbs Home Bakery

## Task

1. Move the project from Colab into a real **VS Code project**: folder, virtual environment (`.venv`), secrets in `.env`, and a `.gitignore` written first.
2. Split the work into two parts, **Sales & Support** (talks to the customer, prepares a draft order) and **Operations** (saves confirmed orders), and pass a **checked order** between them through the shared state.
3. Put the owner between them: the graph **pauses with `interrupt()`**, the owner says yes or no, and the graph **resumes with `Command(resume=...)`**. Nothing is saved without a yes.

## The approval graph

```mermaid
graph TD;
    START([START]) --> sales["sales: draft order + total"];
    sales --> owner_approval["owner_approval: interrupt() and wait"];
    owner_approval -.->|yes| operations["operations: save + confirm"];
    owner_approval -.->|no| decline["decline: polite reply"];
    operations --> END([END]);
    decline --> END;
```

The rule "nothing is saved without the owner's yes" is built into the **shape** of the graph: the only road to `operations` goes through `owner_approval`. `approval_graph.mmd` is the exact text produced by `graph.get_graph().draw_mermaid()`.

## Project layout

```
Day-7/
├── task.py            # one entry point for every Day 7 exercise (see Modes)
├── app.py             # the terminal app:  python app.py
├── graph.py           # state, nodes, edges, interrupt()
├── tools.py           # model, menu, saving orders
├── requirements.txt   # the libraries this project needs
├── .env.example       # copy to .env and add your key (the real .env is never uploaded)
├── .gitignore         # a FILE (not a folder) listing what Git must not upload
├── data/              # orders.csv and checkpoints.sqlite are created here (ignored by Git)
└── tests/
    ├── test_approval.csv   # tests for today's graph
    └── test.csv            # the Day 3 questions, kept for Day 8 onwards
```

## Set up in VS Code

Open the `Day-7` folder (**File → Open Folder**), open a terminal (**View → Terminal**) and run:

```powershell
python -m venv .venv                     # 1. create the virtual environment (once)
.venv\Scripts\activate                   # 2. switch it on (Windows). Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt          # 3. install the libraries into it
copy .env.example .env                   # 4. then open .env and put your own GROQ_API_KEY after the =
python app.py                            # 5. run
```

When the environment is on, the terminal line starts with `(.venv)`. If PowerShell refuses to activate it, run `Set-ExecutionPolicy -Scope Process Bypass` once in that terminal and try again.

**Before the first commit, check:** `.gitignore` exists as a **file** and lists `.env`, `.venv/` and `credentials.json`; then `git status` must **not** show `.env`, `.venv` or any `credentials.json`. After pushing, open the repo on GitHub and confirm `.env` is not there.

## Modes (`python task.py <mode>`)

| Mode | What it does | Needs API key |
|------|--------------|---------------|
| `app` | The real app. You are the owner: type `yes` or `no` | yes (or `--offline`) |
| `demo` | Test it like the owner: approve (file +1), reject (file unchanged), donut (stopped before the owner is asked) | yes (or `--offline`) |
| `tests` | Runs `tests/test_approval.csv`: outcome, rows added, and whether the owner was asked | yes (or `--offline`) |
| `break` | "Break it on purpose": `save_order` above `interrupt()`; counts rows and compares with the fix | no |
| `draw` | Saves `approval_graph.mmd` (and `.png` if online) | no |
| `pause "message"` | Starts an order, stops at the owner's question, saves the paused run to `data/checkpoints.sqlite` | yes (or `--offline`) |
| `resume THREAD_ID yes\|no` | Continues the saved run, **even after closing Python** | no |
| `all` (default) | demo, tests, break, draw | yes (or `--offline`) |

`--offline` swaps the model for a small rule-based reader that understands messages like `I'm Ravi, 2 eggless plum cakes for 24 Dec`. All the real parts (LangGraph, `interrupt()`, Pydantic checks, saving) still run, so demos and tests work on any lab PC with no key.

## What each topic looks like in the code

| Topic | In the project |
|-------|----------------|
| 1 · Colab → VS Code | Cells became files: `tools.py`, `graph.py`, `app.py`; `Colab Secrets` became `.env`; `!pip install` became `requirements.txt` + `.venv` |
| 2 · Project, venv, secrets | `.venv/`, `.env` (key), `.env.example` (safe template), `.gitignore` written first |
| 3 · When to split | Different permissions (talking vs writing records), clashing rules (chatty vs exact), a human in between → two roles |
| 4 · Hand-off through the state | `BakeryState.order` is written by `sales` and read by `operations`; it is a **checked** `Order` (Pydantic) plus `total` |
| 5 · Checkpoints | `compile(checkpointer=...)` saves the state after every step under a `thread_id`; `pause` / `resume` use a SQLite saver so a pause survives a restart |
| 6 · Human in the loop | The owner approves anything that costs money or reaches a customer: confirming and saving an order |
| 7 · `interrupt()` and resume | `owner_approval` calls `interrupt({...})`; `app.py` sees `"__interrupt__"` in the result and resumes with `Command(resume=answer)` on the **same thread_id** |
| 8 · The approval graph | `sales → owner_approval → operations` or `decline`, with a conditional edge after the approval |

## Checks added beyond the lesson

| Problem found | Fix |
|---------------|-----|
| An order was saved with the name `0543` (nothing checked names) | `Order.name` accepts only letters (any language), spaces, `.`, `'` and `-`; names are tidied with `.title()` |
| A date like `""` or an absurd quantity could pass | Date must be 2–40 characters; quantity must be 1–200 |
| An unclear owner answer (`maybe`, `ok`) | Only `yes` / `y` approves; anything else is a **no** (the safe default) |
| Text such as `=HYPERLINK(...)` in a cell turns into a formula when the owner opens the file in Excel | `save_order` prefixes such cells with `'` |
| The orders file depended on where you ran Python | Paths are relative to the project folder |
| Importing the project failed without an API key | The model is created only when first needed |

## Test cases (`tests/test_approval.csv`)

| Message | Owner says | Expected | Rows added |
|---------|-----------|----------|-----------|
| I'm Ravi, 2 eggless plum cakes for 24 Dec | yes | saved (`Rs 1000`) | +1 |
| I'm Asha, 6 cupcakes for Sunday | yes | saved (`Rs 480`) | +1 |
| I'm Meena, 1 chocolate cake for 30 Dec | no | declined | 0 |
| I'm Kiran, 3 cupcakes for Friday | maybe | declined (unclear = no) | 0 |
| 3 donuts for Friday | – | blocked **before the owner is asked** | 0 |
| I'm Ravi, 0 cupcakes for Friday | – | blocked (`qty ≥ 1`) | 0 |
| I'm 0543, 5 cupcakes for december2 | – | blocked (not a name) | 0 |

Each test checks the outcome, the rows added to the file, **and whether the owner was asked at all** (a blocked order must never reach the owner). Tests use a throw-away orders file, so your real `data/orders.csv` stays clean.

> With the live model, an unknown item such as a donut may be mapped to the nearest menu item instead of being rejected. That is exactly why the owner's approval exists: the model's guess is shown to a human before anything is saved.

## Break it on purpose (verified, `python task.py break`)

Moving `save_order` **above** `interrupt()` in the approval node, with one owner answer:

| Version | Owner says | Rows saved | Correct? |
|---------|-----------|-----------|----------|
| Fixed (save in its own node after approval) | yes | 1 | yes |
| Fixed | no | 0 | yes |
| **Broken** (save above `interrupt()`) | yes | **2** | no |
| **Broken** | no | **2** | no |

**Why:** the approval node runs, saves, and pauses at `interrupt()` *before the owner answers*. After the answer, the node runs again **from its first line** (a resumed node restarts), so it saves a second time. One approval gives two rows, and even a **no** leaves two rows in the file.
**Rule:** code before `interrupt()` must be safe to repeat. Never save or send anything before the interrupt in the same node; saving gets its own node after approval.

## Pause and resume across restarts

```powershell
python task.py pause "I'm Ravi, 2 eggless plum cakes for 24 Dec"
#   OWNER, approve? Ravi · 2 x plum cake · 24 Dec · eggless=True · Rs 1000
#   python task.py resume order-1a2b3c4d yes      <- close the window; run this later in any terminal
python task.py resume order-1a2b3c4d yes
```

Before the owner answers, `data/orders.csv` does not exist yet. After a `yes` it has one row; after a `no` it is unchanged. `InMemorySaver` (used by `app.py`) forgets everything when Python closes; the SQLite saver keeps the paused run on disk. Real deployments use a database saver.

## Key learnings

- Colab is a practice kitchen; a VS Code project (folder, terminal, `.env`) is your own shop. Programs that must keep running (the Telegram bot on Day 9) need a real project.
- `.venv` = private libraries; `.env` = secrets; write `.gitignore` **before** the first commit. Bots scan GitHub for leaked keys within minutes.
- Split an agent for: too many tools, clashing rules, different permissions, a human in between, hard testing. Do not split just to have more agents: every hand-off adds cost and a place to go wrong.
- Agents never talk directly; one writes a key in the state and the next reads it. Make that hand-off a **checked, fixed shape** (Pydantic).
- A checkpointer saves state after every step, which lets a graph pause, wait and continue exactly where it stopped. Use a durable one in production.
- Let the agent prepare; let a human decide anything that costs money, reaches a customer or cannot be undone. Make each approval request one clear line with yes / no.
- `interrupt(payload)` pauses (the result contains `"__interrupt__"`); `graph.invoke(Command(resume=answer), config)` continues, and the answer becomes the return value of `interrupt()`. Safety rules belong in the shape of the graph, not only in a prompt.

## Before Day 8

For your own business, write a one-line job for three roles: one that brings customers in (**marketing**), one that talks to them (**sales and support**) and one that records and delivers (**operations**). Tomorrow they become three agents under one supervisor.

## My observations (fill in after running)

| Exercise | What I saw |
|----------|-----------|
| `.gitignore` check: is `.env` missing on GitHub? | |
| `demo`: rows in the file after approve / reject / donut | |
| `tests`: pass rate with the live model | ___ / 7 |
| The donut with the live model: rejected, or mapped to another item? | |
| `break`: rows after one approval, and after one rejection | |
| `pause` then `resume` in a new terminal: what happened? | |

## My own business (Your 50%)

_(Create the project folder, `.gitignore`, `.env` and `.venv` for your own business and push it; write one sentence for each of your two roles; write the Pydantic model that crosses between them; build the four-node approval graph and test both the yes and the no path.)_
