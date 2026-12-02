"""
tools.py - the model, the menu and saving approved orders.

(File 1 of the Day 7 project: tools.py, graph.py, app.py.)
"""

import csv
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")  # reads GROQ_API_KEY from .env (the .env file is never uploaded to GitHub)

MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
MENU = {"plum cake": 500, "chocolate cake": 650, "cupcake": 80}
FIELDS = ["name", "item", "qty", "date", "eggless", "total"]
ORDERS_FILE = BASE_DIR / "data" / "orders.csv"


@lru_cache(maxsize=1)
def get_llm():
    """Create the model on first use, so offline demos and tests need no API key."""
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError(
            "GROQ_API_KEY is missing. Copy .env.example to .env and put your key in it "
            "(or run with --offline to use the built-in rule-based reader instead of the model)."
        )
    from langchain_groq import ChatGroq

    return ChatGroq(model=MODEL, temperature=0.2, max_retries=3)


def _safe_cell(value) -> str:
    """Stop spreadsheet 'formula injection': a cell starting with = + - @ would run as a formula in Excel."""
    text = str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@") else text


def save_order(order: dict, path=None) -> None:
    """Append one approved order to the orders file (creates the file and header on first use)."""
    path = Path(path) if path else ORDERS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({field: _safe_cell(order[field]) for field in FIELDS})


def count_orders(path=None) -> int:
    """How many orders are saved (0 if the file does not exist yet)."""
    path = Path(path) if path else ORDERS_FILE
    if not path.exists():
        return 0
    with open(path, newline="", encoding="utf-8") as file:
        return max(sum(1 for _ in csv.reader(file)) - 1, 0)  # minus the header row
