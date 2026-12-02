"""Pure-Python rules for Day 8. No LangGraph or LLM imports, so they can be tested anywhere."""
import unicodedata

MENU_ITEMS = ("plum cake", "chocolate cake", "cupcake")
def valid_name(name: str) -> bool:
    """Letters (and the vowel marks used in Telugu, Hindi, etc.), with single spaces, ' or - between parts."""
    name = (name or "").strip()
    if not name or len(name) > 40 or name[0] in " '-" or name[-1] in " '-":
        return False
    for ch in name:
        cat = unicodedata.category(ch)
        if not (cat[0] in ("L", "M") or ch in " '-"):
            return False
    return "  " not in name


def safe_cell(text: str) -> str:
    """Stop Excel/Sheets from running a cell that starts with = + - @ (CSV injection)."""
    text = str(text)
    return "'" + text if text[:1] in ("=", "+", "-", "@") else text


def problems(order: dict) -> list:
    """Return a list of reasons the order must NOT go to the owner. Empty list = fine."""
    out = []
    if not valid_name(str(order.get("name", ""))):
        out.append("name must be letters only")
    if order.get("item") not in MENU_ITEMS:
        out.append("item is not on the menu")
    if not isinstance(order.get("qty"), int) or not (1 <= order["qty"] <= 500):
        out.append("quantity must be 1 to 500")
    if not str(order.get("date", "")).strip():
        out.append("pickup date is missing")
    return out


def clean_order(order: dict) -> dict:
    o = dict(order)
    o["name"] = safe_cell(o["name"].strip())
    o["date"] = safe_cell(o["date"].strip())
    return o


def is_owner_message(message: str) -> bool:
    return message.strip().lower().startswith("owner:")


def rule_next(state: dict):
    """The supervisor's fixed rules. Returns (next, reason), or None when the LLM should decide.
    Order matters: the safe, obvious cases are decided by code, never by the model."""
    done = state.get("done", [])
    if "approved" in state:
        return "FINISH", "order handled"
    if "marketing" in done:
        return "FINISH", "post drafted"
    if "sales" in done and not state.get("order"):
        return "FINISH", "customer answered"
    if "sales" in done and state.get("order"):
        return "operations", "complete order waits for owner"      # never ask the model
    if not done and not is_owner_message(state["message"]):
        return "sales", "customer message"                          # customers never reach marketing
    return None


def safe_choice(nxt: str, state: dict) -> str:
    """Last line of defence: refuse a model choice that breaks the rules."""
    done = state.get("done", [])
    if nxt == "operations" and not state.get("order"):
        return "FINISH"
    if nxt in done:                                   # each worker acts at most once
        return "FINISH"
    if nxt == "marketing" and not is_owner_message(state["message"]):
        return "FINISH"
    return nxt
