"""Prompt-engineered ticket triage (Part D task 1)."""
import re

from app import llm

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
PROMPT_DIR = "prompts"

# deterministic stub: keyword rules, checked in this order
_STUB_RULES = [
    ("payment_failure", r"debit|deducted|charged|payment|declined|wallet balance"),
    ("refund", r"refund|money back|reimburse"),
    ("wrong_item", r"wrong|missing|different dish|someone else"),
    ("food_quality", r"cold|stale|tasted|smell|hair|soggy|undercooked|oily|quality"),
    ("account", r"log in|login|account|phone number|otp|address"),
    ("delivery_delay", r"late|waiting|rider|reached|delivery time|after an hour"),
]


def load_prompt(name):
    with open(f"{PROMPT_DIR}/{name}", encoding="utf-8") as f:
        return f.read()


def classify_ticket(text, prompt):
    """Classify one ticket with a prompt template containing {ticket}.

    Returns {"label": one of LABELS or None, "valid": bool, "raw": model output}.
    Unparsable JSON, a missing "category" key or a label outside LABELS is an error (valid=False).
    """
    if llm.backend() == "stub":
        low = text.lower()
        label = next((lab for lab, pat in _STUB_RULES if re.search(pat, low)), None)
        return {"label": label, "valid": label is not None, "raw": f'{{"category": "{label}"}}'}
    raw = llm.generate([{"role": "user", "content": prompt.replace("{ticket}", text)}], max_new_tokens=20)
    obj = llm.parse_json_object(raw)
    label = obj.get("category") if obj else None
    valid = isinstance(label, str) and label in LABELS
    return {"label": label if valid else None, "valid": valid, "raw": raw}
