"""Output guardrail (Part D task 5): mask personal data and strip links to domains not on the allow-list."""
import re
from urllib.parse import urlparse

# Domains the assistant may link to (sub-domains of these are allowed too).
ALLOWED_DOMAINS = {"help.example.com", "orders.example.com"}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_RE = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")                 # 16 digits, optionally grouped
PHONE_RE = re.compile(r"(?<![\d+])(?:\+?91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)")   # Indian 10-digit mobile
URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s<>\"')\]]+", re.IGNORECASE)


def _allowed(url):
    host = urlparse(url if "://" in url else "http://" + url).hostname or ""
    host = host.lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def clean_output(text):
    """Return (clean_text, actions). Cards are masked before phones so a card is never half-masked."""
    actions = []

    def sub(pattern, repl, label, s):
        new, n = pattern.subn(repl, s)
        if n:
            actions.append(f"{label} x{n}")
        return new

    out = sub(URL_RE, lambda m: m.group(0) if _allowed(m.group(0).rstrip(".,;")) else "[link removed]",
              "link check", text)
    removed = out.count("[link removed]")
    actions = [a for a in actions if not a.startswith("link check")] + ([f"link removed x{removed}"] if removed else [])
    out = sub(EMAIL_RE, "[email masked]", "email masked", out)
    out = sub(CARD_RE, lambda m: "[card ending " + re.sub(r"\D", "", m.group(0))[-4:] + "]", "card masked", out)
    out = sub(PHONE_RE, lambda m: "[phone ending " + re.sub(r"\D", "", m.group(0))[-2:] + "]", "phone masked", out)
    return out, actions
