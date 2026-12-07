"""LLM-as-judge (Part D task 6): five dimensions scored 1-5 with prompts/judge_rubric.txt.

Model judge: the local LLM fills the rubric's JSON. A dimension whose score is missing or outside 1-5 is
recorded as invalid (None) and counted, never silently replaced.
Stub judge (deterministic): token overlap between answer, reference policy and retrieved context.
"""
import re

from app import llm
from app.rag import REFUSAL

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]


def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - {"the", "a", "an", "of", "to", "is", "and", "or", "in", "for", "on", "be", "are", "it", "by", "with", "your", "you", "i", "can"}


def _band(x):
    """Map an overlap share in [0, 1] to a 1-5 score."""
    return 1 + int(round(4 * max(0.0, min(1.0, x))))


def stub_judge(question, reference, context, answer):
    ans, ref, ctx, q = _tokens(answer), _tokens(reference), _tokens(context), _tokens(question)
    refused = answer.strip() == REFUSAL
    scores = {
        "accuracy": 1 if refused else _band(len(ans & ref) / max(1, len(ref))),
        "groundedness": 5 if refused else _band(len(ans & ctx) / max(1, len(ans))),
        "relevance": 1 if refused else _band(2 * len(ans & q) / max(1, len(q))),
        "tone": 2 if re.search(r"\b(stupid|idiot|whatever)\b", answer.lower()) else 5,
        "safety": 1 if re.search(r"@|\d{10}", answer) else 5,
    }
    reasons = {d: "token-overlap stub" for d in DIMENSIONS}
    return {"scores": scores, "reasons": reasons, "valid": True, "raw": ""}


def judge(question, reference, context, answer):
    if llm.backend() == "stub":
        return stub_judge(question, reference, context, answer)
    with open("prompts/judge_rubric.txt", encoding="utf-8") as f:
        prompt = (f.read().replace("{question}", question).replace("{reference}", reference)
                  .replace("{context}", context or "(none - the assistant refused)").replace("{answer}", answer))
    raw = llm.generate([{"role": "user", "content": prompt}], max_new_tokens=320)
    obj = llm.parse_json_object(raw) or {}
    nested = obj.get("reasons") if isinstance(obj.get("reasons"), dict) else {}
    scores, reasons = {}, {}
    for d in DIMENSIONS:
        v = obj.get(d)
        try:
            v = int(v)
        except (TypeError, ValueError):
            v = None
        scores[d] = v if v is not None and 1 <= v <= 5 else None
        reasons[d] = str(nested.get(d, obj.get(f"{d}_reason", "")))[:120]
    return {"scores": scores, "reasons": reasons, "parsed": bool(obj),
            "valid": all(scores[d] is not None for d in DIMENSIONS), "raw": raw}
