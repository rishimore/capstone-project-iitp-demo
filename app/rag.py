"""Grounded policy answers with a similarity-threshold guardrail (Part D task 4).

answer(question):
  1. guardrail: if the top dense cosine similarity (1 - distance, cosine Chroma collection) is below the
     threshold, return REFUSAL exactly, without generating;
  2. otherwise retrieve with the best retriever of task 3, put the top documents in prompts/rag_answer.txt
     and generate with the local model (stub: the top retrieved policy text, verbatim).
The threshold and retriever chosen in scripts/partD_support_assistant.py are stored in models/rag_config.json.
"""
import json
import os

from app import llm
from app.retrieval import RETRIEVERS, doc_text, top_similarity

REFUSAL = "I don't have information about that. Please contact support."
CONFIG_PATH = "models/rag_config.json"
DEFAULTS = {"threshold": 0.35, "retriever": "hybrid+rerank", "context_docs": 3}


def config():
    cfg = dict(DEFAULTS)
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, encoding="utf-8") as f:
            cfg.update(json.load(f))
    return cfg


def build_prompt(question, doc_ids):
    with open("prompts/rag_answer.txt", encoding="utf-8") as f:
        template = f.read()
    context = "\n".join(doc_text(d) for d in doc_ids)
    return template.replace("{context}", context).replace("{question}", question)


def answer(question, threshold=None, retriever=None):
    cfg = config()
    threshold = cfg["threshold"] if threshold is None else threshold
    retriever = cfg["retriever"] if retriever is None else retriever
    sim = top_similarity(question)
    if sim < threshold:
        return {"answer": REFUSAL, "refused": True, "top_similarity": sim, "doc_ids": [], "context": ""}
    doc_ids = [d for d, _ in RETRIEVERS[retriever](question)][:cfg["context_docs"]]
    context = "\n".join(doc_text(d) for d in doc_ids)
    if llm.backend() == "stub":
        text = doc_text(doc_ids[0]).split(": ", 1)[1]                    # top policy text, verbatim
    else:
        text = llm.generate([{"role": "user", "content": build_prompt(question, doc_ids)}], max_new_tokens=80)
    return {"answer": text, "refused": False, "top_similarity": sim, "doc_ids": doc_ids, "context": context}
