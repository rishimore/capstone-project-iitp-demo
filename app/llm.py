"""Local language model (Qwen 2.5 0.5B Instruct on CPU) with a deterministic stub fallback.

Backend selection, environment variable CAPSTONE_LLM:
  auto (default) - load Qwen; if loading fails (no download, not enough memory) use the stub
  qwen           - require Qwen (raise if it cannot load)
  stub           - always use the deterministic stub (callers implement the stub logic)

Generation is greedy (do_sample=False), so the same prompt always gives the same output. Outputs are
cached on disk in .cache/llm_cache.json (git-ignored) keyed by a hash of model + messages + length,
so a rerun replays the identical text instantly; delete the folder to regenerate from scratch.
"""
import hashlib
import json
import os
import threading

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
CACHE_PATH = os.path.join(".cache", "llm_cache.json")
_lock = threading.Lock()
_state = {"model": None, "tokenizer": None, "backend": None, "reason": "", "cache": None}


def _load_cache():
    if _state["cache"] is None:
        try:
            with open(CACHE_PATH, encoding="utf-8") as f:
                _state["cache"] = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            _state["cache"] = {}
    return _state["cache"]


def _save_cache():
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_state["cache"], f)
    os.replace(tmp, CACHE_PATH)


def backend():
    """'qwen' or 'stub' (loads the model on first call)."""
    if _state["backend"] is None:
        wanted = os.environ.get("CAPSTONE_LLM", "auto").lower()
        if wanted == "stub":
            _state["backend"], _state["reason"] = "stub", "CAPSTONE_LLM=stub"
        else:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
                torch.manual_seed(42)
                _state["tokenizer"] = AutoTokenizer.from_pretrained(MODEL_NAME)
                _state["model"] = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).eval()
                _state["backend"], _state["reason"] = "qwen", f"{MODEL_NAME} loaded on CPU (float32)"
            except Exception as exc:  # noqa: BLE001 - any load failure means: fall back
                if wanted == "qwen":
                    raise
                _state["backend"], _state["reason"] = "stub", f"model could not be loaded ({type(exc).__name__}: {exc})"
    return _state["backend"]


def backend_reason():
    backend()
    return _state["reason"]


def generate(messages, max_new_tokens=64):
    """Greedy chat completion. `messages` is a list of {"role", "content"} dicts. Only valid for backend 'qwen'."""
    if backend() != "qwen":
        raise RuntimeError("generate() called while the stub backend is active")
    key = hashlib.sha256(json.dumps([MODEL_NAME, messages, max_new_tokens], sort_keys=True).encode()).hexdigest()
    with _lock:
        cache = _load_cache()
        if key in cache:
            return cache[key]
    import torch
    tok, model = _state["tokenizer"], _state["model"]
    # transformers 5.x: apply_chat_template returns a BatchEncoding only with return_dict=True
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    with _lock:
        cache[key] = text
        _save_cache()
    return text


def parse_json_object(text):
    """Return the dict in the first {...} span of `text`, or None if it is not valid JSON."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None
