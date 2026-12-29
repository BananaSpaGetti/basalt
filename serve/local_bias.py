import json
import os

from serve.api.logit_bias import checked

_spec = None


def _load():
    global _spec
    if _spec is None:
        path = os.environ.get("BASALT_DEFAULT_BIAS", "")
        _spec = {}
        if path and os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            _spec = {"bias": {str(k): v for k, v in data.get("bias", {}).items()},
                     "unlock": set(data.get("unlock_chars", "")),
                     "words": [w.lower() for w in data.get("unlock_words", [])]}
    return _spec


def _text(messages):
    out = []
    for m in messages or []:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, str):
            out.append(c)
        elif isinstance(c, list):
            out.extend(p.get("text", "") for p in c if isinstance(p, dict) and isinstance(p.get("text"), str))
    return "".join(out)


def default_for(req, messages, engine):
    spec = _load()
    if not spec or not spec["bias"] or req.get("logit_bias"):
        return None
    text = _text(messages)
    if spec["unlock"] and any(ch in spec["unlock"] for ch in text):
        return None
    low = text.lower()
    if any(w in low for w in spec.get("words", [])):
        return None
    return checked({"logit_bias": spec["bias"]}, engine)
