import json
import os
import queue
import threading
import time
import uuid

GRAM = 3
WINDOW = 1024
STEP = 128
NOVELTY = 0.35
REPEAT_TOKENS = 96
REPEAT_COPIES = 4
LONG_THINKING = 12000
LEFT_AFTER = 4000
MONTH_FILES = 1000
PROMPT_CHARS = 2_000_000
SETTINGS = ("temperature", "thinking_temperature", "top_p", "top_k", "min_p", "seed", "repeat_penalty",
            "presence_penalty", "frequency_penalty", "script_filter")

_jobs = queue.Queue(maxsize=64)
_worker = None
_lock = threading.Lock()


def exact_repeat(ids):
    seen, best = {}, None
    period = run = 0
    for i in range(GRAM - 1, len(ids)):
        key = tuple(ids[i - GRAM + 1:i + 1])
        at = seen.get(key)
        seen[key] = i
        gap = i - at if at is not None else 0
        if gap and gap == period:
            run += 1
        elif period and ids[i] == ids[i - period]:
            run += 1
        else:
            period, run = gap, (GRAM if gap else 0)
        if period and run >= max(REPEAT_TOKENS, (REPEAT_COPIES - 1) * period) and (best is None or run > best["run"]):
            best = {"run": run, "period": period, "start": i - run - period + 1}
    if best is None:
        return None
    return {"start": max(0, best["start"]), "period": best["period"], "tokens": best["run"] + best["period"],
            "copies": round((best["run"] + best["period"]) / best["period"], 1)}


def low_novelty(ids):
    if len(ids) < WINDOW:
        return None
    first, worst, worst_at = None, 1.0, 0
    for end in range(WINDOW, len(ids) + 1, STEP):
        part = ids[end - WINDOW:end]
        score = len({tuple(part[i:i + GRAM]) for i in range(WINDOW - GRAM + 1)}) / (WINDOW - GRAM + 1)
        if score < worst:
            worst, worst_at = score, end
        if first is None and score < NOVELTY:
            first = end
    if first is None:
        return None
    return {"first_seen": first, "worst": round(worst, 3), "worst_at": worst_at}


def reasons(ids, finish, cancelled, thinking_tokens, wrap_up=None):
    out = {}
    if wrap_up:
        out["closed_for_" + wrap_up] = True
    repeat = exact_repeat(ids)
    if repeat:
        out["repeat"] = repeat
    chant = low_novelty(ids)
    if chant:
        out["chant"] = chant
    if finish == "length":
        out["hit_the_cap"] = True
    if cancelled and len(ids) >= LEFT_AFTER:
        out["client_left"] = True
    if thinking_tokens >= LONG_THINKING:
        out["long_thinking"] = thinking_tokens
    return out


def build(job):
    ids, decode = job["ids"], job["decode"]
    close = job["think_close"]
    closed_at = ids.index(close) if close in ids else None
    thinking_tokens = closed_at if closed_at is not None else (len(ids) if job["thinking"] else 0)
    why = reasons(ids, job["finish"], job["cancelled"], thinking_tokens, job["wrap_up"])
    if not why:
        return None
    record = {"id": uuid.uuid4().hex[:12], "time": job["time"], "model": job["model"], "api": job["api"], "why": why,
              "finish": job["finish"], "client_left": job["cancelled"], "prompt_tokens": len(job["prompt"]),
              "output_tokens": len(ids), "thinking_tokens": thinking_tokens, "thinking_closed": closed_at is not None,
              "settings": job["settings"]}
    if "repeat" in why:
        start, period = why["repeat"]["start"], why["repeat"]["period"]
        record["where"] = "thinking" if job["thinking"] and (closed_at is None or start < closed_at) else "answer"
        record["before"] = decode(ids[max(0, start - 300):start])
        record["unit"] = decode(ids[start:start + period])
    record["output"] = decode(ids)
    record["prompt"] = decode(job["prompt"])[-PROMPT_CHARS:]
    return record


def save(root, record):
    folder = os.path.join(root, "".join(c if c.isalnum() or c in "-_." else "_" for c in record["model"]), record["time"][:7])
    os.makedirs(folder, exist_ok=True)
    if len(os.listdir(folder)) >= MONTH_FILES:
        return None
    name = record["time"][:19].replace("T", "_").replace(":", "") + "_" + "-".join(record["why"]) + "_" + record["id"] + ".json"
    path = os.path.join(folder, name)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)
    return path


def _work():
    while True:
        root, job = _jobs.get()
        try:
            record = build(job)
            path = save(root, record) if record else None
            if path:
                print(f"[server] loop log: {', '.join(record['why'])} -> {path}", flush=True)
        except Exception as e:
            print(f"[server] loop log failed: {type(e).__name__}: {e}", flush=True)
        finally:
            _jobs.task_done()


def note(*args):
    root = os.environ.get("BASALT_LOOP_LOG", "")
    if not root:
        return
    try:
        _note(root, *args)
    except Exception as e:
        print(f"[server] loop log failed: {type(e).__name__}: {e}", flush=True)


def _note(root, service, prompt, ids, finish, cancelled, sampling, thinking, api, wrap_up=None):
    global _worker
    if len(ids) < REPEAT_TOKENS:
        return
    if hasattr(prompt, "ids"):
        prompt = prompt.ids()
    try:
        close = service.think_close_id() if thinking else None
    except Exception:
        close = None
    job = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model": service.model, "api": api, "prompt": list(prompt),
           "ids": list(ids), "finish": finish, "cancelled": bool(cancelled), "thinking": bool(thinking),
           "think_close": close, "wrap_up": wrap_up, "decode": service.tok.decode,
           "settings": {k: v for k, v in (sampling or {}).items() if k in SETTINGS and isinstance(v, (int, float, str))}}
    with _lock:
        if _worker is None:
            _worker = threading.Thread(target=_work, name="loop-log", daemon=True)
            _worker.start()
    try:
        _jobs.put_nowait((root, job))
    except queue.Full:
        print("[server] loop log: busy, one reply not checked", flush=True)
