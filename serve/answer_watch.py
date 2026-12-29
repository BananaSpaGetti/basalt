from __future__ import annotations

import os
import re
from collections import Counter, deque

GRAM = 32
WINDOW = 512
SHARE = 0.8
DISTINCT = 12
CHECK_EVERY = 32
FENCE_COPIES = 32
PROMPT_COPIES = 16
ASKED_COPIES = 256
ASK_TOKENS = 1500
MASK = (1 << 61) - 1
BASE = 1000003
TOP = pow(BASE, GRAM - 1, MASK)
ASKED = re.compile(r"ซ้ำ|วนไป|\brepeat|\bover and over\b|"
                   r"[0-9๐-๙]+\s*(?:ครั้ง|รอบ|จบ|เที่ยว|บรรทัด|แถว|ชุด|times\b|copies\b|lines\b|rows\b)", re.IGNORECASE)


def copies_limit(name: str = "BASALT_ANSWER_COPIES") -> int:
    try:
        return max(0, int(os.environ.get(name, "0")))
    except ValueError:
        return 0


def gram_hashes(ids):
    h = 0
    for i, t in enumerate(ids):
        if i >= GRAM:
            h = (h - (ids[i - GRAM] + 1) * TOP) % MASK
        h = (h * BASE + t + 1) % MASK
        if i >= GRAM - 1:
            yield h


class CopyWatch:
    def __init__(self, copies: int, window: int, share: float, distinct: int = DISTINCT):
        self.copies, self.window, self.share, self.distinct = copies, window, share, distinct
        self.clear()

    def clear(self) -> None:
        self.last = deque()
        self.kinds = Counter()
        self.hash = 0
        self.seen = {}
        self.recent = deque()
        self.high = 0
        self.n = 0

    def push(self, t) -> None:
        t = int(t)
        self.n += 1
        if len(self.last) == GRAM:
            old = self.last.popleft()
            self.hash = (self.hash - (old + 1) * TOP) % MASK
            self.kinds[old] -= 1
            if not self.kinds[old]:
                del self.kinds[old]
        self.last.append(t)
        self.kinds[t] += 1
        self.hash = (self.hash * BASE + t + 1) % MASK
        if len(self.last) < GRAM:
            return
        before = -1
        if len(self.kinds) >= self.distinct:
            before = self.seen.get(self.hash, 0)
            self.seen[self.hash] = before + 1
        self.recent.append((before, self.hash))
        self.high += before >= self.copies
        if len(self.recent) > self.window:
            self.high -= self.recent.popleft()[0] >= self.copies

    def full(self) -> bool:
        return len(self.recent) >= self.window and self.high >= self.share * self.window


class AnswerWatch(CopyWatch):
    def __init__(self, prompt=None, decode=None, copies=None):
        super().__init__(copies_limit() if copies is None else copies, WINDOW, SHARE)
        self.prompt, self.decode = prompt, decode
        self.fenced, self.carry = False, ""
        self.asked = None
        self.prompt_grams = None

    def token(self, t, piece: str = "") -> str:
        if not self.copies:
            return ""
        self._fence(piece)
        self.push(t)
        if self.n % CHECK_EVERY or not self.full():
            return ""
        try:
            limit = self._limit()
        except Exception as e:
            print(f"[server] answer watch: prompt not readable ({type(e).__name__}: {e}), leaving the answer alone", flush=True)
            limit = ASKED_COPIES
        high = sum(before >= limit for before, _ in self.recent)
        if high < SHARE * WINDOW:
            return ""
        return f"copied the same passages {limit} times or more ({round(100 * high / WINDOW)}% of the last {WINDOW} tokens)"

    def _fence(self, piece: str) -> None:
        scan = self.carry + piece
        marks = scan.count("```")
        if marks % 2:
            self.fenced = not self.fenced
        rest = scan[scan.rfind("```") + 3:] if marks else scan
        self.carry = rest[len(rest.rstrip("`")):][-2:]

    def _limit(self) -> int:
        limit = max(self.copies, FENCE_COPIES) if self.fenced else self.copies
        if self.prompt is None:
            return limit
        if self.asked is None:
            ids = self.prompt.ids() if hasattr(self.prompt, "ids") else self.prompt
            ids = [int(t) for t in ids]
            self.asked = bool(self.decode and ASKED.search(self.decode(ids[-ASK_TOKENS:])))
            self.prompt_grams = set(gram_hashes(ids))
        if self.asked:
            limit = max(limit, ASKED_COPIES)
        if sum(h in self.prompt_grams for _, h in self.recent) >= WINDOW / 2:
            limit = max(limit, PROMPT_COPIES)
        return limit
