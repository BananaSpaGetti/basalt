from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from serve import loop_log  # noqa: E402
from serve.answer_watch import AnswerWatch  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.tests.test_server import ROOT  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

RNG = random.Random(11)
TOK = ByteTokenizer()


def words(n):
    return " ".join("".join(RNG.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(RNG.randint(3, 9))) for _ in range(n))


INTRO = words(120) + "\n\n"
ESSAY = "# History of the city\n\n" + words(45) + "\n\n"
SORRY = ("*(Sorry for the mistake, writing it again.)*\n\n", "*(I am truly sorry.)*\n\n", "*(Here is the full answer.)*\n\n")
LOOPING = INTRO + "".join(ESSAY + SORRY[i % 3] for i in range(60))
CLEAN = INTRO + words(900)


class Engine:
    def __init__(self, text, burst):
        self.tokens = TOK.encode(text) + TOK.encode("<|im_end|>", parse_special=True)
        self.burst, self.max_context, self.last, self.sent = burst, 60000, None, 0
        self.more = False

    def eos_ids(self):
        return set()

    def has_buffered_token(self):
        return self.more

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        out = self.tokens[:max_new]
        try:
            for i, t in enumerate(out):
                if cancel.is_set():
                    return
                self.more = (i + 1) % self.burst != 0 and i + 1 < len(out)
                self.sent += 1
                yield t
        finally:
            self.more = False
            self.last = {"finish": "stop", "reused": 0}


class ServiceTest(unittest.TestCase):
    def reply(self, text, copies="4", burst=1, ask="tell me about the city", tools=None):
        engine = Engine(text, burst)
        service = Service(engine, TOK, ChatTemplate((ROOT / "serve" / "chat_template.jinja").read_text(encoding="utf-8")), "fake")
        ids, thinking, max_new = service.prepare([{"role": "user", "content": ask}], tools, {"enable_thinking": False}, 30000)
        content, done = "", None
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"BASALT_LOOP_LOG": folder, "BASALT_ANSWER_COPIES": copies}):
            for kind, ev in service.run(ids, thinking, tools or [], max_new, None, threading.Event()):
                if kind == "event" and ev.kind == "content":
                    content += ev.text or ""
                elif kind == "done":
                    done = ev
            loop_log._jobs.join()
            records = [json.loads(p.read_text(encoding="utf-8")) for p in Path(folder).rglob("*.json")]
        return engine, content, done, records

    def test_copied_essay_is_ended_and_recorded(self):
        for burst in (1, 7, 64, 500):
            with self.subTest(burst=burst):
                engine, content, done, records = self.reply(LOOPING, burst=burst)
                self.assertEqual(done["finish"], "stop")
                self.assertTrue(LOOPING.startswith(content))
                self.assertGreater(content.count("# History"), 4)
                self.assertLess(content.count("# History"), 9)
                self.assertEqual(len(content), engine.sent)
                self.assertEqual(len(records), 1)
                self.assertIn("closed_for_answer_loop", records[0]["why"])

    def test_with_tools_the_cut_reply_is_not_written_again(self):
        tools = [{"type": "function", "function": {"name": "look", "description": "look", "parameters": {"type": "object", "properties": {}}}}]
        _, content, done, _ = self.reply(LOOPING, burst=64, tools=tools)
        self.assertEqual(done["finish"], "stop")
        self.assertLess(content.count("# History"), 9)
        self.assertNotIn("tool_markup_retry", done)

    def test_off_by_default_value(self):
        _, content, _, _ = self.reply(LOOPING, copies="0")
        self.assertEqual(content, LOOPING)

    def test_clean_answer_is_left_alone(self):
        _, content, _, records = self.reply(CLEAN, burst=64)
        self.assertEqual(content, CLEAN)
        self.assertEqual(records, [])

    def test_asked_for_repeats_are_left_alone(self):
        line = "I will not be late for class ever again.\n"
        for ask in ("write the line 100 times", "เขียนประโยคนี้ 100 ครั้ง", "เขียนประโยคนี้ซ้ำ ๆ"):
            with self.subTest(ask=ask):
                _, content, _, _ = self.reply(line * 100, ask=ask)
                self.assertEqual(content.strip(), (line * 100).strip())


class WatchTest(unittest.TestCase):
    def cut(self, text, prompt="", copies=4):
        watch = AnswerWatch(TOK.encode(prompt), TOK.decode, copies)
        for i, t in enumerate(TOK.encode(text)):
            if watch.token(t, chr(t) if t < 128 else ""):
                return i + 1
        return None

    def test_loop_is_found(self):
        self.assertIsNotNone(self.cut(ESSAY * 30))

    def test_two_or_three_versions_are_fine(self):
        self.assertIsNone(self.cut((words(20) + "\n" + ESSAY) * 4))

    def test_low_variety_data_is_fine(self):
        self.assertIsNone(self.cut("0, 0, 0, 0, 1, 0, 0, 0,\n" * 400))

    def test_code_fence_gets_more_room(self):
        block = "def step(value):\n    return value + compute(value)\n\n"
        self.assertIsNotNone(self.cut(block * 25))
        self.assertIsNone(self.cut("```python\n" + block * 25 + "```\n"))
        self.assertIsNotNone(self.cut("```python\n" + block * 80 + "```\n"))

    def test_fence_split_between_tokens(self):
        watch = AnswerWatch([], TOK.decode, 4)
        for piece in ("`", "``", "py", "``", "`", "x"):
            watch._fence(piece)
        self.assertFalse(watch.fenced)
        watch._fence("```")
        self.assertTrue(watch.fenced)

    def test_text_from_the_prompt_gets_more_room(self):
        self.assertIsNone(self.cut(ESSAY * 12, prompt="fix this file:\n" + ESSAY * 12))
        self.assertIsNotNone(self.cut(ESSAY * 40, prompt="fix this file:\n" + ESSAY))

    def test_unreadable_prompt_does_not_break_the_reply(self):
        watch = AnswerWatch(["x"], TOK.decode, 4)
        self.assertEqual("".join(watch.token(t) for t in TOK.encode(ESSAY * 30)), "")


if __name__ == "__main__":
    unittest.main()
