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
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.service_think import ThinkWatch  # noqa: E402
from serve.tests.test_server import ROOT  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

RNG = random.Random(7)
FRESH = "".join(RNG.choice("abcdefghijklmnopqrstuvwxyz ") for _ in range(3000))
CHANT = "OK, clicking index 2. FINAL. DONE. Hmm, OK, actually clicking now. "
ANSWER = "The answer is 2."


class LoopingEngine(MockEngine):
    thought = FRESH + CHANT * 200

    def __init__(self, tok):
        super().__init__(tok, "x", max_context=60000)
        self.passes = 0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.passes += 1
        text = self.tok.decode(ids)
        out = ANSWER if text.endswith("</think>\n\n") else self.thought + "</think>\n\n" + ANSWER
        for t in (self.tok.encode(out) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            yield t


class CleanEngine(LoopingEngine):
    thought = FRESH


class LoopLogTest(unittest.TestCase):
    def reply(self, engine_class, leave_after=None, novelty="0.35"):
        tok = ByteTokenizer()
        engine = engine_class(tok)
        service = Service(engine, tok, ChatTemplate((ROOT / "serve" / "chat_template.jinja").read_text(encoding="utf-8")), "fake")
        ids, thinking, max_new = service.prepare([{"role": "user", "content": "pick one"}], None, {}, 30000)
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"BASALT_LOOP_LOG": folder, "BASALT_THINK_NOVELTY": novelty}):
            events = service.run(ids, thinking, [], max_new, None, threading.Event())
            content = reasoning = ""
            for kind, ev in events:
                if kind != "event":
                    continue
                if ev.kind == "content":
                    content += ev.text or ""
                elif ev.kind == "reasoning":
                    reasoning += ev.text or ""
                if leave_after and len(reasoning) >= leave_after:
                    events.close()
                    break
            loop_log._jobs.join()
            records = [json.loads(p.read_text(encoding="utf-8")) for p in Path(folder).rglob("*.json")]
        return engine, content, reasoning, records

    def test_chant_in_thinking_is_closed_answered_and_recorded(self):
        engine, content, reasoning, records = self.reply(LoopingEngine)
        self.assertEqual(content.strip(), ANSWER)
        self.assertEqual(engine.passes, 2)
        self.assertLess(len(reasoning), 3000 + 1100)
        self.assertEqual(len(records), 1)
        self.assertIn("closed_for_loop", records[0]["why"])
        self.assertIn("pick one", records[0]["prompt"])
        self.assertIn(CHANT, records[0]["output"])

    def test_clean_reply_is_left_alone(self):
        engine, content, reasoning, records = self.reply(CleanEngine)
        self.assertEqual((content.strip(), engine.passes, records), (ANSWER, 1, []))
        self.assertEqual(len(reasoning.strip()), len(FRESH.strip()))

    def test_rule_off_still_records_what_the_client_left(self):
        engine, _, _, records = self.reply(LoopingEngine, leave_after=9000, novelty="0")
        self.assertEqual(engine.passes, 1)
        self.assertEqual(records[0]["where"], "thinking")
        self.assertEqual(len(records[0]["unit"]), len(CHANT))
        self.assertTrue(records[0]["client_left"])

    def test_off_without_a_folder(self):
        with mock.patch.dict(os.environ, {"BASALT_LOOP_LOG": ""}), mock.patch.object(loop_log, "_note") as inner:
            loop_log.note(None, [], [1] * 500, "stop", False, {}, True, "/v1/chat/completions", None)
        inner.assert_not_called()

    def test_answer_text_does_not_count(self):
        watch = ThinkWatch()
        for t in [1, 2, 3] * 1000:
            watch.token(t, False)
        self.assertEqual(watch.stagnated("x", False, 0), "")


if __name__ == "__main__":
    unittest.main()
