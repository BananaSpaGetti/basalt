from __future__ import annotations

import os
import random
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from serve.service_think import ThinkWatch  # noqa: E402
from serve.tests import test_loop_log as base  # noqa: E402

RNG = random.Random(5)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
BITS = "".join(f"{LETTERS[i]}={i} -> {i:06b}\n" for i in (RNG.randrange(64) for _ in range(900)))
PLAN = "Let me reconsider the whole thing. The page needs a login, the login needs an index, and the index is on the page. "
CIRCLE = "".join(PLAN + RNG.choice(("Hmm. ", "OK wait. ", "Actually, no. ", "Right. ")) for _ in range(60))


class CirclingEngine(base.LoopingEngine):
    thought = base.FRESH + CIRCLE


class FewWordsEngine(base.LoopingEngine):
    thought = base.FRESH + "no. go. on. \n" * 500


class DecodingEngine(base.LoopingEngine):
    thought = BITS


class ServiceTest(unittest.TestCase):
    def reply(self, engine, copies="2", novelty="0"):
        with mock.patch.dict(os.environ, {"BASALT_THINK_COPIES": copies}):
            return base.LoopLogTest().reply(engine, novelty=novelty)

    def test_circling_thinking_is_closed_answered_and_recorded(self):
        for engine_class in (CirclingEngine, FewWordsEngine, base.LoopingEngine):
            with self.subTest(engine=engine_class.__name__):
                engine, content, reasoning, records = self.reply(engine_class)
                self.assertEqual((content.strip(), engine.passes), (base.ANSWER, 2))
                self.assertGreater(len(reasoning), 3000 + 1400)
                self.assertLess(len(reasoning), 3000 + 3000)
                self.assertIn("closed_for_loop", records[0]["why"])

    def test_decoding_work_is_left_alone(self):
        engine, content, reasoning, _ = self.reply(DecodingEngine)
        self.assertEqual((content.strip(), engine.passes), (base.ANSWER, 1))
        self.assertEqual(reasoning.strip(), BITS.strip())
        engine, _, reasoning, _ = self.reply(DecodingEngine, copies="0", novelty="0.35")
        self.assertEqual(engine.passes, 2)
        self.assertLess(len(reasoning), len(BITS) / 2)

    def test_both_off(self):
        engine, _, reasoning, _ = self.reply(CirclingEngine, copies="0")
        self.assertEqual(engine.passes, 1)
        self.assertEqual(reasoning.strip(), CirclingEngine.thought.strip())


class WatchTest(unittest.TestCase):
    def watch(self, copies="2"):
        with mock.patch.dict(os.environ, {"BASALT_THINK_COPIES": copies, "BASALT_THINK_NOVELTY": "0"}):
            return ThinkWatch()

    def test_a_text_written_twice_is_fine(self):
        watch = self.watch()
        draft = [RNG.randrange(5000) for _ in range(3000)]
        for t in draft + draft:
            watch.token(t, True)
            self.assertEqual(watch.stagnated("x", True, 0), "")
        hit = 0
        for t in draft:
            watch.token(t, True)
            hit += bool(watch.stagnated("x", True, 0))
        self.assertGreater(hit, 0)

    def test_leaving_the_thinking_starts_over(self):
        watch = self.watch()
        part = [RNG.randrange(5000) for _ in range(500)]
        for t in part * 8:
            watch.token(t, True)
        self.assertNotEqual(watch.stagnated("x", True, 0), "")
        watch.token(1, False)
        self.assertEqual(watch.stagnated("x", True, 0), "")
        for t in part * 2:
            watch.token(t, True)
            self.assertEqual(watch.stagnated("x", True, 0), "")

    def test_bad_value_means_off(self):
        self.assertEqual(self.watch("many").copied.copies, 0)


if __name__ == "__main__":
    unittest.main()
