# Author: Mashhood Ali
import unittest
from evaluator import OutputEvaluator
class TestEvaluator(unittest.TestCase):
    def setUp(self): self.ev = OutputEvaluator(["answer", "confidence"])
    def test_valid_grounded(self):
        r = self.ev.evaluate('{"answer":"42","confidence":1}', ["value 42, 1"])
        self.assertTrue(r.passed); self.assertEqual(r.score, 1.0)
    def test_invalid_json(self):
        self.assertIn("invalid_json", self.ev.evaluate("not json").failures)
    def test_missing_key_and_empty(self):
        r = self.ev.evaluate('{"answer":""}')
        self.assertIn("missing_or_empty:answer", r.failures)
        self.assertIn("missing_or_empty:confidence", r.failures)
    def test_hallucinated_number_caught(self):
        r = self.ev.evaluate('{"answer":"777","confidence":1}', ["only 42 and 1"])
        self.assertFalse(r.passed)
    def test_banned_and_length(self):
        ev = OutputEvaluator([], max_chars=10)
        r = ev.evaluate('{"x":"As an AI, hello there friend"}')
        self.assertIn("banned_phrase", r.failures); self.assertIn("too_long", r.failures)
if __name__ == "__main__": unittest.main(verbosity=2)
