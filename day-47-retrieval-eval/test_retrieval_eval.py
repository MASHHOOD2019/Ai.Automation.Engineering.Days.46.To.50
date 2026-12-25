import unittest

from retrieval_eval import TfidfIndex, evaluate

CORPUS = {
    "refund-policy": "Customers may request a refund within 30 days of purchase.",
    "shipping": "Orders ship within two business days with tracking.",
    "warranty": "Every device includes a two year warranty covering defects.",
    "password-reset": "Reset your password from the account settings page.",
    "billing": "Invoices and payment receipts are emailed after checkout.",
}
GOLDEN = [
    {"query": "how do I get a refund", "relevant": ["refund-policy"]},
    {"query": "warranty coverage for defects", "relevant": ["warranty"]},
    {"query": "forgot password reset", "relevant": ["password-reset"]},
    {"query": "invoice receipt payment", "relevant": ["billing"]},
]


class RetrievalEvalTest(unittest.TestCase):
    def test_golden_set_scores(self):
        m = evaluate(TfidfIndex(CORPUS), GOLDEN, k=3)
        self.assertEqual(m.queries, 4)
        self.assertEqual(m.recall_at_k, 1.0)
        self.assertGreaterEqual(m.mrr, 0.75)

    def test_ranking_is_deterministic(self):
        index = TfidfIndex(CORPUS)
        self.assertEqual(index.search("refund purchase", 3),
                         index.search("refund purchase", 3))
        self.assertEqual(index.search("refund purchase", 1), ["refund-policy"])

    def test_unknown_relevant_doc_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(TfidfIndex(CORPUS),
                     [{"query": "x", "relevant": ["nope"]}])

    def test_empty_inputs_rejected(self):
        with self.assertRaises(ValueError):
            TfidfIndex({})
        with self.assertRaises(ValueError):
            evaluate(TfidfIndex(CORPUS), [])

    def test_no_match_returns_nothing_not_noise(self):
        self.assertEqual(TfidfIndex(CORPUS).search("quantum chromodynamics", 3),
                         [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
