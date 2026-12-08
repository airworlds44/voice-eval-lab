import unittest
from voice_eval import distance, evaluate, words

class MetricsTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(words("DON’T, stop!"), ["don't", "stop"])
    def test_insert_delete_substitute(self):
        self.assertEqual(distance(["a", "b"], ["c", "b", "d"]), 2)
        self.assertEqual(distance(["a", "b"], []), 2)
    def test_micro_average_and_single_case(self):
        def row(i, c, ref, pred):
            return dict(case_id=i, condition=c, reference=ref, prediction=pred, latency_ms="10")
        result = evaluate([row("a", "quiet", "hello world!", "hello world"),
                           row("b", "noise", "hello", "")])
        self.assertAlmostEqual(result["overall"]["word_error_rate"], 1/3)
        self.assertIsNone(result["conditions"]["quiet"]["p95_latency_ms"])
    def test_repeated_case_rejected(self):
        case = dict(case_id="a", condition="quiet", reference="a", prediction="a", latency_ms="10")
        with self.assertRaises(ValueError):
            evaluate([case, case])

