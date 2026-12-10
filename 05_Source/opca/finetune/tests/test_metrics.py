import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opca_ft import metrics  # noqa: E402

import evaluate  # noqa: E402


class Metrics(unittest.TestCase):
    def test_exact_match_ignores_trailing_whitespace_and_extra_lines(self):
        self.assertEqual(metrics.exact_match("return x;  ", "return x;"), 1.0)
        self.assertEqual(metrics.exact_match("return x;\n}\nint y;", "return x;"), 1.0)  # judged on one line
        self.assertEqual(metrics.exact_match("a\nb\n", "a\nb"), 1.0)
        self.assertEqual(metrics.exact_match("a\nc", "a\nb"), 0.0)
        self.assertEqual(metrics.exact_match("", "x"), 0.0)

    def test_edit_similarity(self):
        self.assertEqual(metrics.edit_similarity("abc", "abc"), 1.0)
        self.assertAlmostEqual(metrics.edit_similarity("abd", "abc"), 2 / 3)
        self.assertEqual(metrics.edit_similarity("", "abc"), 0.0)
        self.assertEqual(metrics.edit_similarity("", ""), 1.0)
        self.assertEqual(metrics.levenshtein("kitten", "sitting"), 3)

    def test_paired_bootstrap(self):
        a = [0.0] * 50 + [1.0] * 50
        b = [1.0] * 100
        r = metrics.paired_bootstrap(a, b, iters=2000)
        self.assertAlmostEqual(r["delta"], 0.5)
        self.assertGreater(r["ci_low"], 0.3)
        self.assertLess(r["p_le_zero"], 0.01)
        same = metrics.paired_bootstrap(a, a, iters=500)
        self.assertEqual((same["delta"], same["ci_low"], same["ci_high"]), (0.0, 0.0, 0.0))

    def test_mcnemar(self):
        self.assertEqual(metrics.mcnemar([1, 0], [1, 0])["p_value"], 1.0)
        r = metrics.mcnemar([0] * 20, [1] * 20)
        self.assertEqual((r["only_base"], r["only_tuned"]), (0, 20))
        self.assertLess(r["p_value"], 1e-5)
        self.assertGreater(metrics.mcnemar([1, 0, 1, 0], [0, 1, 0, 1])["p_value"], 0.5)

    def test_acceptance_rules(self):
        self.assertTrue(evaluate.beats_base({"delta": 0.05, "ci_low": 0.01}))
        self.assertFalse(evaluate.beats_base({"delta": 0.05, "ci_low": -0.01}))  # not distinguishable from noise
        self.assertFalse(evaluate.beats_base({"delta": 0.0, "ci_low": 0.0}))
        self.assertTrue(evaluate.no_regression(-0.9, 1.0))
        self.assertTrue(evaluate.no_regression(2.0, 1.0))
        self.assertFalse(evaluate.no_regression(-1.2, 1.0))

    def test_report_markdown(self):
        rep = {"tolerance_points": 1.0, "accepted": True,
               "in_domain": {"samples": 2, "beats_base": True,
                             "em": {"base": 0.1, "tuned": 0.3, "delta": 0.2, "ci_low": 0.1, "ci_high": 0.3},
                             "es": {"base": 0.5, "tuned": 0.6, "delta": 0.1, "ci_low": 0.0, "ci_high": 0.2},
                             "em_line": {"n": 2, "base": 0.1, "tuned": 0.3}},
               "humaneval_single_line": {"tasks": 3, "pass@1_base": 50.0, "pass@1_tuned": 50.0, "delta_points": 0.0,
                                         "no_regression": True, "mcnemar": {"p_value": 1.0},
                                         "bootstrap": {"ci_low": -1.0, "ci_high": 1.0}}}
        md = evaluate.render_markdown(rep)
        self.assertIn("| exact match | 10.0% | 30.0% | +20.0 (+10.0 to +30.0) |", md)
        self.assertIn("**Accepted: yes**", md)


if __name__ == "__main__":
    unittest.main()
