"""Tests for the parts that decide the numbers: scoring, search and sampling. No network, no keys."""
import os, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
RUNPY = os.path.join(os.path.dirname(HERE), "harness", "run.py")
src = open(RUNPY).read().replace(
    'LOG = open(os.path.join(RES, f"{RUN[\'stage\']}-calls.jsonl"), "a")', 'LOG = open(os.devnull, "a")')
R = type(sys)("R")
R.__dict__["__file__"] = RUNPY
exec(compile(src.split('if __name__ == "__main__":')[0], RUNPY, "exec"), R.__dict__)


class Correct(unittest.TestCase):
    def test_number_exact_and_rounding(self):
        self.assertTrue(R.correct("39.33", 39.33, "arithmetic"))
        self.assertTrue(R.correct("39.3", 39.33, "arithmetic"))      # within 1.1%
        self.assertFalse(R.correct("41", 39.33, "arithmetic"))

    def test_number_scale(self):
        self.assertTrue(R.correct("1200000", "1.2", "span"))          # millions written out
        self.assertTrue(R.correct("12.5", "0.125", "arithmetic"))      # percent vs fraction

    def test_negative_in_brackets(self):
        self.assertTrue(R.correct("-168", "(168)", "span"))

    def test_spans_need_every_item(self):
        self.assertTrue(R.correct("Cost of sales; Interest expense", ["cost of sales", "interest expense"], "multi-span"))
        self.assertFalse(R.correct("Cost of sales", ["cost of sales", "interest expense"], "multi-span"))

    def test_empty_prediction(self):
        self.assertFalse(R.correct("", 5, "count"))


class Search(unittest.TestCase):
    def test_bm25_puts_the_matching_piece_first(self):
        docs = ["Revenue by segment for 2019 and 2018", "Other revenues were 27 in 2019", "Employee headcount"]
        self.assertEqual(R.bm25_rank("What were other revenues in 2019?", docs)[0], 1)


class Sample(unittest.TestCase):
    def test_stratified_is_balanced_and_repeatable(self):
        qs = [{"answer_from": a, "id": i} for i, a in enumerate(["table", "text", "table-text"] * 20)]
        a, b = R.stratified(qs, 5, 7), R.stratified(qs, 5, 7)
        self.assertEqual(a, b)
        self.assertEqual(sorted(x["answer_from"] for x in a).count("text"), 5)


if __name__ == "__main__":
    unittest.main()
