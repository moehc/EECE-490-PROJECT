"""The Python FIM layout against the golden cases the C++ unit test checks too."""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from opca_ft.layout import Budget, Chunk, FimInput, Special, build_fim_prompt, byte_tokenizer, render  # noqa: E402

FIXTURE = os.path.join(HERE, "..", "..", "tests", "fixtures", "fim_layout.json")


class LayoutMatchesInferd(unittest.TestCase):
    def test_golden_cases(self):
        with open(FIXTURE, encoding="utf-8") as f:
            fx = json.load(f)
        names = {int(k): v for k, v in fx["special_names"].items()}
        self.assertGreaterEqual(len(fx["cases"]), 10)
        for c in fx["cases"]:
            with self.subTest(c["name"]):
                i = c["input"]
                inp = FimInput(i["prefix"], i["suffix"], i["prompt"], [Chunk(e["filename"], e["text"]) for e in i["extra"]],
                               i["filename"], i["repo"])
                rs = c["special"]["rep_sep"]
                sp = Special(1000, 1001, 1002, rep=1003 if rs else None, sep=1004 if rs else None,
                             bos=1005 if c["special"]["bos"] else None, add_bos=c["special"]["bos"])
                b = c["budget"]
                p = build_fim_prompt(inp, sp, Budget(b["max_prefix"], b["max_suffix"], b["max_extra"], b["max_total"]),
                                     byte_tokenizer)
                self.assertEqual(render(p.tokens, names), c["expected"])
                self.assertEqual(len(p.tokens), c["token_count"])
                self.assertEqual(p.truncated, c["truncated"])
                sec = c["sections"]
                self.assertEqual((p.extra_len, p.header_len, p.prefix_begin, p.prefix_len, p.suffix_begin, p.suffix_len),
                                 (sec["extra_len"], sec["header_len"], sec["prefix_begin"], sec["prefix_len"],
                                  sec["suffix_begin"], sec["suffix_len"]))

    def test_prompt_never_exceeds_the_total_budget(self):
        sp = Special(1000, 1001, 1002, rep=1003, sep=1004)
        for total in (8, 20, 64, 300):
            inp = FimInput("p" * 500, "s" * 500, extra=[Chunk("a", "x" * 100), Chunk("b", "y" * 50)], filename="f")
            p = build_fim_prompt(inp, sp, Budget(400, 400, 400, total), byte_tokenizer)
            self.assertLessEqual(len(p.tokens), max(total, 3 + 3), total)  # markers and header always stay


if __name__ == "__main__":
    unittest.main()
