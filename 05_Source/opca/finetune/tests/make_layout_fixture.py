"""Writes tests/fixtures/fim_layout.json: golden cases for the FIM layout, rendered with a byte
tokenizer. The C++ unit test (FimLayout.MatchesTheSharedFixture) and finetune/tests/test_layout.py
both check against it, so the training layout and opca-inferd cannot drift apart.

    python3 finetune/tests/make_layout_fixture.py   # only after an intended layout change
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from opca_ft.layout import Budget, Chunk, FimInput, Special, build_fim_prompt, byte_tokenizer, render  # noqa: E402

NAMES = {1000: "<PRE>", 1001: "<SUF>", 1002: "<MID>", 1003: "<REP>", 1004: "<SEP>", 1005: "<BOS>"}


def special(rep_sep=True, bos=False):
    return Special(pre=1000, suf=1001, mid=1002, rep=1003 if rep_sep else None, sep=1004 if rep_sep else None,
                   bos=1005 if bos else None, add_bos=bos)


CASES = [
    ("plain", FimInput("def f(x):\n    ", "\n", filename="a.py"), special(), Budget()),
    ("extra_chunks", FimInput("total = ", "\n", extra=[Chunk("lib/money.py", "def cents(x):\n    return x\n"),
                                                     Chunk("lib/tax.py", "RATE = 0.2\n")], filename="cart.py", repo="shop"),
     special(), Budget()),
    ("defaults_for_empty_names", FimInput("x", "y", extra=[Chunk("", "z\n")]), special(), Budget()),
    ("prompt_appended", FimInput("a = ", "", prompt="b", filename="m.c"), special(), Budget()),
    ("prefix_over_limit", FimInput("0123456789" * 3, "S", filename="p.txt"), special(), Budget(max_prefix=20)),
    ("suffix_over_limit", FimInput("P", "abcdefghij", filename="s.txt"), special(), Budget(max_suffix=4)),
    ("total_cap_trims_core_and_drops_extra",
     FimInput("p" * 40, "s" * 30, extra=[Chunk("e.txt", "E" * 10)], filename="t"), special(),
     Budget(max_prefix=100, max_suffix=100, max_extra=100, max_total=50)),
    ("oversized_single_chunk_keeps_tail",
     FimInput("pp", "ss", extra=[Chunk("big.txt", "0123456789abcdefghij")], filename="f", repo="r"), special(),
     Budget(max_extra=15)),
    ("only_last_chunks_fit",
     FimInput("pp", "ss", extra=[Chunk("a", "AAAAAAAAAA"), Chunk("b", "BB"), Chunk("c", "CC")], filename="f", repo="r"),
     special(), Budget(max_extra=17)),
    ("no_rep_sep_tokens", FimInput("pre", "suf", extra=[Chunk("x.py", "X")], filename="ignored.py"),
     special(rep_sep=False), Budget()),
    ("bos", FimInput("pre", "suf", filename="b.py"), special(bos=True), Budget()),
    ("utf8", FimInput("s = \"héllo ", "\"\n", filename="u.py"), special(), Budget()),
]


def main():
    cases = []
    for name, inp, sp, budget in CASES:
        p = build_fim_prompt(inp, sp, budget, byte_tokenizer)
        cases.append({
            "name": name,
            "input": {"prefix": inp.prefix, "suffix": inp.suffix, "prompt": inp.prompt,
                      "extra": [{"filename": c.filename, "text": c.text} for c in inp.extra],
                      "filename": inp.filename, "repo": inp.repo},
            "special": {"rep_sep": sp.sep is not None, "bos": sp.add_bos},
            "budget": {"max_prefix": budget.max_prefix, "max_suffix": budget.max_suffix,
                       "max_extra": budget.max_extra, "max_total": budget.max_total},
            "expected": render(p.tokens, NAMES),
            "token_count": len(p.tokens),
            "truncated": p.truncated,
            "sections": {"extra_len": p.extra_len, "header_len": p.header_len, "prefix_begin": p.prefix_begin,
                         "prefix_len": p.prefix_len, "suffix_begin": p.suffix_begin, "suffix_len": p.suffix_len},
        })
    out = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "fixtures", "fim_layout.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"special_names": {str(k): v for k, v in NAMES.items()}, "cases": cases}, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"wrote {len(cases)} cases to {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
