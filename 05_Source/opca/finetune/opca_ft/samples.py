"""Fill-in-the-middle samples cut from source files the way an IDE produces them, plus repository
context picked the way opca-contextd would (other files, lexically related, stable path order).

Kinds (weights configurable):
  line       the cursor somewhere in a line, the middle is the rest of that line (inline completion);
  multiline  the cursor after a line's indentation, the middle is that line and the more-indented
             block under it, or 2-6 lines (whole-statement completion);
  span       a random span of 8-256 characters, may cross lines (general infilling, keeps the
             model's FIM ability broad).
Standard library only; deterministic for a given seed.
"""

from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .corpus import SourceFile

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
STOP = set("""
and are auto bool break case catch char class const constexpr continue def default delete do double elif else enum
except explicit extern false final float for from function if import include inline int let long namespace new none
not null nullptr operator or override pass private protected public raise return self short signed sizeof static
struct switch template the this throw true try typedef typename unsigned using var virtual void volatile while with
std string vector size_t const_cast static_cast
""".split())

PREFIX_CHARS = 12000  # text kept before tokenization (the layout budget then applies in tokens)
SUFFIX_CHARS = 3000


@dataclass
class Sample:
    id: str
    repo: str
    path: str
    language: str
    kind: str
    prefix: str
    suffix: str
    middle: str
    extra: List[Dict[str, str]] = field(default_factory=list)

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class ContextChunk:
    repo: str
    path: str
    start_line: int
    text: str
    idents: frozenset

    @property
    def name(self) -> str:
        return f"{self.repo}/{self.path}"


class ContextIndex:
    """Windows of other files, scored by idf-weighted identifier overlap (a stand-in for the context
    engine's retrieval, good enough to teach the model to use the [SEP] sections)."""

    def __init__(self, files: Sequence[SourceFile], window_lines: int = 40, max_chunk_chars: int = 2400):
        self.chunks: List[ContextChunk] = []
        for f in files:
            lines = f.text.split("\n")
            for start in range(0, len(lines), window_lines):
                text = "\n".join(lines[start:start + window_lines])
                if len(text.strip()) < 40:
                    continue
                text = text[:max_chunk_chars]
                if not text.endswith("\n"):
                    text += "\n"
                ids = frozenset(i for i in IDENT.findall(text) if i.lower() not in STOP)
                if ids:
                    self.chunks.append(ContextChunk(f.repo, f.path, start + 1, text, ids))
        self.postings: Dict[str, List[int]] = defaultdict(list)
        for n, c in enumerate(self.chunks):
            for i in c.idents:
                self.postings[i].append(n)
        total = max(1, len(self.chunks))
        self.idf = {i: math.log(1 + total / len(p)) for i, p in self.postings.items()}

    def query(self, text: str, exclude: Tuple[str, str], k: int) -> List[ContextChunk]:
        q = {i for i in IDENT.findall(text) if i.lower() not in STOP}
        scores: Dict[int, float] = defaultdict(float)
        for i in q:
            for n in self.postings.get(i, ()):
                scores[n] += self.idf[i]
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        out = []
        for n, s in ranked:
            c = self.chunks[n]
            if (c.repo, c.path) == exclude or s < 4.0:
                continue
            out.append(c)
            if len(out) == k:
                break
        # opca-contextd hands chunks over in a stable (repository, path, line) order, not by score.
        return sorted(out, key=lambda c: (c.repo, c.path, c.start_line))


def _line_bounds(text: str) -> List[Tuple[int, int]]:
    bounds, start = [], 0
    for line in text.split("\n"):
        bounds.append((start, start + len(line)))
        start += len(line) + 1
    return bounds


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _cursor_in_line(rng: random.Random, line: str) -> Optional[int]:
    """A cursor position an editor would ask a completion at: after the indentation, at a word or
    punctuation boundary, leaving at least 2 characters of the line to complete."""
    ind = _indent(line)
    body_end = len(line.rstrip())
    if body_end - ind < 4:
        return None
    candidates = [i for i in range(ind, body_end - 1)
                  if i == ind or not (line[i - 1].isalnum() or line[i - 1] == "_") or not (line[i].isalnum() or line[i] == "_")]
    return rng.choice(candidates) if candidates else None


def make_sample(rng: random.Random, f: SourceFile, kind: str) -> Optional[Tuple[int, int]]:
    """Returns the (begin, end) byte span of the middle in f.text, or None if this file offers none."""
    text = f.text
    bounds = _line_bounds(text)
    lines = text.split("\n")
    code_lines = [n for n, l in enumerate(lines) if len(l.strip()) >= 4]
    if not code_lines:
        return None
    if kind == "line":
        for _ in range(8):
            n = rng.choice(code_lines)
            c = _cursor_in_line(rng, lines[n])
            if c is not None:
                b, e = bounds[n]
                return b + c, b + len(lines[n].rstrip())
        return None
    if kind == "multiline":
        for _ in range(8):
            n = rng.choice(code_lines)
            ind = _indent(lines[n])
            j = n
            while j + 1 < len(lines) and j - n < 12 and (not lines[j + 1].strip() or _indent(lines[j + 1]) > ind):
                j += 1
            while j > n and not lines[j].strip():
                j -= 1
            if j == n:
                j = min(len(lines) - 1, n + rng.randint(1, 5))
                while j > n and not lines[j].strip():
                    j -= 1
            if j == n:
                continue
            b = bounds[n][0] + ind
            e = bounds[j][0] + len(lines[j].rstrip())
            if e - b >= 8:
                return b, e
        return None
    if kind == "span":
        if len(text) < 64:
            return None
        length = rng.randint(8, min(256, len(text) // 4))
        b = rng.randint(0, len(text) - length)
        return b, b + length
    raise ValueError(f"unknown kind {kind}")


def samples_for_files(files: Sequence[SourceFile], index: Optional[ContextIndex], seed: int, per_100_lines: float = 3.0,
                      max_per_file: int = 40, kinds: Dict[str, float] = None, context_prob: float = 0.5,
                      max_chunks: int = 3) -> List[Sample]:
    kinds = kinds or {"line": 0.5, "multiline": 0.3, "span": 0.2}
    names, weights = zip(*sorted(kinds.items()))
    out: List[Sample] = []
    for f in files:
        rng = random.Random(f"{seed}:{f.key}")
        n_lines = f.text.count("\n") + 1
        n = min(max_per_file, max(1, round(n_lines * per_100_lines / 100)))
        seen = set()
        for i in range(n):
            kind = rng.choices(names, weights)[0]
            span = make_sample(rng, f, kind)
            if span is None or span in seen:
                continue
            seen.add(span)
            b, e = span
            prefix = f.text[max(0, b - PREFIX_CHARS):b]
            suffix = f.text[e:e + SUFFIX_CHARS]
            middle = f.text[b:e]
            extra = []
            if index is not None and rng.random() < context_prob:
                query = "\n".join(prefix.split("\n")[-40:]) + "\n" + "\n".join(suffix.split("\n")[:10])
                extra = [{"filename": c.name, "text": c.text} for c in index.query(query, (f.repo, f.path), max_chunks)]
            out.append(Sample(f"{f.key}#{b}-{e}", f.repo, f.path, f.language, kind, prefix, suffix, middle, extra))
    return out
