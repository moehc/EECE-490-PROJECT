"""The fill-in-the-middle prompt layout of opca-inferd, in token space.

A port of services/inferd/src/fim.cpp (build_fim_prompt). Training samples are built with it so the
adapter learns exactly the prompts it will see in production: the same section order, the same
separately tokenized pieces, and the same budget cuts. tests/fixtures/fim_layout.json holds golden
cases checked by both the C++ unit tests and finetune/tests/test_layout.py.

Layout:
    [REP]repo\\n [SEP]file_a\\n<chunk a> [SEP]file_b\\n<chunk b> ...   extra context (only when there is any)
    [SEP]current_file\\n                                               current file header
    [BOS]? [PRE]<prefix><prompt> [SUF]<suffix> [MID]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

Tokenize = Callable[[str], List[int]]

PREFIX_DROP_STEP = 128  # kPrefixDropStep
CHUNK_SEPARATOR = "\n\n--- snippet ---\n\n"  # used when the model has no [SEP] token


@dataclass
class Chunk:
    filename: str
    text: str


@dataclass
class FimInput:
    prefix: str
    suffix: str
    prompt: str = ""
    extra: List[Chunk] = field(default_factory=list)  # most relevant last
    filename: str = ""
    repo: str = ""


@dataclass
class Special:
    pre: int
    suf: int
    mid: int
    rep: Optional[int] = None
    sep: Optional[int] = None
    bos: Optional[int] = None
    add_bos: bool = False


@dataclass
class Budget:
    max_prefix: int = 1024
    max_suffix: int = 256
    max_extra: int = 2048
    max_total: int = 4096


@dataclass
class FimPrompt:
    tokens: List[int]
    extra_len: int
    header_len: int
    prefix_begin: int
    prefix_len: int
    suffix_begin: int
    suffix_len: int
    truncated: bool


def _prefix_drop(over: int, limit: int, available: int) -> int:
    step = max(1, min(PREFIX_DROP_STEP, limit // 8))
    return min(available, (over + step - 1) // step * step)


def build_fim_prompt(inp: FimInput, sp: Special, budget: Budget, tokenize: Tokenize) -> FimPrompt:
    truncated = False

    chunk_tokens: List[List[int]] = []
    for c in inp.extra:
        t: List[int] = []
        if sp.sep is not None:
            t.append(sp.sep)
            t += tokenize((c.filename or "snippet") + "\n")
        else:
            t += tokenize(CHUNK_SEPARATOR)
        t += tokenize(c.text)
        chunk_tokens.append(t)
    repo_header: List[int] = []
    if sp.rep is not None and inp.extra:
        repo_header = [sp.rep] + tokenize((inp.repo or "repo") + "\n")
    file_header: List[int] = []
    if sp.sep is not None:
        file_header = [sp.sep] + tokenize((inp.filename or "file") + "\n")

    prefix = tokenize(inp.prefix)
    if inp.prompt:
        prefix += tokenize(inp.prompt)
    suffix = tokenize(inp.suffix)

    if len(prefix) > budget.max_prefix:
        limit = budget.max_prefix
        drop = _prefix_drop(len(prefix) - limit, limit, len(prefix))
        prefix = prefix[drop:]
        truncated = True
    if len(suffix) > budget.max_suffix:
        suffix = suffix[: budget.max_suffix]
        truncated = True

    markers = 3 + (1 if sp.add_bos and sp.bos is not None else 0)
    core = markers + len(file_header) + len(prefix) + len(suffix)
    total_cap = max(0, budget.max_total)
    if core > total_cap:
        over = core - total_cap
        cut_prefix = _prefix_drop(over, total_cap, len(prefix))
        prefix = prefix[cut_prefix:]
        over -= min(over, cut_prefix)
        cut_suffix = min(over, len(suffix))
        suffix = suffix[: len(suffix) - cut_suffix]
        truncated = True
    core_now = markers + len(file_header) + len(prefix) + len(suffix)
    extra_room = min(max(0, budget.max_extra), total_cap - core_now if total_cap > core_now else 0)

    extra: List[int] = []
    if chunk_tokens and extra_room > len(repo_header):
        room = extra_room - len(repo_header)
        first = len(chunk_tokens)
        used = 0
        while first > 0 and used + len(chunk_tokens[first - 1]) <= room:
            used += len(chunk_tokens[first - 1])
            first -= 1
        if first > 0:
            truncated = True
        if first == len(chunk_tokens) and room > 0:
            last = chunk_tokens[-1]
            take = min(room, len(last))
            extra = repo_header + last[len(last) - take:]
            truncated = True
        elif first < len(chunk_tokens):
            extra = list(repo_header)
            for t in chunk_tokens[first:]:
                extra += t
    elif chunk_tokens:
        truncated = True

    tokens: List[int] = list(extra)
    extra_len = len(extra)
    tokens += file_header
    header_len = len(file_header)
    if sp.add_bos and sp.bos is not None:
        tokens.append(sp.bos)
    tokens.append(sp.pre)
    prefix_begin = len(tokens)
    tokens += prefix
    tokens.append(sp.suf)
    suffix_begin = len(tokens)
    tokens += suffix
    tokens.append(sp.mid)
    return FimPrompt(tokens, extra_len, header_len, prefix_begin, len(prefix), suffix_begin, len(suffix), truncated)


# ---- helpers for tests and tools ----

def byte_tokenizer(text: str) -> List[int]:
    """One token per UTF-8 byte (the C++ unit tests use the same)."""
    return list(text.encode("utf-8"))


def render(tokens: Sequence[int], names: dict) -> str:
    """Bytes back to text, special ids to their names (e.g. {1000: '<PRE>'})."""
    out = bytearray()
    for t in tokens:
        if t in names:
            out += names[t].encode("utf-8")
        else:
            out.append(t)
    return out.decode("utf-8", errors="replace")


def hf_tokenize_fn(tokenizer) -> Tokenize:
    """opca-inferd tokenizes FIM text without parsing special tokens: code that contains the text
    "<|fim_prefix|>" stays text. split_special_tokens=True does the same for a Hugging Face tokenizer."""

    def tok(text: str) -> List[int]:
        if not text:
            return []
        return tokenizer(text, add_special_tokens=False, split_special_tokens=True)["input_ids"]

    return tok


def special_from_tokenizer(tokenizer) -> Special:
    """FIM token ids of a Qwen2.5-Coder-style tokenizer."""

    def tid(s: str) -> Optional[int]:
        i = tokenizer.convert_tokens_to_ids(s)
        return None if i is None or i == tokenizer.unk_token_id else int(i)

    pre, suf, mid = tid("<|fim_prefix|>"), tid("<|fim_suffix|>"), tid("<|fim_middle|>")
    if pre is None or suf is None or mid is None:
        raise ValueError("the tokenizer has no <|fim_prefix|>/<|fim_suffix|>/<|fim_middle|> tokens")
    return Special(pre=pre, suf=suf, mid=mid, rep=tid("<|repo_name|>"), sep=tid("<|file_sep|>"))
