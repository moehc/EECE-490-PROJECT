"""HumanEval infilling (Bavarian et al. 2022, github.com/openai/human-eval-infilling, MIT): the public
benchmark that guards against regressions. The single-line set has 1033 tasks: a HumanEval function
with one line removed; the model fills the line, the function's unit tests decide.

Generated code is untrusted: every program runs under opca-exec (no network, CPU/memory/file
limits, wall-clock timeout, its own process group). Standard library only.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional

# scripts/fetch_eval_data.sh downloads these files at this commit and checks the digests.
SOURCE_COMMIT = "88062ff9859c875d04db115b698ed4b0f0395170"
SHA256 = {
    "HumanEval-SingleLineInfilling.jsonl.gz": "1277073e7ddce163ef68598c2bca777f688a53df99422f097e37362090f88e1f",
    "HumanEval-MultiLineInfilling.jsonl.gz": "2f341612eee1d35da1357a4f365e0c0b3ba6e2b62eb491e88aaefa4855af0349",
}


@dataclass
class Task:
    task_id: str
    prompt: str
    suffix: str
    canonical_solution: str
    test: str
    entry_point: str


def load(path: str, verify: bool = True) -> List[Task]:
    if verify:
        name = os.path.basename(path)
        want = SHA256.get(name)
        got = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if want is None or got != want:
            raise ValueError(f"{path}: unexpected file or digest {got} (run scripts/fetch_eval_data.sh)")
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [Task(**{k: d[k] for k in Task.__dataclass_fields__}) for d in map(json.loads, f) if d]


def program(task: Task, completion: str) -> str:
    return task.prompt + completion + task.suffix + "\n\n" + task.test + "\n\n" + f"check({task.entry_point})\n"


class Executor:
    """Runs a Python program under opca-exec and reports whether it exited 0."""

    def __init__(self, opca_exec: Optional[str] = None, python: Optional[str] = None, timeout_ms: int = 10000,
                 allow_unconfined: bool = False):
        self.opca_exec = opca_exec or shutil.which("opca-exec")
        if not self.opca_exec:
            raise FileNotFoundError("opca-exec not found (build it or pass --exec-bin): generated code is never run unconfined")
        self.python = os.path.realpath(python or shutil.which("python3") or "/usr/bin/python3")
        self.timeout_ms = timeout_ms
        self.allow_unconfined = allow_unconfined

    def passes(self, source: str) -> Dict:
        with tempfile.TemporaryDirectory(prefix="opca-he-") as d:
            path = os.path.join(d, "program.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(source)
            cmd = [self.opca_exec, "--timeout-ms", str(self.timeout_ms), "--cpu-s", str(max(1, self.timeout_ms // 1000)),
                   "--mem-mb", "1024", "--file-mb", "16", "--cwd", d]
            if self.allow_unconfined:
                cmd.append("--allow-unconfined")
            cmd += ["--", self.python, "-I", "-B", path]
            r = subprocess.run(cmd, capture_output=True, timeout=self.timeout_ms / 1000 + 30)
            if r.returncode == 125:
                raise RuntimeError("opca-exec could not start the program confined: " + r.stderr.decode("utf-8", "replace")[-300:])
            return {"passed": r.returncode == 0, "status": r.returncode,
                    "error": r.stderr.decode("utf-8", "replace")[-300:] if r.returncode else ""}


def first_line(text: str) -> str:
    """Single-line infilling: the model fills exactly one line, including its trailing newline."""
    return text.split("\n", 1)[0] + "\n"
