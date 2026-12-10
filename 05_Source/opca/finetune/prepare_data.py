#!/usr/bin/env python3
"""Builds fine-tuning data from your repositories: FIM samples in train/val/test JSONL files.

    python3 finetune/prepare_data.py --repo core=/srv/git/core.git-worktree --repo web=/srv/web \\
        --redact-bin build/cpu/tools/opca-redact/opca-redact --out data/ft

* Files are selected like the context engine selects them (extensions, excluded directories,
  generated and binary files skipped).
* Every file goes through opca-redact first: secrets never become training data.
* The split is by file (a hash of repo/path), so no test file is ever trained on; test and
  validation samples are inline-completion shaped (line and multi-line), training adds random spans.
* Each sample may carry repository context from other files, as opca-contextd would add it.

Standard library only. Output: train.jsonl, val.jsonl, test.jsonl, manifest.json.
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opca_ft.corpus import Redactor, load_repo, split_files  # noqa: E402
from opca_ft.samples import ContextIndex, samples_for_files  # noqa: E402


def git_head(path):
    try:
        return subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", f"safe.directory={os.path.abspath(path)}",
                               "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_jsonl(path, samples):
    h = hashlib.sha256()
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            line = json.dumps(s.to_json(), ensure_ascii=False) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", action="append", required=True, metavar="NAME=PATH", help="repository (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--redact-bin", help="opca-redact binary (default: on PATH)")
    ap.add_argument("--no-redact", action="store_true", help="skip secret redaction (public code only)")
    ap.add_argument("--test-frac", type=float, default=0.10)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--per-100-lines", type=float, default=8.0, help="training samples per 100 lines of code")
    ap.add_argument("--max-per-file", type=int, default=80)
    ap.add_argument("--held-per-100-lines", type=float, default=6.0, help="validation/test samples per 100 lines")
    ap.add_argument("--held-max-per-file", type=int, default=30)
    ap.add_argument("--context-prob", type=float, default=0.5, help="share of samples with repository context")
    ap.add_argument("--max-test", type=int, default=600)
    ap.add_argument("--max-val", type=int, default=200)
    args = ap.parse_args()

    redact = Redactor(args.redact_bin, allow_missing=args.no_redact)
    if args.no_redact:
        redact.binary = None
    files, repos = [], {}
    for spec in args.repo:
        if "=" not in spec:
            ap.error(f"--repo wants NAME=PATH, got {spec}")
        name, path = spec.split("=", 1)
        loaded = load_repo(path, name, redact)
        files += loaded
        repos[name] = {"path": os.path.abspath(path), "head": git_head(path), "files": len(loaded),
                       "lines": sum(f.text.count("\n") + 1 for f in loaded), "secrets_redacted": sum(f.redacted for f in loaded)}
        print(f"{name}: {len(loaded)} files, {repos[name]['lines']} lines, {repos[name]['secrets_redacted']} secrets redacted")
    if not files:
        sys.exit("no source files found")

    split = split_files(files, args.test_frac, args.val_frac)
    index = ContextIndex(files)  # context comes from any other file, as in production
    train = samples_for_files(split["train"], index, args.seed, per_100_lines=args.per_100_lines,
                              max_per_file=args.max_per_file, context_prob=args.context_prob)
    held_kinds = {"line": 0.6, "multiline": 0.4}
    val = samples_for_files(split["val"], index, args.seed + 1, per_100_lines=args.held_per_100_lines,
                            max_per_file=args.held_max_per_file, kinds=held_kinds, context_prob=args.context_prob)
    test = samples_for_files(split["test"], index, args.seed + 2, per_100_lines=args.held_per_100_lines,
                             max_per_file=args.held_max_per_file, kinds=held_kinds, context_prob=args.context_prob)
    rng = random.Random(args.seed)
    rng.shuffle(train)
    if len(val) > args.max_val:
        val = random.Random(args.seed + 1).sample(val, args.max_val)
    if len(test) > args.max_test:
        test = random.Random(args.seed + 2).sample(test, args.max_test)
    test.sort(key=lambda s: s.id)

    os.makedirs(args.out, exist_ok=True)
    manifest = {"repos": repos, "seed": args.seed, "test_frac": args.test_frac, "val_frac": args.val_frac,
                "redaction": "off" if args.no_redact else "opca-redact", "splits": {}}
    for name, samples in (("train", train), ("val", val), ("test", test)):
        digest = write_jsonl(os.path.join(args.out, f"{name}.jsonl"), samples)
        kinds = {}
        for s in samples:
            kinds[s.kind] = kinds.get(s.kind, 0) + 1
        manifest["splits"][name] = {"samples": len(samples), "files": len(split[name]), "kinds": kinds,
                                    "with_context": sum(1 for s in samples if s.extra), "sha256": digest,
                                    "file_list": sorted(f.key for f in split[name])}
        print(f"{name}: {len(samples)} samples from {len(split[name])} files {kinds}")
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    if not test or not train:
        sys.exit("too little code for a train/test split: add repositories or lower --test-frac")


if __name__ == "__main__":
    main()
