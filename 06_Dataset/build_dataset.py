#!/usr/bin/env python3
"""EECE 490 / OPCA: completion (fill-in-the-middle) dataset for C++, STM32, ESP-IDF and Arduino.

    python3 build_dataset.py --fetch --repos repos --opca ../opca --redact-bin ../opca/build/cpu/tools/opca-redact/opca-redact --out data

1. Fetches every source at a pinned commit (sparse checkouts; sources.json lists URL, commit, folders and licence).
2. Collects the files of each language, with OPCA's own file filters (finetune/opca_ft/corpus.py: size limit, binary
   and generated files skipped) and secret redaction (opca-redact).
3. Removes duplicates within each language: files whose code is identical once comments and whitespace are removed.
   STM32Cube ships the same example for many boards; only one board's copy of each example is kept.
4. Splits BY FILE (OPCA's split_of: a hash of language/path), so no test file, and no copy of one, is trained on.
5. Cuts samples with OPCA's own sampler (finetune/opca_ft/samples.py), in the format train_lora.py and evaluate.py read:
   training = line, multi-line and random spans; validation/test = line and multi-line completions, as in M7.
6. Caps: TRAIN_PER_LANG training samples and TEST_PER_LANG test samples per language (random, seeded).

Output: train.jsonl, val.jsonl, test.jsonl (all languages), test_<lang>.jsonl, manifest.json, STATS.md, licenses/.
OPCA's own sources are imported, never modified.
"""

import argparse
import glob
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys

LANGS = ["cpp", "stm32", "espidf", "arduino"]
NEAR_DUP = 0.7   # Jaccard similarity of code-line sets at which a held-out file counts as a copy of a training file
LANG_NAMES = {"cpp": "C++", "stm32": "STM32 (STM32Cube HAL/LL, C)", "espidf": "ESP32 (ESP-IDF, C)",
              "arduino": "Arduino (C++ sketches)"}

# Arduino-libraries repositories without a licence file at the pinned commit (Ethernet, WiFi101) are left out.
ARDUINO_LIBS = {
    "ArduinoBLE": "d7f9adee0537f32f1377ed632bd5a3f364d00a1a", "WiFiNINA": "a7ade534f8f25b8b98076f1c525762e9621cc7d2",
    "SD": "32f14bd592b4af168a5bf165cccdf63b13031d96", "Servo": "440b319ec11ea2664df8ce201c271c935de28a2d",
    "LiquidCrystal": "42022e0bb7e11829317467bab28ed42af23e0ee5", "ArduinoIoTCloud": "a08283ff858c6fb833cb4e9fa5206ff7b532c7f5",
    "ArduinoMqttClient": "4699dda841c08b01036cd14412330bddc6c94edb", "Stepper": "31e5ca8970c738ad2003cd967c037e3118c8f3ce",
    "Keyboard": "3f7bad0a41839689684e3b46ce9deb0232f8ec2d", "ArduinoHttpClient": "2c3b8af73667459679a01fa0fd1033d7bf492768",
    "ArduinoECCX08": "cc52117dd2cf6946239353a5f96ebc83958a9cfa", "ArduinoModbus": "8463feeef72fe7186d2aabde033a50133301f716",
    "ArduinoRS485": "23409c3d6ab01f21b408233b0cfab886e7ca2cc7", "RTCZero": "e108db84249166d30e6d465be8df92da81782a49",
    "Arduino_JSON": "e19aed2728fbfefa189e6861034e1933eee46120", "ArduinoLowPower": "56c86ede017f058fa9c2a6eca9586aec982d0b17",
    "Arduino_LSM6DS3": "9abf796fe63bf8eb3b0dd27d27c1fc3207b538c3", "Arduino_APDS9960": "58169581b582445e3143891217eb91573d691a6a",
    "Arduino_MKRGPS": "fd4b8b71c0ea49aadfc466aea1c1dc32e12ad554", "ArduinoSound": "4ba4f47d4e0183726d2046837c74be93fce6510a",
    "Arduino_ConnectionHandler": "dca7be0c5b17058b64be84975514205d035a1d89", "ArduinoGraphics": "f997bbc963f19e34eedb037a38be94efefa98126",
    "ArduinoDMX": "2d08168db512d408da9bcb976ae593d9a9e8effa", "Arduino_MachineControl": "a3357daf0531ff29c8c23e56fc7dac4e59c62586",
}

STM32_FAMILIES = {"F4": "94895b5f5f42522741f49d902ad9b8af32ded191", "L4": "ca7e0b3732d4d8dedecaf0d369623bc00b27cab5",
                  "G4": "140db648b016ba49b05ca790b5b66e3477807839"}
STM32_BOILERPLATE = re.compile(r"^(system_stm32\w+\.c|stm32\w+_it\.[ch]|stm32\w+_hal_conf\.h)$")

SOURCES = [
    {"lang": "cpp", "name": "C-Plus-Plus", "url": "https://github.com/TheAlgorithms/C-Plus-Plus",
     "commit": "fdcc29b0ac2848e9d1a8d926e171cc5b39f97759", "sparse": None, "license": "MIT"},
] + [
    {"lang": "stm32", "name": f"STM32Cube{fam}", "url": f"https://github.com/STMicroelectronics/STM32Cube{fam}", "commit": c,
     "sparse": ["/Projects/*/Examples/", "/Projects/*/Examples_LL/", "/Projects/*/Examples_MIX/", "/LICENSE.md", "/License.md"],
     "license": "BSD-3-Clause for the basic Examples (package licence table; Applications/ are SLA0044 and not used)"}
    for fam, c in STM32_FAMILIES.items()
] + [
    {"lang": "espidf", "name": "esp-idf", "url": "https://github.com/espressif/esp-idf",
     "commit": "ad20ded62a2d67a26e501fdc1905f43ba7ad6c81", "sparse": ["/examples/", "/LICENSE"],
     "license": "Apache-2.0 (examples are mostly Unlicense/CC0, per file headers)"},
    {"lang": "arduino", "name": "arduino-esp32", "url": "https://github.com/espressif/arduino-esp32",
     "commit": "1e02ab5d9f1c4f0a574ae01997d4a9b7a81de12b", "sparse": ["/libraries/", "/LICENSE.md"], "license": "LGPL-2.1"},
] + [{"lang": "arduino", "name": f"arduino-libraries/{n}", "url": f"https://github.com/arduino-libraries/{n}", "commit": c,
      "sparse": ["/examples/", "/LICENSE", "/LICENSE.txt", "/LICENSE.md", "/library.properties"], "license": "see licenses/"}
     for n, c in ARDUINO_LIBS.items()]


def fetch(src, repos):
    dest = os.path.join(repos, src["name"])
    if os.path.isdir(os.path.join(dest, ".git")):
        head = subprocess.run(["git", "-C", dest, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head == src["commit"]:
            return dest
        sys.exit(f"{dest} is at {head}, expected {src['commit']}")
    os.makedirs(dest, exist_ok=True)
    g = lambda *a: subprocess.run(["git", "-C", dest, *a], check=True)
    g("init", "-q")
    g("remote", "add", "origin", src["url"])
    if src["sparse"]:
        g("sparse-checkout", "set", "--no-cone", *src["sparse"])
    g("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", src["commit"])
    g("checkout", "-q", "FETCH_HEAD")
    return dest


def candidate_files(lang, repos):
    """(path used as the sample key, absolute path) for every file of a language."""
    out = []
    if lang == "cpp":
        root = os.path.join(repos, "C-Plus-Plus")
        for p in sorted(glob.glob(f"{root}/**/*", recursive=True)):
            if p.endswith((".cpp", ".hpp", ".h", ".cc")) and "/.git/" not in p:
                out.append((os.path.relpath(p, root), p))
    elif lang == "stm32":
        by_example = {}
        for fam in STM32_FAMILIES:
            root = os.path.join(repos, f"STM32Cube{fam}")
            for p in sorted(glob.glob(f"{root}/Projects/*/Examples*/**/*", recursive=True)):
                rel = os.path.relpath(p, root)
                m = re.match(r"Projects/([^/]+)/(Examples(?:_LL|_MIX)?)/([^/]+)/([^/]+)/(Src|Inc)/([^/]+\.[ch])$", rel)
                # The CMSIS system file and the CubeMX interrupt/config templates are boilerplate repeated in every
                # example (near-copies survive exact dedupe), so they would leak between train and test.
                if not m or STM32_BOILERPLATE.match(m.group(6)):
                    continue
                board, kind, group, example = m.group(1), m.group(2), m.group(3), m.group(4)
                by_example.setdefault((fam, kind, group, example), {}).setdefault(board, []).append((f"{fam}/{rel}", p))
        for key in sorted(by_example):
            boards = by_example[key]
            out += boards[sorted(boards)[0]]           # one board per example and family (alphabetically first)
    elif lang == "espidf":
        root = os.path.join(repos, "esp-idf")
        for p in sorted(glob.glob(f"{root}/examples/**/*", recursive=True)):
            if p.endswith((".c", ".h")) and "/build/" not in p and "/managed_components/" not in p:
                out.append((os.path.relpath(p, root), p))
    elif lang == "arduino":
        root = os.path.join(repos, "arduino-esp32")
        for p in sorted(glob.glob(f"{root}/libraries/**/*.ino", recursive=True)):
            out.append(("arduino-esp32/" + os.path.relpath(p, root), p))
        for n in ARDUINO_LIBS:
            r = os.path.join(repos, "arduino-libraries", n)
            for p in sorted(glob.glob(f"{r}/examples/**/*.ino", recursive=True)):
                out.append((f"{n}/" + os.path.relpath(p, r), p))
    return out


COMMENTS = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)


def code_lines(text):
    """Set of normalized code lines (comments removed, trivial lines such as '}' dropped), for near-duplicate checks."""
    return {l for l in (" ".join(x.split()) for x in COMMENTS.sub(" ", text).split("\n")) if len(l) > 3}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


TOKENS = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|/\*.*?\*/|//[^\n]*', re.S)


def comment_only(sample):
    """True when every non-blank character of the hidden text lies inside a comment (string literals are skipped,
    so "http://" is not a comment). Such completions are boilerplate prose (licence headers, @brief lines)."""
    text = sample.prefix + sample.middle + sample.suffix
    b, e = len(sample.prefix), len(sample.prefix) + len(sample.middle)
    inside = bytearray(len(text))
    for m in TOKENS.finditer(text):
        if m.group(0).startswith(("/*", "//")):
            inside[m.start():m.end()] = b"\x01" * (m.end() - m.start())
    return all(inside[i] or text[i].isspace() for i in range(b, e))


def normalized_hash(text):
    return hashlib.sha256(" ".join(COMMENTS.sub(" ", text).split()).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repos", required=True)
    ap.add_argument("--opca", required=True, help="OPCA source tree (finetune/opca_ft is imported)")
    ap.add_argument("--redact-bin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fetch", action="store_true", help="clone missing sources at their pinned commits")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--train-context", choices=["all", "train"], default="all",
                    help="files that training and validation prompts draw context from (test always: all)")
    ap.add_argument("--train-per-lang", type=int, default=1500)
    ap.add_argument("--val-per-lang", type=int, default=50)
    ap.add_argument("--test-per-lang", type=int, default=2000)
    ap.add_argument("--test-max-per-file", type=int, default=12, help="held-out samples per file (fewer = less correlated)")
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(args.opca, "finetune"))
    from opca_ft.corpus import MAX_FILE_BYTES, Redactor, SourceFile, language_of, looks_generated, split_of
    from opca_ft.samples import ContextIndex, samples_for_files

    os.makedirs(args.repos, exist_ok=True)
    for s in SOURCES:
        if args.fetch:
            fetch(s, args.repos)
        elif not os.path.isdir(os.path.join(args.repos, s["name"])):
            sys.exit(f"missing {s['name']}: run with --fetch")
    redact = Redactor(args.redact_bin)
    # Per language: share of files held out for test / validation. Small corpora give a larger share to the test set
    # so that each language reaches TEST_PER_LANG samples; the training cap is far below what remains.
    fracs = {"cpp": (0.55, 0.05), "stm32": (0.40, 0.03), "espidf": (0.30, 0.03), "arduino": (0.45, 0.05)}
    rng = random.Random(args.seed)
    out = {"train": [], "val": [], "test": []}
    stats = {}
    for lang in LANGS:
        st = {"candidates": 0, "skipped_generated_or_binary": 0, "duplicates": 0, "secrets_redacted": 0}
        files, seen = [], {}
        for key, p in candidate_files(lang, args.repos):
            st["candidates"] += 1
            raw = open(p, "rb").read()
            if os.path.getsize(p) > MAX_FILE_BYTES or b"\0" in raw[:8192]:
                st["skipped_generated_or_binary"] += 1; continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode("latin-1")
            if not text.strip() or looks_generated(text):
                st["skipped_generated_or_binary"] += 1; continue
            h = normalized_hash(text)
            if h in seen:
                st["duplicates"] += 1; continue
            seen[h] = key
            text, n = redact(text.replace("\r\n", "\n"))
            st["secrets_redacted"] += n
            files.append(SourceFile(lang, key, text, language_of(key) if not key.endswith(".ino") else "cpp", n))
        tf, vf = fracs[lang]
        split = {"train": [], "val": [], "test": []}
        for f in files:
            split[split_of(f.key, tf, vf)].append(f)
        # Near-duplicates: a held-out file sharing most of its code lines with a training file is dropped.
        train_sets = [code_lines(f.text) for f in split["train"]]
        st["near_duplicates_dropped"] = {}
        for k in ("val", "test"):
            keep = []
            for f in split[k]:
                c = code_lines(f.text)
                if any(jaccard(c, t) >= NEAR_DUP for t in train_sets):
                    continue
                keep.append(f)
            st["near_duplicates_dropped"][k] = len(split[k]) - len(keep)
            split[k] = keep
        index = ContextIndex(files)
        # --train-context train: training and validation prompts draw context from training files only, so no
        # test-file text reaches training (the default "all" reproduces the dataset of the first 3B run, where it
        # could, as in OPCA's prepare_data.py). Test samples always draw from all files, as an IDE would.
        tindex = ContextIndex(split["train"]) if args.train_context == "train" else index
        held = {"line": 0.6, "multiline": 0.4}
        tr = samples_for_files(split["train"], tindex, args.seed, per_100_lines=8.0, max_per_file=80)
        # Smaller corpora (fewer independent files) get more held-out samples per file to reach the test size.
        mpf = args.test_max_per_file + {"cpp": 6, "stm32": 4, "espidf": 0, "arduino": 4}[lang]
        va = samples_for_files(split["val"], tindex, args.seed + 1, per_100_lines=6.0, max_per_file=mpf, kinds=held)
        te = samples_for_files(split["test"], index, args.seed + 2, per_100_lines=10.0, max_per_file=mpf, kinds=held)
        n0 = len(tr) + len(va) + len(te)
        tr, va, te = ([x for x in v if not comment_only(x)] for v in (tr, va, te))
        st["comment_only_samples_dropped"] = n0 - len(tr) - len(va) - len(te)
        pool = {"train": len(tr), "val": len(va), "test": len(te)}
        tr = random.Random(f"{args.seed}:{lang}:train").sample(tr, min(args.train_per_lang, len(tr)))
        va = random.Random(f"{args.seed}:{lang}:val").sample(va, min(args.val_per_lang, len(va)))
        te = random.Random(f"{args.seed}:{lang}:test").sample(te, min(args.test_per_lang, len(te)))
        test_files = {s.path for s in te}
        st.update(files=len(files), lines=sum(f.text.count("\n") + 1 for f in files),
                  split_files={k: len(v) for k, v in split.items()},
                  split_lines={k: sum(f.text.count("\n") + 1 for f in v) for k, v in split.items()},
                  samples_available=pool, samples={"train": len(tr), "val": len(va), "test": len(te)},
                  test_files_sampled=len(test_files),
                  kinds={k: {kk: sum(1 for s in v if s.kind == kk) for kk in ("line", "multiline", "span")}
                         for k, v in (("train", tr), ("val", va), ("test", te))},
                  test_frac=tf, val_frac=vf, file_lists={k: sorted(f.key for f in v) for k, v in split.items()})
        stats[lang] = st
        for k, v in (("train", tr), ("val", va), ("test", te)):
            out[k] += v
        print(f"{lang}: {len(files)} files ({st['duplicates']} duplicates removed), split {st['split_files']}, "
              f"samples {st['samples']} of {pool}", flush=True)

    # No file may be both trained on and tested on (also checks the normalized-content dedupe across splits).
    tr_keys = {(s.repo, s.path) for s in out["train"]}
    assert not tr_keys & {(s.repo, s.path) for s in out["test"] + out["val"]}
    os.makedirs(args.out, exist_ok=True)
    rng.shuffle(out["train"])
    out["test"].sort(key=lambda s: s.id)
    out["val"].sort(key=lambda s: s.id)
    digests = {}

    def write(name, samples):
        h = hashlib.sha256()
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            for s in samples:
                line = json.dumps(s.to_json(), ensure_ascii=False) + "\n"
                f.write(line)
                h.update(line.encode())
        digests[name] = {"samples": len(samples), "sha256": h.hexdigest()}

    for k in ("train", "val", "test"):
        write(f"{k}.jsonl", out[k])
    for lang in LANGS:
        write(f"test_{lang}.jsonl", [s for s in out["test"] if s.repo == lang])
    lic = os.path.join(args.out, "licenses")
    os.makedirs(lic, exist_ok=True)
    for s in SOURCES:
        for cand in ("LICENSE", "LICENSE.md", "LICENSE.txt", "license.md"):
            p = os.path.join(args.repos, s["name"], cand)
            if os.path.isfile(p):
                shutil.copy(p, os.path.join(lic, s["name"].replace("/", "__") + "__" + cand))
    for fam in STM32_FAMILIES:
        stm = glob.glob(os.path.join(args.repos, f"STM32Cube{fam}", "Projects", "*", "Examples", "LICENSE.md"))
        if stm:
            shutil.copy(sorted(stm)[0], os.path.join(lic, f"STM32Cube{fam}__Projects_Examples__LICENSE.md"))
    manifest = {"seed": args.seed, "train_context": args.train_context, "sources": SOURCES, "files": digests, "languages": stats,
                "caps": {"train_per_lang": args.train_per_lang, "val_per_lang": args.val_per_lang,
                         "test_per_lang": args.test_per_lang, "test_max_per_file": args.test_max_per_file},
                "opca_sampler": "finetune/opca_ft/samples.py (unchanged)", "redaction": "opca-redact"}
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    rows = ["| Language | Files (after dedupe) | Duplicates removed | Near-copies of training files dropped (val+test) | Lines | "
            "Train / val / test files | Train samples | Val | Test samples (from files) |", "|---|---|---|---|---|---|---|---|---|"]
    for lang in LANGS:
        s = stats[lang]
        rows.append(f"| {LANG_NAMES[lang]} | {s['files']} | {s['duplicates']} | "
                    f"{s['near_duplicates_dropped']['val'] + s['near_duplicates_dropped']['test']} | {s['lines']:,} | "
                    f"{s['split_files']['train']} / {s['split_files']['val']} / {s['split_files']['test']} | "
                    f"{s['samples']['train']} | {s['samples']['val']} | {s['samples']['test']} ({s['test_files_sampled']}) |")
    with open(os.path.join(args.out, "STATS.md"), "w") as f:
        f.write("# Dataset statistics\n\n" + "\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
