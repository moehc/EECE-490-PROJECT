#!/usr/bin/env python3
"""Base model vs fine-tuned adapter, both served by opca-inferd, on the same items.

    python3 finetune/evaluate.py --base-url http://127.0.0.1:8091 --tuned-url http://127.0.0.1:8092 \\
        --data data/ft/test.jsonl --humaneval data/eval/HumanEval-SingleLineInfilling.jsonl.gz \\
        --exec-bin build/cpu/tools/opca-exec/opca-exec --out runs/fim-lora/eval

In-domain   held-out files of your repositories (test.jsonl): exact match and edit similarity of
            the completion, greedy decoding, with the repository context the sample carries.
Public      HumanEval single-line infilling (1033 tasks): pass@1 with greedy decoding; every
            generated program runs under opca-exec (no network, resource limits).

Acceptance (the M7 criterion "the adapter beats base without regression on a public benchmark"):
  beats base      in-domain exact match improves and the paired bootstrap 95% interval of the
                  difference lies above 0
  no regression   HumanEval pass@1 of the adapter is at least base - tolerance (default 1.0 point)
Exit status 0 when both hold, 1 when not, 2 on errors. Report: <out>/report.json and report.md,
per-item results in <out>/items-*.jsonl.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opca_ft import humaneval, metrics  # noqa: E402
from opca_ft.client import InferdClient, run_parallel  # noqa: E402

N_PREDICT = {"line": 48, "multiline": 160, "span": 128}


def progress(label):
    t0 = time.time()

    def cb(done, total):
        if done == total or done % max(1, total // 10) == 0:
            print(f"  {label}: {done}/{total} ({time.time() - t0:.0f}s)", flush=True)

    return cb


def in_domain(clients, samples, workers, filename_mode):
    def one(s):
        out = {"id": s["id"], "kind": s["kind"]}
        filename = f"{s['repo']}/{s['path']}" if filename_mode == "path" else ""
        for name, c in clients.items():
            r = c.infill(s["prefix"], s["suffix"], s.get("extra", []), filename=filename, n_predict=N_PREDICT[s["kind"]])
            text = r.get("content", "")
            out[name] = {"completion": text, "em": metrics.exact_match(text, s["middle"]),
                         "es": metrics.edit_similarity(text, s["middle"]),
                         "ms": (r.get("timings") or {}).get("predicted_ms", 0) + (r.get("timings") or {}).get("prompt_ms", 0)}
        return out

    return run_parallel(one, samples, workers, progress("in-domain"))


def public(clients, tasks, executor, workers):
    def gen(t):
        out = {"task_id": t.task_id}
        for name, c in clients.items():
            r = c.infill(t.prompt, t.suffix, n_predict=64, stop=["\n"])
            out[name] = {"completion": humaneval.first_line(r.get("content", ""))}
        return out

    rows = run_parallel(gen, tasks, workers, progress("humaneval generate"))
    by_id = {t.task_id: t for t in tasks}

    def run(row):
        t = by_id[row["task_id"]]
        for name in clients:
            res = executor.passes(humaneval.program(t, row[name]["completion"]))
            row[name]["passed"] = 1.0 if res["passed"] else 0.0
            row[name]["status"] = res["status"]
        return row

    return run_parallel(run, rows, max(1, os.cpu_count() or 1), progress("humaneval execute"))


def beats_base(em_stats):
    """In-domain exact match improved, and the 95% interval of the improvement lies above zero."""
    return em_stats["delta"] > 0 and em_stats["ci_low"] > 0


def no_regression(delta_points, tolerance):
    return delta_points >= -tolerance


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True, help="opca-inferd serving the base model")
    ap.add_argument("--tuned-url", required=True, help="opca-inferd serving the base model with the adapter")
    ap.add_argument("--api-key-file", help="key for both servers, if they require one")
    ap.add_argument("--data", help="test.jsonl from prepare_data.py")
    ap.add_argument("--humaneval", help="HumanEval-SingleLineInfilling.jsonl.gz (scripts/fetch_eval_data.sh)")
    ap.add_argument("--exec-bin", help="opca-exec (default: on PATH)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4, help="parallel requests per server (<= its slots)")
    ap.add_argument("--max-test", type=int, default=0, help="first N in-domain samples only (0 = all)")
    ap.add_argument("--max-humaneval", type=int, default=0, help="first N HumanEval tasks only (0 = all)")
    ap.add_argument("--tolerance", type=float, default=1.0, help="allowed HumanEval pass@1 drop, in points")
    ap.add_argument("--filename", choices=["path", "none"], default="path",
                    help="send the file name (Continue does) or not (llama.vscode)")
    ap.add_argument("--allow-unconfined", action="store_true", help="pass to opca-exec (kernels without seccomp)")
    args = ap.parse_args()
    if not args.data and not args.humaneval:
        ap.error("nothing to evaluate: give --data and/or --humaneval")

    key = open(args.api_key_file).read().strip() if args.api_key_file else None
    clients = {"base": InferdClient(args.base_url, key), "tuned": InferdClient(args.tuned_url, key)}
    for name, c in clients.items():
        h = c.health()
        if h.get("status") not in ("ok", "degraded"):
            print(f"{name} server not ready: {h}", file=sys.stderr)
            sys.exit(2)
    os.makedirs(args.out, exist_ok=True)
    report = {"base_url": args.base_url, "tuned_url": args.tuned_url, "tolerance_points": args.tolerance}

    verdict_domain = verdict_public = None
    if args.data:
        samples = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
        if args.max_test:
            samples = samples[: args.max_test]
        print(f"in-domain: {len(samples)} samples", flush=True)
        rows = in_domain(clients, samples, args.workers, args.filename)
        write_jsonl(os.path.join(args.out, "items-in-domain.jsonl"), rows)
        sec = {"samples": len(rows)}
        for m in ("em", "es"):
            a = [r["base"][m] for r in rows]
            b = [r["tuned"][m] for r in rows]
            sec[m] = {"base": metrics.mean(a), "tuned": metrics.mean(b), **metrics.paired_bootstrap(a, b)}
        for kind in sorted({r["kind"] for r in rows}):
            sub = [r for r in rows if r["kind"] == kind]
            sec[f"em_{kind}"] = {"n": len(sub), "base": metrics.mean([r["base"]["em"] for r in sub]),
                                 "tuned": metrics.mean([r["tuned"]["em"] for r in sub])}
        verdict_domain = beats_base(sec["em"])
        sec["beats_base"] = verdict_domain
        report["in_domain"] = sec

    if args.humaneval:
        tasks = humaneval.load(args.humaneval)
        if args.max_humaneval:
            tasks = tasks[: args.max_humaneval]
        executor = humaneval.Executor(args.exec_bin, allow_unconfined=args.allow_unconfined)
        # The harness itself must be sound: the reference solutions pass.
        bad = [t.task_id for t in tasks[:20] if not executor.passes(humaneval.program(t, t.canonical_solution))["passed"]]
        if bad:
            print(f"reference solutions fail under opca-exec: {bad}", file=sys.stderr)
            sys.exit(2)
        print(f"humaneval: {len(tasks)} tasks", flush=True)
        rows = public(clients, tasks, executor, args.workers)
        write_jsonl(os.path.join(args.out, "items-humaneval.jsonl"), rows)
        a = [r["base"]["passed"] for r in rows]
        b = [r["tuned"]["passed"] for r in rows]
        sec = {"tasks": len(rows), "pass@1_base": 100 * metrics.mean(a), "pass@1_tuned": 100 * metrics.mean(b),
               "delta_points": 100 * (metrics.mean(b) - metrics.mean(a)), "mcnemar": metrics.mcnemar(a, b),
               "bootstrap": {k: (100 * v if k in ("delta", "ci_low", "ci_high") else v)
                             for k, v in metrics.paired_bootstrap(a, b).items()}}
        verdict_public = no_regression(sec["delta_points"], args.tolerance)
        sec["no_regression"] = verdict_public
        report["humaneval_single_line"] = sec

    verdicts = [v for v in (verdict_domain, verdict_public) if v is not None]
    report["accepted"] = all(verdicts) if verdicts else False
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    md = render_markdown(report)
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("\n" + md)
    sys.exit(0 if report["accepted"] else 1)


def render_markdown(r):
    lines = ["# Fine-tuned adapter vs base", ""]
    if "in_domain" in r:
        d = r["in_domain"]
        lines += [f"## In-domain ({d['samples']} held-out samples)", "",
                  "| Metric | Base | Adapter | Difference (95% CI) |", "|---|---|---|---|"]
        for m, label in (("em", "exact match"), ("es", "edit similarity")):
            x = d[m]
            lines.append(f"| {label} | {100 * x['base']:.1f}% | {100 * x['tuned']:.1f}% | "
                         f"{100 * x['delta']:+.1f} ({100 * x['ci_low']:+.1f} to {100 * x['ci_high']:+.1f}) |")
        for k, v in d.items():
            if k.startswith("em_"):
                lines.append(f"| exact match, {k[3:]} ({v['n']}) | {100 * v['base']:.1f}% | {100 * v['tuned']:.1f}% | |")
        lines += ["", f"Beats base: **{'yes' if d['beats_base'] else 'no'}**", ""]
    if "humaneval_single_line" in r:
        h = r["humaneval_single_line"]
        b = h["bootstrap"]
        lines += [f"## HumanEval single-line infilling ({h['tasks']} tasks)", "",
                  "| | Base | Adapter | Difference (95% CI) | McNemar p |", "|---|---|---|---|---|",
                  f"| pass@1 | {h['pass@1_base']:.1f}% | {h['pass@1_tuned']:.1f}% | {h['delta_points']:+.1f} "
                  f"({b['ci_low']:+.1f} to {b['ci_high']:+.1f}) | {h['mcnemar']['p_value']:.3f} |", "",
                  f"No regression (drop at most {r['tolerance_points']} point): "
                  f"**{'yes' if h['no_regression'] else 'no'}**", ""]
    lines += [f"**Accepted: {'yes' if r['accepted'] else 'no'}**", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
