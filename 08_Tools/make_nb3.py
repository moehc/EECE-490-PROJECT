#!/usr/bin/env python3
"""Builds P3_QLoRA_3B_train_eval.ipynb: python3 make_nb3.py OUT.ipynb (embeds dataset/build_dataset.py and the
expected dataset hashes from data/manifest.json)."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUILDER = open(os.path.join(HERE, "dataset", "build_dataset.py")).read()
WRAPPER = open(os.path.join(HERE, "fix", "train_qlora.py")).read()
RUN = os.environ.get("P3_RUN", "run1")
DATA_SRC = os.environ.get("P3_DATA", "data")
BUILD_FLAGS = os.environ.get("P3_BUILD_FLAGS", "")
EXPECTED = {k: v["sha256"] for k, v in json.load(open(os.path.join(HERE, DATA_SRC, "manifest.json")))["files"].items()}

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": s.strip("\n").splitlines(True)})

md(r'''
# EECE 490 / OPCA: Qwen2.5-Coder-3B, QLoRA for C++, STM32, ESP-IDF and Arduino completion

Runs unattended after **Runtime > Run all** (A100 preferred, L4 works). Everything is kept in
`MyDrive/opca-p3/` as it finishes; a rerun after a disconnect skips finished stages and resumes training.

| Stage | What |
|---|---|
| Setup | OPCA build (`opca-inferd`, `opca-redact`, `opca-exec`), HumanEval data |
| Dataset | `build_dataset.py` fetches every source at its pinned commit and builds train/val/test; the hashes are compared with the copy built off-Colab |
| Model | Qwen2.5-Coder-3B (base, FIM-trained) downloaded; GGUF f16 then Q4_K_M with llama.cpp's own tools |
| Train | OPCA's `finetune/train_lora.py --quant 4bit` (QLoRA: frozen NF4 base, LoRA r16 on all projections), run through `train_qlora.py`, which only makes gradient checkpointing non-reentrant |
| Evaluate | OPCA's `scripts/run_m7.sh`: adapter exported to GGUF, base and base+adapter served by two `opca-inferd`, all test samples + HumanEval single-line (1033) |
| Results | per language: exact match, edit similarity, McNemar, bootstrap 95% CIs (per sample and per file) |
| Export | adapter GGUF + base Q4_K_M (and a merged Q4_K_M) in `MyDrive/opca-p3/models` for the laptop |

OPCA's sources are only called, never edited. Sources are public (pinned open-source repositories).

**Before you sleep:** Runtime > Change runtime type > **A100 GPU**, Run all, allow Drive, upload
`opca-final.zip` if asked (skipped if it is already in `MyDrive/opca-m7/` or `MyDrive/opca-p3/`).
Stay until the log says `== train: start` (about 45 min). Keep the tab open and the laptop awake.
**In the morning:** send `MyDrive/opca-p3/run1/p3-results.zip`.
''')

code(r'''
# ---- Settings ----
BUDGET_HOURS = 7.0            # no new stage starts after this many hours
MODEL_REPO = 'Qwen/Qwen2.5-Coder-3B'   # base model: trained with fill-in-the-middle (the instruct model is not)
LR = 2e-4                     # usual QLoRA learning rate
EVAL_STEPS = 50               # validation and checkpoint interval (about 7-8 validations in one epoch)
EPOCHS = 1
EXPORT_MERGED = True          # also write a merged Q4_K_M (adapter folded into the weights)
RELEASE_GPU_AT_END = True

import os, sys, json, time, glob, shutil, hashlib, subprocess, traceback, datetime, random, zipfile, math
T0 = time.time()
from google.colab import drive
drive.mount('/content/drive')
KEEP = '/content/drive/MyDrive/opca-p3'
OUT = f'{KEEP}/''' + RUN + r''''
BUILD_FLAGS = ' ''' + BUILD_FLAGS + r''''
SRC = '/content/opca'
HF3B = '/content/work/qwen2.5-coder-3b'
GGUF3B = f'{SRC}/models/qwen2.5-coder-3b-q4_k_m.gguf'
DATA = f'{OUT}/data'
os.makedirs(OUT, exist_ok=True); os.makedirs(f'{KEEP}/models', exist_ok=True)
LOG, STATUS_FILE = f'{OUT}/log.txt', f'{OUT}/status.json'
HIDE = ('it/s]', 's/it]', '%|')

def log(msg):
    line = f'[{datetime.datetime.now():%Y-%m-%d %H:%M:%S} +{(time.time() - T0) / 3600:.2f}h] {msg}'
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')

def run(cmd, ok=(0,), env=None):
    log('$ ' + cmd[:400])
    with open(LOG, 'a') as lf:
        p = subprocess.Popen(['bash', '-o', 'pipefail', '-c', cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, cwd=SRC if os.path.isdir(SRC) else None, env=env)
        for line in p.stdout:
            if not any(h in line for h in HIDE):
                print(line, end='', flush=True); lf.write(line)
        rc = p.wait()
    if rc not in ok:
        raise RuntimeError(f'exit {rc}: {cmd[:200]}')
    return rc

def hours_left():
    return BUDGET_HOURS - (time.time() - T0) / 3600

def load_status():
    return json.load(open(STATUS_FILE)) if os.path.exists(STATUS_FILE) else {}

def save_status(st):
    json.dump(st, open(STATUS_FILE, 'w'), indent=1)

def stage(name, fn, need_hours=0.0, fatal=False):
    st = load_status()
    if st.get(name, {}).get('status') == 'done':
        log(f'== {name}: done earlier, skipped'); return True
    if hours_left() < need_hours:
        st[name] = {'status': 'not run', 'note': f'time budget: {hours_left():.2f} h left, needs about {need_hours:.2f} h'}
        save_status(st); log(f'== {name}: NOT RUN ({st[name]["note"]})'); return False
    st[name] = {'status': 'running', 'started': datetime.datetime.now().isoformat(timespec='seconds')}
    save_status(st); log(f'== {name}: start')
    t = time.time(); ok = True
    try:
        note = fn()
        st = load_status(); st[name].update(status='done', note=note or '')
    except Exception as e:
        ok = False
        st = load_status(); st[name].update(status='failed', note=f'{type(e).__name__}: {e}')
        open(f'{OUT}/{name}-error.txt', 'w').write(traceback.format_exc())
        log(f'!! {name} FAILED: {e} (traceback in {name}-error.txt)')
    st[name]['hours'] = round((time.time() - t) / 3600, 3)
    st[name]['ended'] = datetime.datetime.now().isoformat(timespec='seconds')
    save_status(st); log(f'== {name}: {st[name]["status"]} in {st[name]["hours"]} h')
    if fatal and not ok:
        raise RuntimeError(f'{name} failed: later stages need it (see {OUT}/{name}-error.txt)')
    return ok

log(f'started; budget {BUDGET_HOURS} h; outputs in {OUT}')
''')

md('## Setup (about 25 min). Stops here if anything fails: watch this part.')

code(r'''
run('nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv')
GPU = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
log(f'GPU: {GPU}')
run(f'nvidia-smi > {OUT}/nvidia-smi.txt')
if not os.path.exists(f'{SRC}/build/cuda/services/inferd/opca-inferd'):
    run('apt-get -qq update > /dev/null && apt-get -qq install -y ninja-build libssl-dev libsqlite3-dev > /dev/null')
    run('pip -q install "cmake>=3.28"')
    zpath = next((p for p in (f'{KEEP}/opca-final.zip', '/content/drive/MyDrive/opca-m7/opca-final.zip') if os.path.exists(p)), None)
    if not zpath:
        from google.colab import files
        log('upload opca-final.zip (kept in Drive for reruns)')
        up = files.upload(); zpath = f'{KEEP}/opca-final.zip'
        open(zpath, 'wb').write(up[next(iter(up))])
    if os.path.isdir(SRC):
        shutil.rmtree(SRC)
    zipfile.ZipFile(zpath).extractall('/content')
    run('chmod +x scripts/*.sh finetune/*.py')
    run('pip -q install -r finetune/requirements.txt')  # conflicts reported for gradio/diffusers are harmless
    run('cmake --preset cuda -DOPCA_WARNINGS_AS_ERRORS=OFF -DOPCA_BUILD_TESTS=OFF > /content/configure.log 2>&1 '
        '|| (tail -n 30 /content/configure.log; exit 1)')
    run(f'cmake --build --preset cuda --parallel {os.cpu_count()} --target opca-inferd opca-redact opca-exec 2>&1 | tail -n 3')
    run('scripts/fetch_eval_data.sh')
os.chdir(SRC)
sys.path.insert(0, f'{SRC}/finetune')
from opca_ft import metrics
LLAMA_SRC = glob.glob(f'{SRC}/build/cuda/_deps/llama_cpp-src')[0]
log('setup done')
''')

md('## Dataset: pinned sources, built by `build_dataset.py` (the same script that made the submitted dataset)')

code("BUILDER = " + json.dumps(BUILDER) + "\nEXPECTED = " + json.dumps(EXPECTED, indent=1) + r'''

def dataset():
    os.makedirs('/content/p3', exist_ok=True)
    open('/content/p3/build_dataset.py', 'w').write(BUILDER)
    if not os.path.exists(f'{DATA}/manifest.json'):
        run(f'python3 /content/p3/build_dataset.py --fetch --repos /content/p3/repos --opca {SRC} '
            f'--redact-bin build/cuda/tools/opca-redact/opca-redact --out {DATA} {BUILD_FLAGS}')
    got = {k: v['sha256'] for k, v in json.load(open(f'{DATA}/manifest.json'))['files'].items()}
    same = {k: got.get(k) == v for k, v in EXPECTED.items()}
    json.dump({'expected': EXPECTED, 'got': got, 'same': same}, open(f'{OUT}/dataset-hashes.json', 'w'), indent=1)
    log(f'dataset hashes identical to the submitted dataset: {same}')
    log(open(f'{DATA}/STATS.md').read())
    return f'identical: {all(same.values())}'

stage('dataset', dataset, fatal=True)
''')

md('## Model: Qwen2.5-Coder-3B weights, GGUF f16, then Q4_K_M')

code(r'''
def model():
    from huggingface_hub import snapshot_download, HfApi
    info = HfApi().model_info(MODEL_REPO)
    snapshot_download(MODEL_REPO, revision=info.sha, local_dir=HF3B,
                      allow_patterns=['*.json', '*.safetensors', 'merges.txt', 'vocab.json', 'LICENSE'])
    json.dump({'repo': MODEL_REPO, 'revision': info.sha}, open(f'{OUT}/model-revision.json', 'w'), indent=1)
    if not os.path.exists(GGUF3B):
        f16 = '/content/work/qwen2.5-coder-3b-f16.gguf'
        if not os.path.exists(f16):
            run(f'python3 {LLAMA_SRC}/convert_hf_to_gguf.py {HF3B} --outtype f16 --outfile {f16}')
        if not os.path.exists(f'{SRC}/build/llama-tools/bin/llama-quantize'):
            run(f'cmake -S {LLAMA_SRC} -B build/llama-tools -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF '
                '-DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF '
                '-DLLAMA_BUILD_APP=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF > /dev/null')
            run(f'cmake --build build/llama-tools --target llama-quantize -j {os.cpu_count()} 2>&1 | tail -n 2')
        os.makedirs(f'{SRC}/models', exist_ok=True)
        run(f'build/llama-tools/bin/llama-quantize {f16} {GGUF3B} Q4_K_M 2>&1 | tail -n 4')
    sha = hashlib.sha256(open(GGUF3B, 'rb').read()).hexdigest()
    if not os.path.exists(f'{KEEP}/models/qwen2.5-coder-3b-q4_k_m.gguf'):
        shutil.copy(GGUF3B, f'{KEEP}/models/qwen2.5-coder-3b-q4_k_m.gguf')
    return f'revision {info.sha}; Q4_K_M sha256 {sha}, {os.path.getsize(GGUF3B) / 1e9:.2f} GB'

if not (os.path.exists(GGUF3B) and os.path.exists(f'{HF3B}/config.json')):
    st = load_status(); st.pop('model', None); save_status(st)   # files are per runtime: redo after a reconnect
stage('model', model, fatal=True)
''')

md('## QLoRA training (OPCA `train_lora.py --quant 4bit`)')

code("WRAPPER = " + json.dumps(WRAPPER) + r'''
# OPCA's train_lora.py runs unchanged, through a wrapper that makes QLoRA's gradient checkpointing
# non-reentrant (the first run of 30 Nov failed with "element 0 of tensors does not require grad").
os.makedirs('/content/p3', exist_ok=True)
open('/content/p3/train_qlora.py', 'w').write(WRAPPER)
shutil.copy('/content/p3/train_qlora.py', f'{OUT}/train_qlora.py')
TRAIN_EXTRA = ''

def train():
    if os.path.exists(f'{OUT}/train/adapter/adapter_model.safetensors'):
        return 'adapter already trained'
    cks = [c for c in glob.glob(f'{OUT}/train/checkpoints/checkpoint-*') if os.path.exists(f'{c}/trainer_state.json')]
    last = max(cks, key=lambda p: int(p.rsplit('-', 1)[1])) if cks else None
    cmd = (f'python3 /content/p3/train_qlora.py {SRC} --base {HF3B} --data {DATA} --out {OUT}/train --quant 4bit '
           f'--epochs {EPOCHS} --eval-steps {EVAL_STEPS} --lr {LR}' + TRAIN_EXTRA)
    if last:
        log(f'continuing from {last}'); cmd += f' --resume-from {last}'
    run(cmd)
    tr = json.load(open(f'{OUT}/train/train_report.json'))
    return (f"{tr['steps']} steps, {tr['train_seconds'] / 60:.1f} min, eval loss {tr['final_eval'].get('eval_loss')}, "
            f"best {tr['best_checkpoint']}{' (' + TRAIN_EXTRA.strip() + ')' if TRAIN_EXTRA else ''}")

if not stage('train', train, need_hours=0.5):
    # Fallback: no gradient checkpointing, micro-batch 1 x 16 accumulation (same effective batch of 16).
    TRAIN_EXTRA = ' --no-gradient-checkpointing --micro-batch 1 --grad-accum 16'
    log('retrying training without gradient checkpointing (micro-batch 1 x 16)')
    stage('train', train, need_hours=0.5, fatal=True)
''')

md('## Evaluation: base vs base + adapter, both served by `opca-inferd` (OPCA `run_m7.sh`)')

code(r'''
W = f'{OUT}/eval-work'

def evaluate():
    os.makedirs(f'{W}/data', exist_ok=True); os.makedirs(f'{W}/train/adapter', exist_ok=True)
    shutil.copy(f'{DATA}/test.jsonl', f'{W}/data/test.jsonl')
    for n in ('adapter_model.safetensors', 'adapter_config.json'):
        shutil.copy(f'{OUT}/train/adapter/{n}', f'{W}/train/adapter/{n}')
    run(f'scripts/run_m7.sh --base-hf {HF3B} --base-gguf {GGUF3B} --repo unused={SRC}/finetune --build build/cuda '
        f'--work {W} --quant 4bit --epochs {EPOCHS} --eval-steps {EVAL_STEPS}', ok=(0, 1))
    if not os.path.exists(f'{W}/eval/report.json'):
        raise RuntimeError('no report.json')
    shutil.copy(f'{W}/opca-fim-lora.gguf', f'{OUT}/opca-3b-fim-lora.gguf')
    r = json.load(open(f'{W}/eval/report.json'))
    return (f"all languages EM {100*r['in_domain']['em']['base']:.1f} -> {100*r['in_domain']['em']['tuned']:.1f}; "
            f"HumanEval {r['humaneval_single_line']['pass@1_base']:.1f} -> {r['humaneval_single_line']['pass@1_tuned']:.1f}")

stage('evaluate', evaluate, need_hours=0.7)
''')

md('## Results per language (exact match, edit similarity, McNemar, bootstrap per sample and per file)')

code(r'''
LANGS = {'cpp': 'C++', 'stm32': 'STM32', 'espidf': 'ESP-IDF', 'arduino': 'Arduino'}

def mcnemar_exact(a, b):
    """Exact two-sided McNemar test, as opca_ft.metrics.mcnemar but in integer arithmetic: the OPCA version divides
    by 2.0**n, which overflows once there are more than 1023 discordant pairs (never reached on HumanEval)."""
    from fractions import Fraction
    only_a = sum(1 for x, y in zip(a, b) if x >= 0.5 > y)
    only_b = sum(1 for x, y in zip(a, b) if y >= 0.5 > x)
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return {'only_base': 0, 'only_tuned': 0, 'p_value': 1.0}
    tail = Fraction(sum(math.comb(n, i) for i in range(k + 1)), 2 ** n)
    return {'only_base': only_a, 'only_tuned': only_b, 'p_value': float(min(Fraction(1), 2 * tail))}

def cluster_bootstrap(rows, key, iters=10000, seed=0):
    """95% interval of the mean (tuned - base) when whole FILES are resampled: samples from one file are not
    independent, so this interval is the honest one; the per-sample interval is also reported."""
    by_file = {}
    for r in rows:
        by_file.setdefault(r['id'].split('#')[0], []).append(r['tuned'][key] - r['base'][key])
    groups = list(by_file.values())
    rng = random.Random(seed); means = []
    for _ in range(iters):
        s = n = 0
        for _ in range(len(groups)):
            g = groups[rng.randrange(len(groups))]; s += sum(g); n += len(g)
        means.append(s / n)
    means.sort()
    return {'ci_low': means[int(0.025 * iters)], 'ci_high': means[int(0.975 * iters) - 1],
            'p_le_zero': sum(1 for m in means if m <= 0) / iters, 'files': len(groups)}

def results():
    rows = [json.loads(l) for l in open(f'{W}/eval/items-in-domain.jsonl')]
    rep = json.load(open(f'{W}/eval/report.json'))
    res = {'gpu': GPU, 'languages': {}}
    md = ['# Fine-tuned Qwen2.5-Coder-3B (QLoRA) vs base, per language', '',
          f'GPU {GPU}. Greedy decoding, both models served by opca-inferd (base Q4_K_M; tuned = same base + LoRA adapter).', '',
          '| Language | Samples (files) | EM base | EM tuned | EM diff, 95% CI per sample | 95% CI per file | McNemar (base only / tuned only), p | ES base | ES tuned | ES diff, 95% CI per file | EM line | EM multi-line |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for lang in list(LANGS) + ['all']:
        sub = rows if lang == 'all' else [r for r in rows if r['id'].startswith(lang + '/')]
        if not sub:
            continue
        a, b = [r['base']['em'] for r in sub], [r['tuned']['em'] for r in sub]
        ea, eb = [r['base']['es'] for r in sub], [r['tuned']['es'] for r in sub]
        em, es = metrics.paired_bootstrap(a, b), metrics.paired_bootstrap(ea, eb)
        emc, esc = cluster_bootstrap(sub, 'em'), cluster_bootstrap(sub, 'es')
        mc = mcnemar_exact(a, b)
        kinds = {k: {'n': len(s), 'base': metrics.mean([r['base']['em'] for r in s]), 'tuned': metrics.mean([r['tuned']['em'] for r in s])}
                 for k in ('line', 'multiline') for s in [[r for r in sub if r['kind'] == k]] if s}
        res['languages'][lang] = {'n': len(sub), 'em_base': metrics.mean(a), 'em_tuned': metrics.mean(b), 'em_bootstrap': em,
                                  'em_cluster_bootstrap': emc, 'mcnemar_em': mc, 'es_base': metrics.mean(ea),
                                  'es_tuned': metrics.mean(eb), 'es_bootstrap': es, 'es_cluster_bootstrap': esc, 'kinds': kinds}
        p = lambda x: f'{100 * x:.1f}'
        kl = lambda k: f"{p(kinds[k]['base'])} -> {p(kinds[k]['tuned'])} (n={kinds[k]['n']})" if k in kinds else ''
        md.append(f"| {LANGS.get(lang, 'All four')} | {len(sub)} ({emc['files']}) | {p(metrics.mean(a))} | {p(metrics.mean(b))} | "
                  f"{100*em['delta']:+.1f} ({100*em['ci_low']:+.1f} to {100*em['ci_high']:+.1f}) | "
                  f"{100*emc['ci_low']:+.1f} to {100*emc['ci_high']:+.1f} | {mc['only_base']} / {mc['only_tuned']}, p={mc['p_value']:.2g} | "
                  f"{p(metrics.mean(ea))} | {p(metrics.mean(eb))} | {100*es['delta']:+.1f} ({100*esc['ci_low']:+.1f} to {100*esc['ci_high']:+.1f}) | "
                  f"{kl('line')} | {kl('multiline')} |")
    h = rep['humaneval_single_line']
    md += ['', f"HumanEval single-line infilling ({h['tasks']} tasks, regression check): pass@1 {h['pass@1_base']:.1f} -> "
               f"{h['pass@1_tuned']:.1f} ({h['delta_points']:+.1f} points, 95% CI {h['bootstrap']['ci_low']:+.1f} to "
               f"{h['bootstrap']['ci_high']:+.1f}; McNemar {h['mcnemar']['only_base']} / {h['mcnemar']['only_tuned']}, "
               f"p={h['mcnemar']['p_value']:.3f}); no regression beyond 1 point: {h['no_regression']}", '']
    res['humaneval'] = h
    tr = json.load(open(f'{OUT}/train/train_report.json'))
    ev = [(x['step'], round(x['eval_loss'], 4)) for x in tr['log_history'] if 'eval_loss' in x]
    md += ['## Training', '', f"- {tr['samples']} samples (after length filtering), {tr['steps']} optimizer steps, device {tr['device']}, "
           f"{tr['train_seconds'] / 60:.1f} min, {tr['tokens_per_second']} tokens/s",
           f"- QLoRA: base in 4-bit NF4, LoRA r={tr['args']['rank']}, alpha={tr['args']['alpha']}, dropout {tr['args']['dropout']}, "
           f"lr {tr['args']['lr']}, effective batch {tr['args']['micro_batch'] * tr['args']['grad_accum']}, epochs {tr['args']['epochs']}",
           f"- validation loss by step: {ev}", f"- best checkpoint {tr['best_checkpoint']}; final evaluation loss {tr['final_eval'].get('eval_loss')}", '']
    res['train'] = {k: tr.get(k) for k in ('device', 'samples', 'steps', 'args', 'final_eval', 'best_checkpoint', 'train_seconds',
                                           'tokens_per_second', 'train_loss', 'last_logged_loss')}
    res['train']['eval_loss_by_step'] = ev
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    tl = [(x['step'], x['loss']) for x in tr['log_history'] if 'loss' in x]
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    if tl: ax.plot(*zip(*tl), label='training loss', lw=1.5)
    if ev: ax.plot(*zip(*ev), 'o-', label='validation loss', lw=1.5)
    ax.set_xlabel('optimizer step'); ax.set_ylabel('loss'); ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(f'{OUT}/loss.png')
    open(f'{OUT}/results.md', 'w').write('\n'.join(md))
    json.dump(res, open(f'{OUT}/results.json', 'w'), indent=1, default=str)
    print('\n'.join(md))
    return 'results.md written'

stage('results', results)
''')

md('## Merged Q4_K_M for the laptop (optional; the evaluated form is base Q4_K_M + adapter)')

code(r'''
def merged():
    out = f'{OUT}/opca-3b-fim-merged-q4_k_m.gguf'
    if os.path.exists(out):
        return 'have it'
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    m = AutoModelForCausalLM.from_pretrained(HF3B, dtype=torch.bfloat16, local_files_only=True)
    m = PeftModel.from_pretrained(m, f'{OUT}/train/adapter').merge_and_unload()
    m.save_pretrained('/content/work/merged-3b', safe_serialization=True)
    AutoTokenizer.from_pretrained(HF3B, local_files_only=True).save_pretrained('/content/work/merged-3b')
    del m; torch.cuda.empty_cache()
    run(f'python3 {LLAMA_SRC}/convert_hf_to_gguf.py /content/work/merged-3b --outtype f16 --outfile /content/work/merged-3b-f16.gguf')
    run(f'build/llama-tools/bin/llama-quantize /content/work/merged-3b-f16.gguf {out} Q4_K_M 2>&1 | tail -n 3')
    return f'{out}: {os.path.getsize(out) / 1e9:.2f} GB, sha256 {hashlib.sha256(open(out, "rb").read()).hexdigest()}'

if EXPORT_MERGED and load_status().get('train', {}).get('status') == 'done':
    stage('merged_export', merged, need_hours=0.3)
''')

md('## Results zip in Drive, then release the GPU')

code(r'''
SKIP = ('.safetensors', '.gguf', '.pt', '.bin', 'optimizer', 'rng_state', 'scheduler', 'train.jsonl')
with zipfile.ZipFile(f'{OUT}/p3-results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(glob.glob(f'{OUT}/**', recursive=True)):
        if (os.path.isfile(p) and not p.endswith('p3-results.zip') and '/checkpoints/' not in p
                and not any(s in os.path.basename(p) for s in SKIP) and not (p.startswith(f'{DATA}/') and p.endswith('.jsonl'))):
            z.write(p, os.path.relpath(p, KEEP))
    for p in glob.glob(f'{OUT}/train/checkpoints/checkpoint-*/trainer_state.json'):
        z.write(p, os.path.relpath(p, KEEP))
log(f'results: {OUT}/p3-results.zip')
for k, v in load_status().items():
    log(f"{k}: {v.get('status')} ({v.get('hours')} h) {v.get('note', '')}")
if RELEASE_GPU_AT_END:
    log('releasing the runtime')
    from google.colab import runtime
    runtime.unassign()
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(sys.argv[1], "w"), indent=1)
print("cells:", len(cells))
