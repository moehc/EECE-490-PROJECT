# OPCA: an on-premises coding assistant for C++ and embedded C — EECE 490 submission

**Course:** EECE 490: Intro to Machine Learning · **Authors:** Karim Sadek, Mohammad Hajj Shehadeh, Mahdi Al Zein, Mohamad Al Zein · **Date:** 2 December 2026

OPCA serves inline code completion and chat from models that run on the team's own machine, sized for a laptop GPU, with no source code, prompt, completion or telemetry leaving the network. Following the revised requirements, its completion model is Qwen2.5-Coder-3B fine-tuned with QLoRA on open-source C++, STM32, ESP-IDF and Arduino code. Secure code review, built earlier, is kept as additional work (report Appendix F).

## Read this first (5 minutes)

If you want to redo the project rather than just read about it, start with `TUTORIAL.pdf`. It's also the first chapter of the report, and it walks you through every step in order.

1. `01_Report/OPCA-report.pdf`: the abstract, Section 4 (dataset, method, per-language results, laptop) and Section 7.1 (acceptance).
2. `02_Presentation/OPCA-presentation-5min.pdf`: the ten-slide, five-minute talk, with what each of us says in `OPCA-5min-script.pdf`. The full deck, `OPCA-presentation.pdf` (18 main slides and 11 backup slides, speaker notes in `OPCA-speaker-notes.pdf`), goes into more detail.
3. `04_Evidence/INDEX.md`: where every number comes from; `04_Evidence/DISCREPANCIES.md`: where documents and the measured files disagree.

## What is in this package

| Folder | Contents |
|---|---|
| `01_Report/` | The final report as PDF and Word (DOCX) |
| `TUTORIAL.md`, `TUTORIAL.pdf` | Start here: how to redo the project step by step, from the dataset to the laptop (the same text as the report's first chapter) |
| `02_Presentation/` | The five-minute talk (PPTX and PDF, with the script), and the full deck as PowerPoint and PDF with its speaker notes |
| `03_Defense_Prep/` | Questions and answers for the defense, a one-page sheet of numbers, a 60-second explanation (Markdown and PDF) |
| `04_Evidence/` | The files the report's numbers come from: the 3B QLoRA run (`P3_run1/`), the GPU laptop measurements (`P3_laptop/`), the run on a laptop with no GPU (`P3_laptop_cpu/`), the earlier T4 benchmarks, VS Code test, M7 runs and build logs, and scripts that recompute the statistics |
| `05_Source/opca/` | The OPCA source tree, unchanged from `opca-final.zip` |
| `06_Dataset/` | The fine-tuning dataset: `train.jsonl` (5,870 samples), `val.jsonl` (200), `test.jsonl` (7,527) and one test file per language, `manifest.json` (sources, pinned commits, licences, statistics, SHA-256 of every file), `STATS.md`, the sources' licence files, and `build_dataset.py`, which rebuilds it byte for byte (with `--train-context train` it builds the leak-free variant: same test files, new train and validation files) |
| `07_Notebooks/` | `P3_QLoRA_3B_train_eval.ipynb`, the Colab notebook that rebuilt the dataset, trained and evaluated the 3B; the team's Notebook 1 v2 (data and baseline) and Notebook 2 (fine-tuning and export), the starting point for the dataset (see `04_Evidence/DISCREPANCIES.md`, items P1, P2 and P8) |
| `08_Tools/` | `train_qlora.py` (runs OPCA's `train_lora.py` unchanged with non-reentrant gradient checkpointing for QLoRA), `laptop/` (build in WSL2 with CUDA, models, measurement and VS Code demo scripts; `laptop/ollama_demo/` runs the model with Ollama on any laptop, even without a GPU), `make_nb3.py` (generates the notebook), `P3_QLoRA_3B_run2_clean.ipynb` (the same notebook generated for the leak-free re-run, which produced run 2) |
| `MANIFEST.md` | Every file in this package with its SHA-256 |
| `09_Model/` | The fine-tuned QLoRA adapter (`opca-3b-fim-lora.gguf`, 59.9 MB) evaluated in Section 4.5, with hashes of the base model it applies to and the licence note (non-commercial, inherited from Qwen2.5-Coder-3B) |

**Model download (Google Drive):** https://drive.google.com/drive/folders/1o_el_leCnoy62hTa3g42kyv2c3AD2eBA?usp=sharing (the base model, the fine-tuned adapter and the merged model in GGUF format; the adapter alone is also in `09_Model/`).

## What changed in this version (2 December, evening)

- **A step-by-step tutorial** now opens the report and is also in `TUTORIAL.pdf`. Dr. Mohanna asked for the report to work as a guide for whoever redoes the project next year.
- **Section 4.6** now also covers the run on a laptop with no GPU (Ollama, about 8–9 tokens per second), with its evidence in `04_Evidence/P3_laptop_cpu/` and the demo files in `08_Tools/laptop/ollama_demo/`. The acceptance table and Appendix D mention it too.
- **Section 10** adds Mohamad Al Zein's contribution. Mohammad Hajj Shehadeh and Mahdi Al Zein can add theirs in the same way.
- **The five-minute talk** uses the leak-free run 2 numbers.
- **The report PDF** was regenerated from the Word file, so its fonts differ slightly from the earlier PDF. The content is the same apart from the changes above.

## Results at a glance

Exact match of the completion against the hidden code, base model → fine-tuned, on 7,527 test samples from 1,101 files whose lines were never training targets:

| Language | Test samples | Exact match | 95% interval of the gain (resampling files) | McNemar p |
|---|---|---|---|---|
| C++ | 1,657 | 53.3% → 55.9% | +1.2 to +4.0 points | 0.0002 |
| STM32 | 2,000 | 55.6% → 54.5% | −3.2 to +0.9 | 0.20 |
| ESP-IDF | 2,000 | 48.5% → 49.2% | −0.6 to +2.0 | 0.32 |
| Arduino | 1,870 | 48.0% → 49.4% | +0.2 to +2.5 | 0.04 |
| All four | 7,527 | 51.3% → 52.1% | 0.0 to +1.5 | 0.026 |

These run-1 numbers are affected by a context leak (training prompts carried chunks of test files, never as targets; report Section 4.5, `04_Evidence/DISCREPANCIES.md` P9). The leak-free run 2, on the identical test set, is the main result: C++ 53.1% → 56.3% (+3.2), Arduino 47.6% → 49.9% (+2.3), all four 51.3% → 52.9% (+1.6), all significant also after a Bonferroni correction; STM32 and ESP-IDF not significant; HumanEval 89.3% → 89.5%.

HumanEval single-line infilling (regression check): 88.7% → 89.8%, no regression. All 246 tests of the OPCA build pass.

## Build and test

Requirements: CMake 3.25+, Ninja, GCC 11+ or Clang 15+, OpenSSL 3 and SQLite 3 headers, Python 3, git. The first configure downloads the pinned dependencies (see `05_Source/opca/README.md` for an air-gapped build).

```sh
cd 05_Source/opca
cmake --workflow --preset cpu      # configure, build and run all 246 tests on the CPU
```

The tests need no model download: they generate a tiny random-weight model at test time. Running OPCA with real models (`scripts/prepare_models.sh`, about 8.5 GB) and the Docker deployment are described in `05_Source/opca/README.md` and in Section 6 of the report.

## Reproducing the fine-tuning

Open `07_Notebooks/P3_QLoRA_3B_train_eval.ipynb` in Google Colab with a GPU runtime and Run all; it asks for `opca-final.zip` (the source tree of `05_Source/opca/`), rebuilds the dataset from the pinned sources and checks it against `06_Dataset/manifest.json`, trains, evaluates and writes the results to Google Drive. On an L4 the run took about 6.4 hours, including about 40 minutes lost to the first training attempt, which crashed (setup 20 min, training 2.7 h, evaluation 2.4 h). Set `P3_BUILD_FLAGS='--train-context train'` when generating the notebook with `08_Tools/make_nb3.py` to train without the context leak. The laptop steps are in `08_Tools/laptop/README.md`.

## Known gaps at submission

- Presenter names appear as `[Presenter 1]` to `[Presenter 4]` in the full deck's speaker notes, and as SPEAKER 1 to 4 in the five-minute script.
- The leak-free re-run (run 2) finished on the morning of 2 December; its results table (`04_Evidence/P3_run2_clean/results.md`) is in report Section 4.5, but its raw per-sample files were not retrieved, so they are not independently recomputed as run 1's are.
