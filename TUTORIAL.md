# Start here: redoing this project, step by step

We wrote this chapter for whoever picks up OPCA next year. When we started, the hardest part wasn't the machine learning. It was working out which file did what and in which order to run things. So this is the guide we would have liked to have. It tells you what to install, where everything is, how long each step takes on Colab and what you should see when a step works. The rest of the report explains why we made each choice. This chapter only covers how.

Everything you need is in the submission package: the data, the source code, the notebooks and the fine-tuned adapter. The only things that aren't are the large model files, because Moodle can't take them, so they're on Google Drive (Step 1).

## Step 0: what you need before you start

- **A Google account with Colab, and about 15 GB free in Google Drive.** Training the 3B model needs an L4 or an A100 GPU, so you'll need Colab Pro or pay-as-you-go compute units. We used an L4. The free T4 was enough for our early 0.5B and 1.5B experiments, but we never tried the 3B on it.
- **A laptop to run the finished model.** For a demo, 8 GB of RAM and no GPU are enough with Ollama (Step 4). For real inline completion while you type, you want an NVIDIA GPU: our RTX 4070 laptop with 8 GB was plenty.
- **Linux, or WSL2 on Windows (we used Ubuntu 24.04).** You only need this to rebuild the dataset yourself, to build OPCA's own services, or to run the full assistant with VS Code. You'll need git, CMake 3.25 or newer, Ninja, GCC 11+ or Clang 15+, the OpenSSL 3 and SQLite 3 headers, and Python 3.
- **Licences, before you plan anything commercial.** Qwen2.5-Coder-3B is under the Qwen Research License, which allows non-commercial use only, and our fine-tuned model inherits that. Every code source we trained on keeps its own licence; they're all in 06_Dataset/licenses/.

## Step 1: get the package and the models

Unzip the package. This is what each folder is for:

- **00_README.md:** results at a glance, and the list of anything still open.
- **01_Report/:** this report, as PDF and Word.
- **02_Presentation/:** the full 29-slide deck with its speaker notes, and the five-minute version of the talk.
- **03_Defense_Prep/:** the questions we prepared for, and the numbers worth remembering.
- **04_Evidence/:** the raw files behind every number in the report. P3_run1/ is the first 3B training run, P3_run2_clean/ the leak-free re-run (the main result), P3_laptop/ the GPU laptop measurements and P3_laptop_cpu/ the run on a laptop with no GPU.
- **05_Source/opca/:** all of OPCA's source code: the C++ services, the fine-tuning scripts (finetune/) and the evaluation script (scripts/run_m7.sh).
- **06_Dataset/:** the dataset (train.jsonl, val.jsonl, test.jsonl and one test file per language) and the script that builds it, build_dataset.py.
- **07_Notebooks/:** the Colab notebook of run 1, plus our first two notebooks from earlier in the semester.
- **08_Tools/:** the leak-free notebook (P3_QLoRA_3B_run2_clean.ipynb), the training wrapper, the GPU laptop scripts (laptop/) and the no-GPU demo files (laptop/ollama_demo/).
- **09_Model/:** the fine-tuned adapter from run 1, opca-3b-fim-lora.gguf (60 MB).

The model files are 1.93 GB each and live in our Google Drive folder: https://drive.google.com/drive/folders/1o_el_leCnoy62hTa3g42kyv2c3AD2eBA

- **opca-3b-fim-merged-q4_k_m.gguf:** the fine-tuned model in a single file (the base with run 1's adapter merged in, 4-bit). This is the only file you need to try it. SHA-256 17e9e11f930d2f5421ead17e6114f4b145d167b03f1f9692747cfd1d86a2c3be.
- **qwen2.5-coder-3b-q4_k_m.gguf:** the original base model, to compare against. SHA-256 20166037883cff27d0d62f3d7e74eba12d7cab68aff79df1c889851b05ba4f1f.
- **opca-3b-fim-lora.gguf:** the adapter on its own, the same file as in 09_Model/.

If the link ever stops working, don't worry: Step 3 rebuilds all three files from public sources.

## Step 2: understand the dataset (and rebuild it if you want to)

**What one sample looks like.** Each line of the .jsonl files is one fill-in-the-blank exercise cut from a real source file. The code before the gap is in "prefix", the code after it is in "suffix", and the code the model has to write is in "middle". The "repo" field tells you the language: cpp, stm32, espidf or arduino. There are 5,870 training samples, 200 for validation and 7,527 for testing, taken from 1,101 test files. 06_Dataset/STATS.md breaks this down per language.

**Where the code comes from.** Everything is public and pinned to an exact commit, so anyone can rebuild the same dataset byte for byte:

- **C++:** TheAlgorithms/C-Plus-Plus.
- **STM32:** ST's STM32CubeF4, L4 and G4 examples.
- **ESP-IDF:** Espressif's esp-idf examples.
- **Arduino:** arduino-esp32 and 24 of the official Arduino libraries.

You'll find the full list with URLs and commits at the top of build_dataset.py.

**The one rule that matters most: split by file.** Every sample from a file goes into training or into the test, never both, so the model is never tested on a line it was trained to write. We also drop duplicate files, which matters a lot for STM32: ST ships the same example for many different boards.

**A mistake we made, so you don't have to.** In our first run, training prompts included chunks of other files as extra context, and some of those chunks came from test files. The model never learned to write those lines, but it had seen them, which isn't fair to the base model. Section 4.5 tells the full story. The fix is the --train-context train option, which takes context from training files only. Always use it.

**To use the dataset as it is,** you don't need to do anything. The notebook in Step 3 rebuilds it and checks its hashes against the copy in the package.

**To rebuild it yourself** (Linux or WSL, about 10 minutes plus the downloads):

```
cd 05_Source/opca
cmake --preset cpu && cmake --build --preset cpu --target opca-redact
cd ../../06_Dataset
python3 build_dataset.py --fetch --repos repos --opca ../05_Source/opca \
  --redact-bin ../05_Source/opca/build/cpu/tools/opca-redact/opca-redact \
  --out data --train-context train
```

**To add a language or more data,** add an entry to SOURCES in build_dataset.py with the URL, the commit, the folders and the licence. --train-per-lang (1,500 by default) and --test-per-lang (2,000 by default) set how many samples you get per language. If we did this again, we'd raise the STM32 cap first: only 1,500 of the 11,214 available STM32 samples were used.

## Step 3: fine-tune and evaluate on Colab (about 6 hours, mostly unattended)

**Prepare the code zip.** Compress the folder 05_Source/opca so that the zip has the opca folder at its top. On Windows, that's right-click and Compress to ZIP file. Rename it opca-final.zip and put it in Google Drive under MyDrive/opca-p3/. If you forget, the notebook asks you to upload it.

**Run the notebook.**

1. Open 08_Tools/P3_QLoRA_3B_run2_clean.ipynb in Colab. This is the leak-free version, and it's the one that produced our main result.
2. Choose Runtime > Change runtime type > L4 or A100.
3. Choose Runtime > Run all, and allow access to Drive.
4. Stay for the first 45 minutes or so, until the log says "== train: start". After that it runs on its own; just keep the tab open and the computer awake.

**Settings** are in the first code cell. MODEL_REPO is the base model, LR the learning rate (2e-4), EPOCHS the number of passes over the data (1) and EVAL_STEPS how often the validation loss is checked (50). EXPORT_MERGED also writes the single merged model file. BUDGET_HOURS stops new stages from starting once that many hours have passed.

**What happens, with the times from our L4 runs:**

- **Setup, about 20 minutes:** builds OPCA's C++ tools with CUDA and downloads HumanEval.
- **Dataset, about 6 minutes:** runs build_dataset.py and compares the hashes.
- **Model, about 4 minutes:** downloads Qwen2.5-Coder-3B, converts it to GGUF and compresses it to 4-bit (Q4_K_M) with llama.cpp.
- **Training, about 3 hours:** QLoRA through OPCA's finetune/train_lora.py --quant 4bit. The base model stays frozen in 4-bit and only small LoRA adapters (rank 16) learn. Run 2 took 170 minutes for 367 steps.
- **Evaluation, about 2.5 hours:** scripts/run_m7.sh serves the base model and the fine-tuned one side by side with opca-inferd, then scores all 7,527 test samples and the 1,033 HumanEval tasks.
- **Results and export, about 5 minutes:** per-language scores with statistical tests, the adapter as GGUF and the merged model.

**If Colab disconnects, just choose Run all again.** Everything is saved to Drive as it finishes, so the notebook skips the finished stages and training picks up from its last checkpoint. This happened to us more than once.

**What you get** in MyDrive/opca-p3/run2-clean/:

- **results.md:** the per-language table from Section 4.5.
- **results.json, eval/report.json, loss.png and log.txt:** the detailed results, the loss curve and the full log.
- **The .gguf files of Step 1,** in MyDrive/opca-p3/models/.

Compare your results.md with 04_Evidence/P3_run2_clean/results.md. With the same settings you should land within a point or so of our numbers.

**Our older notebooks.** 07_Notebooks/EECE490_P2_Notebook1_v2 and Notebook2 are where the target-language work started: Python, C++, ESP32 and assembly, with the 0.5B and 1.5B models on a T4. The final dataset builder reuses their repository list and their split by file. They're worth reading to see the idea at a small scale, but the 3B notebook replaces them.

## Step 4: run the fine-tuned model on a laptop (15 minutes)

There are two ways to do this, depending on the laptop you have.

**Any laptop, even without a GPU (Ollama).** This is the quickest way to see the model work, and it's what we used to rehearse the live demo.

1. Install Ollama from ollama.com and create a folder, for example C:\opca.
2. Put opca-3b-fim-merged-q4_k_m.gguf in it, with the six files from 08_Tools/laptop/ollama_demo/: Modelfile, RUN_ME_opca_test.bat and four test_*.txt prompts.
3. Double-click RUN_ME_opca_test.bat. It registers the model with Ollama (`ollama create qwen2.5-coder-opca:3b -f Modelfile`), then gives it the start of one function per language: C++, Arduino, STM32 HAL and ESP-IDF FreeRTOS. It prints the code the model writes and how fast it went.

On an i7-1255U with 8 GB of RAM and no GPU, you should see an "eval rate" of about 8–9 tokens per second, and all four take about 45 seconds. Turn Wi-Fi off first if you want to prove to yourself that nothing goes online.

Two things that caught us out:

- **The Modelfile matters.** Its TEMPLATE turns your prompt into Qwen's fill-in-the-middle format, and its stop tokens end the answer cleanly. num_predict 256 is the longest answer allowed; at 160, the ESP-IDF answer got cut off halfway through.
- **Give it code, not questions.** This is a completion model, not a chatbot. To try your own code, open cmd, run `ollama run qwen2.5-coder-opca:3b`, type """, paste the start of a function, and type """ again on its own line.

**A laptop with an NVIDIA GPU (OPCA itself).** This is the real setup, and 08_Tools/laptop/README.md walks through it:

- **setup_wsl.sh** builds OPCA with CUDA inside WSL2.
- **get_models.sh** downloads the models.
- **measure.sh** measures latency, speed and memory.
- **opca-laptop.sh** serves the model and prints the VS Code settings.

On our RTX 4070 laptop, even with a 3D modelling program open at the same time, the first token came back in about 0.1 seconds and completions streamed at about 50 tokens per second (Section 4.6). That's fast enough for autocomplete while you type.

## Step 5 (optional): the full assistant, with the gateway and VS Code

The model is only one piece of OPCA. The complete system adds the authenticated gateway, the context engine and the VS Code integration, all with no route out of the network.

- **Build and test everything** on Linux or WSL with one command: `cd 05_Source/opca && cmake --workflow --preset cpu`. It should end with all 246 tests passing; use --preset cuda on an NVIDIA GPU.
- **Deploy it on a server** by following Section 6 of this report, one step at a time.
- **To understand a component,** read 05_Source/opca/docs/: there's one document per milestone, from M2 (inference) to M8 (deployment).

## Step 6: problems we hit, and how we got past them

- **Out of GPU memory during training:** lower the batch size. Qwen's vocabulary has 152,000 tokens, which makes the output layer unusually large.
- **"element 0 of tensors does not require grad" with --quant 4bit:** run training through 08_Tools/train_qlora.py, which switches gradient checkpointing to the non-reentrant kind. The notebook already does this.
- **peft fails to import because of torchao:** run `pip uninstall -y torchao` in Colab.
- **Colab disconnects or there's no GPU available:** try again later; the notebook picks up where it stopped.
- **Ollama answers stop halfway or look strange:** raise num_predict in the Modelfile, run ollama create again, and make sure you're giving it code rather than a question.
- **Anything else:** Section 8 lists every problem we met, with its cause and fix.

## Step 7: where we would take it next

- **Evaluate the best checkpoint.** In both runs, the adapter that got evaluated was the last one saved, not the one with the lowest validation loss. Evaluating the best one is the cheapest possible improvement, and we never got to it.
- **Get STM32 to improve.** It was the only language that didn't, even without the leak. Use more of the 11,214 STM32 samples, and check the generated code with arm-none-eabi-gcc -fsyntax-only or, better, on a real board.
- **Measure the laptop on its own.** Our GPU numbers were taken while the laptop was also busy with 3D work, so they're a worst case.
- **If it's for a company,** switch to the Apache-2.0 Qwen2.5-Coder-1.5B or 7B. The pipeline stays exactly the same (Appendix E).
