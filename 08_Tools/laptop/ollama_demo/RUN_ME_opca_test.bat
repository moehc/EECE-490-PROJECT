@echo off
REM EECE490 OPCA: install the fine-tuned 3B model into Ollama and test it (all local)
cd /d "%~dp0"
if not exist "opca-3b-fim-merged-q4_k_m.gguf" (
  echo The file opca-3b-fim-merged-q4_k_m.gguf is not in this folder yet.
  echo Move it here from your Downloads, then run this again.
  pause
  exit /b 1
)
echo === Step 1: creating the model in Ollama (about 1 minute) ===
ollama create qwen2.5-coder-opca:3b -f Modelfile
if errorlevel 1 (
  echo FAILED to create the model. Send a screenshot of this window.
  pause
  exit /b 1
)
for %%T in (cpp arduino stm32 espidf) do (
  echo.
  echo ================================================================
  echo === Test: %%T  - the model continues the code in test_%%T.txt ===
  echo ================================================================
  type test_%%T.txt
  echo --- model output ---
  ollama run qwen2.5-coder-opca:3b --verbose < test_%%T.txt
)
echo.
echo Done. Everything above ran on this laptop only (you can turn Wi-Fi off and run it again).
pause
