@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
pushd "%SCRIPT_DIR%..\.." || (
  echo Failed to enter repository root.
  pause
  exit /b 1
)
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
echo Running normal GT correction...
echo Current directory:
cd
"D:\anaconda3\python.exe" Long_CoT_Generate\3.correct_rejected_long_cot_gt.py --input Long_CoT_Generate\home_kitchen_outputs\train_long_cot_home_kitchen.json --rejected Long_CoT_Generate\home_kitchen_outputs\train_long_cot_home_kitchen_rejected.json --output Long_CoT_Generate\home_kitchen_outputs\train_long_cot_home_kitchen_gt.json --delay 0.2 --max-correction-retries 3
popd
pause
