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
echo Running 4-way parallel normal GT correction...
echo Current directory:
cd
"D:\anaconda3\python.exe" Long_CoT_Generate\parallel_correct_gt_4.py --input Long_CoT_Generate\home_kitchen_outputs\train_long_cot_home_kitchen.json --rejected Long_CoT_Generate\home_kitchen_outputs\train_long_cot_home_kitchen_rejected.json --output Long_CoT_Generate\home_kitchen_outputs\train_long_cot_home_kitchen_gt.json --workers 4 --delay 0.2 --max-correction-retries 3 --poll-seconds 20
pause
