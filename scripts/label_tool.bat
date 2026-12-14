@echo off
setlocal
cd /d "%~dp0\.."
if not exist ".venv\Scripts\python.exe" (
    echo Python environment not found: .venv\Scripts\python.exe
    pause
    exit /b 1
)
.venv\Scripts\python.exe scripts\label_tool.py --data data\raw_real --labels data\labels.csv --checkpoint runs\realonly\best.pt --config configs\realonly.yaml
if errorlevel 1 pause
