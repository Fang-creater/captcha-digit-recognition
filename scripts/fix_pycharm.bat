@echo off
setlocal
set "BASE=%LOCALAPPDATA%\JetBrains\PyCharmCE2024.3"
echo This clears PyCharm's generated Python stubs and caches.
echo Close PyCharm first, then run this file.
echo.
if exist "%BASE%\python_stubs" (
    rmdir /s /q "%BASE%\python_stubs"
    echo Cleared python_stubs
)
if exist "%BASE%\caches" (
    rmdir /s /q "%BASE%\caches"
    echo Cleared caches
)
echo.
echo Done. Reopen PyCharm and choose: .venv\Scripts\python.exe
pause
