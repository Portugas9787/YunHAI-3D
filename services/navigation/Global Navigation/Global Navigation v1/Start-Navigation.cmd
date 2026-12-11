@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Follow the setup steps in README.md to create .venv and install requirements.txt.
    pause
    exit /b 1
)
if "%~1"=="" (
    ".venv\Scripts\python.exe" -X utf8 "navi.py" route_sample1
) else (
    ".venv\Scripts\python.exe" -X utf8 "navi.py" %*
)
set "navigation_exit=%errorlevel%"
if not "%navigation_exit%"=="0" pause
popd
exit /b %navigation_exit%
