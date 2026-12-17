@echo off
setlocal
rem Starts the web tool with the 4-bit model on the GPU. Ctrl+C stops it.
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
set "MODEL_4BIT=1"
set "CARDD_ROOT=%USERPROFILE%\Downloads\CarDD_release\CarDD_release"
echo Loading the model, then open http://localhost:8765
uv run --no-sync uvicorn web_application.app:app --host localhost --port 8765
pause
