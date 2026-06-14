@echo off
set "VENV_PATH=C:\Users\simra\anaconda3\envs\smartfarm"
set "PYTHON_EXE=%VENV_PATH%\python.exe"
set "APP_FILE=%~dp0app\app.py"

echo 🚜 STARTING SMART FARM AI SUITE...
echo 🤖 PORT: 4000 (Private Mode)

start "" http://127.0.0.1:4000
"%PYTHON_EXE%" "%APP_FILE%"

pause
