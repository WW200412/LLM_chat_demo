@echo off
title LLM Chat Demo
cd /d "%~dp0"

echo ==========================================
echo   LLM Chat Demo - one click start
echo ==========================================

netstat -ano | findstr ":8000" | findstr "LISTENING" >nul
if not errorlevel 1 goto have_backend
echo [1/2] starting backend on port 8000 ...
start "LLM-Backend" /min ".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
timeout /t 7 /nobreak >nul
goto check_front
:have_backend
echo [1/2] backend 8000 already running, skip.

:check_front
netstat -ano | findstr ":8501" | findstr "LISTENING" >nul
if not errorlevel 1 goto have_front
echo [2/2] starting frontend on port 8501 ...
start "" http://localhost:8501
".venv\Scripts\python.exe" -m streamlit run app\ui.py
echo frontend stopped.
goto end
:have_front
echo [2/2] frontend 8501 already running, opening browser.
start "" http://localhost:8501

:end
echo.
echo Close this window (or Ctrl+C) to stop the frontend.
echo To stop backend: taskkill /F /IM python.exe
pause
