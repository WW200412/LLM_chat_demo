@echo off
title LLM Chat Demo v1 (port 8502)
cd /d "%~dp0"

echo ==========================================
echo   LLM Chat Demo v1 - single file version
echo   URL: http://localhost:8502
echo ==========================================

start "" http://localhost:8502
"%~dp0..\.venv\Scripts\python.exe" -m streamlit run web_chat.py --server.port 8502
echo v1 stopped.
pause
