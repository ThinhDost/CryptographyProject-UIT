@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
"%~dp0.venv\Scripts\python.exe" -m src.infra.demo_cli %*
exit /b %ERRORLEVEL%
