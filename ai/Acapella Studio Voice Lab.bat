@echo off
REM Starts Acapella Studio Voice Lab and opens it in your browser. Close this window to quit.
title Acapella Studio Voice Lab
cd /d "%~dp0"
".venv\Scripts\python.exe" studio.py
pause

