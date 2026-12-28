@echo off
cd /d "%~dp0"
where py >nul 2>&1
if errorlevel 1 (python -S -m graphmind defense) else (py -3 -S -m graphmind defense)
if errorlevel 1 pause
