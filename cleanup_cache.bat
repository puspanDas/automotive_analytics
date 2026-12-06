@echo off
cd /d "%~dp0"
python cleanup_cache.py --stop-app %*
pause
