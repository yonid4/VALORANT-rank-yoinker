@echo off
:: Change directory to batch script path
cd /d "%~dp0"
python "agent_stats.py"
pause
