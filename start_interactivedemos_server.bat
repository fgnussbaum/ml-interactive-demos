@echo off
REM The app is fully static (no backend) - just serve the site/ folder.
REM Double-click to run. Needs Python 3 on PATH (no venv or install required);
REM get it from https://www.python.org/downloads/ and tick "Add to PATH".
cd /d "%~dp0"
start "" http://localhost:8004
python -m http.server 8004 --directory site
