@echo off
REM The app is fully static (no backend) - serve the site/ folder.
start "ML Demo Server" .venv\Scripts\python.exe -m http.server 8004 --directory site
