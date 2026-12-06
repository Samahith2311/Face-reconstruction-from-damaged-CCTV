@echo off
rem Start the ForensiFace dashboard with the repository's own Python. Local only (127.0.0.1).
cd /d "%~dp0"
if not exist "%~dp0venv\Scripts\python.exe" (
  echo venv\Scripts\python.exe not found. Create the venv and install requirements.txt first.
  exit /b 1
)
"%~dp0venv\Scripts\python.exe" -m streamlit run app\streamlit_app.py %*
