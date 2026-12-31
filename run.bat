@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
    echo [ERROR] Virtual environment .venv tidak ditemukan.
    echo Buat .venv lalu jalankan: pip install -r requirements.txt
    pause
    exit /b 1
)
".venv\Scripts\streamlit.exe" run "app.py" %*
