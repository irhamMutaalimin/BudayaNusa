# Jalankan BudayaNusa menggunakan virtual environment .venv
$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvStreamlit = Join-Path $ProjectDir ".venv\Scripts\streamlit.exe"
$AppFile = Join-Path $ProjectDir "app.py"

if (-not (Test-Path $VenvStreamlit)) {
    Write-Error "Virtual environment .venv tidak ditemukan di $VenvStreamlit. Buat .venv lalu jalankan pip install -r requirements.txt."
    exit 1
}

Set-Location $ProjectDir
& $VenvStreamlit run $AppFile @args
