$ErrorActionPreference = "Stop"

Write-Host "== AI Ethics Lab (Flask) local runner ==" -ForegroundColor Cyan

# Always run from this script's folder
$projectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectDir

if (-not (Test-Path ".\venv")) {
  Write-Host "Creating virtual environment..." -ForegroundColor Yellow
  python -m venv venv
}

Write-Host "Activating virtual environment..." -ForegroundColor Yellow
& ".\venv\Scripts\Activate.ps1"

Write-Host "Installing dependencies..." -ForegroundColor Yellow
python -m pip install --upgrade pip
pip install -r requirements.txt

Write-Host "Training model (regenerates models\loan_model.pkl)..." -ForegroundColor Yellow
python .\train_model.py

Write-Host "Training house model (regenerates models\house_model.pkl)..." -ForegroundColor Yellow
python .\train_house_model.py

Write-Host "Starting Flask server..." -ForegroundColor Green
Write-Host "Open: http://127.0.0.1:5000/" -ForegroundColor Green
python .\app.py

