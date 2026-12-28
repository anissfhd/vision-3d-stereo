# Installe ce qui manque, puis ouvre la demonstration.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Python 3.12 est absent : winget install Python.Python.3.12" }
    & $py -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Echec de l'installation" }
}
Start-Process "http://127.0.0.1:8530"
& $py -m streamlit run app.py
