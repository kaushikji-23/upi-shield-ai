$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonExe = Join-Path $projectRoot ".venv\Scripts\python.exe"
$appPath = Join-Path $projectRoot "app\app.py"

if (-not (Test-Path $pythonExe)) {
    Write-Error "Virtual environment Python was not found at $pythonExe. Create the environment and install requirements first."
    exit 1
}

if (-not (Test-Path $appPath)) {
    Write-Error "Streamlit app was not found at $appPath."
    exit 1
}

& $pythonExe -m streamlit run $appPath --server.headless true --browser.gatherUsageStats false --server.maxUploadSize 600 --server.maxMessageSize 600
