@echo off
set "PROJECT_ROOT=%~dp0"
set "PYTHON_EXE=%PROJECT_ROOT%.venv\Scripts\python.exe"
set "APP_PATH=%PROJECT_ROOT%app\app.py"

if not exist "%PYTHON_EXE%" (
    echo Virtual environment Python was not found at "%PYTHON_EXE%".
    echo Create the environment and install requirements first.
    exit /b 1
)

if not exist "%APP_PATH%" (
    echo Streamlit app was not found at "%APP_PATH%".
    exit /b 1
)

"%PYTHON_EXE%" -m streamlit run "%APP_PATH%" --server.headless true --browser.gatherUsageStats false --server.maxUploadSize 600 --server.maxMessageSize 600
