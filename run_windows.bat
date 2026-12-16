@echo off
REM NeuralVote one-click start (Windows). First run installs everything (2-5 min).
cd /d "%~dp0"
if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv || (echo Python not found. Install Python 3.12 from python.org and tick "Add to PATH". & pause & exit /b 1)
    call .venv\Scripts\activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt || (echo Install failed - check your internet connection. & pause & exit /b 1)
) else (
    call .venv\Scripts\activate
)
REM Only this computer can open the app. A second copy refuses to start on the same port.
streamlit run app.py --server.address localhost --server.port 8501
pause
