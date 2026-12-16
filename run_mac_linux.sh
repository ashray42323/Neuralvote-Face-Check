#!/usr/bin/env bash
# NeuralVote one-click start (macOS / Linux). First run installs everything (2-5 min).
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "Creating virtual environment..."
  PY=""
  for c in python3.12 python3.13 python3; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(not (3, 12) <= sys.version_info[:2] <= (3, 13))'; then
      PY="$c"; break
    fi
  done
  if [ -z "$PY" ]; then echo "Please install Python 3.12 from python.org."; exit 1; fi
  "$PY" -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  pip install -r requirements.txt
else
  source .venv/bin/activate
fi
# Only this computer can open the app. A second copy refuses to start on the same port.
streamlit run app.py --server.address localhost --server.port 8501
