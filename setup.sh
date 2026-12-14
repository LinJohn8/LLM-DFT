#!/bin/sh
set -eu
cd "$(dirname "$0")"
version_check="import sys; sys.exit(0 if sys.version_info[:2] in ((3, 11), (3, 12), (3, 13)) else 'Use Python 3.11 through 3.13')"
if [ ! -x .venv/bin/python ]; then
    python3 -c "$version_check"
    python3 -m venv .venv
fi
.venv/bin/python -c "$version_check"
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m dft_ai_sim.cli setup initialize
