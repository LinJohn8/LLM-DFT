#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo 'Run sh setup.sh first.' >&2
    exit 1
fi
if [ "$#" -eq 0 ]; then
    set -- setup menu
fi
exec .venv/bin/python -m dft_ai_sim.cli "$@"
