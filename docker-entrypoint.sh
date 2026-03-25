#!/bin/bash
set -e

RUN_MODE=${RUN_MODE:-inference}

echo "Starting minGPT in ${RUN_MODE} mode..."

if [ "$RUN_MODE" = "training" ]; then
    exec python training.py "$@"
elif [ "$RUN_MODE" = "inference" ]; then
    exec uvicorn app:app --host 0.0.0.0 --port 8000 "$@"
else
    exec "$@"
fi
