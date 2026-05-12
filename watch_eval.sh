#!/bin/bash
# Watchdog: restart eval_bot whenever it dies, until all assets are done
# Usage: ./watch_eval.sh [--dry-run]

cd "$(dirname "$0")"

while true; do
    echo "=== $(date): Starting eval_bot ==="
    .venv/bin/python -u src/binary_trader/eval_bot.py --cycles 50 --no-gemini "$@" 2>&1 | tee -a eval_bot_run.log
    echo "=== $(date): Bot died, restarting in 5s ==="
    sleep 5
done
