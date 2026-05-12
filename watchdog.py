#!/usr/bin/env python3
"""Single-instance watchdog — restarts eval_bot when it dies, no duplicates."""
import subprocess, time, sys, os
from pathlib import Path

ROOT = Path(__file__).parent
SCRIPT = ROOT / "src" / "binary_trader" / "eval_bot.py"
LOG = ROOT / "eval_bot_run.log"

while True:
    # Check if any eval_bot is already running
    result = subprocess.run(
        ["pgrep", "-f", "eval_bot.py"],
        capture_output=True, text=True
    )
    pids = [p for p in result.stdout.strip().split("\n") if p and p != str(os.getpid())]
    if pids:
        print(f"[watchdog] {time.strftime('%H:%M:%S')} Bot already running (PIDs={','.join(pids)}), waiting 30s...")
        time.sleep(30)
        continue

    print(f"[watchdog] {time.strftime('%H:%M:%S')} Starting eval_bot...", flush=True)
    proc = subprocess.Popen(
        [sys.executable, "-u", str(SCRIPT), "--cycles", "30"],
        stdout=open(LOG, "a"), stderr=subprocess.STDOUT,
        cwd=ROOT,
    )
    proc.wait()
    print(f"[watchdog] {time.strftime('%H:%M:%S')} Bot exited, restarting in 5s...", flush=True)
    time.sleep(5)
