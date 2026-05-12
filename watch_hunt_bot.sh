#!/bin/bash
while true; do
  clear
  echo "╔════════════════════════════════════════════════════════════╗"
  echo "║         HUNT BOT LIVE PROGRESS DASHBOARD                   ║"
  echo "╚════════════════════════════════════════════════════════════╝"
  echo ""
  
  # Check if bot is running
  if pgrep -f "hunt_bot.py" > /dev/null; then
    echo "✓ Status: RUNNING"
  else
    echo "✗ Status: STOPPED"
  fi
  
  echo ""
  echo "LATEST LOG EVENTS:"
  echo "─────────────────────────────────────────────────────────────"
  tail -15 hunt_bot.log | grep -E "ROUND|CLAUDE TUNER|Evaluation|DROP|WIN|LOSS" | tail -12
  
  echo ""
  echo "TRADE CSV (Recent):"
  echo "─────────────────────────────────────────────────────────────"
  if [ -f hunt_trades.csv ]; then
    tail -5 hunt_trades.csv | awk -F',' '{print $1, $2, $3, $4, "→", $6}' 2>/dev/null | head -4
    echo "Total trades: $(tail -n +2 hunt_trades.csv | wc -l)"
  fi
  
  echo ""
  echo "CLAUDE TUNING LOG:"
  echo "─────────────────────────────────────────────────────────────"
  if [ -f claude_tuning_log.csv ]; then
    tail -3 claude_tuning_log.csv | awk -F',' '{print "Round " $2 ": " $7 " → " $8}' 2>/dev/null
  fi
  
  echo ""
  echo "Last updated: $(date)"
  echo "Press Ctrl+C to stop monitoring"
  sleep 10
done
