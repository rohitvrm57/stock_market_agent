#!/usr/bin/env bash
# Intraday exit checks for open paper trades, 09:15-15:30 IST, every 5 minutes.
# Started by launchd on weekdays at 09:10 (see README). Paper only: no orders.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
mkdir -p journal/logs
exec caffeinate -i stock-agents monitor "$@" >> "journal/logs/monitor-$(date +%F).log" 2>&1
