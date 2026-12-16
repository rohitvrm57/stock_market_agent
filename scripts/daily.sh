#!/usr/bin/env bash
# Daily run: pick stocks, let each stock's agent decide, settle paper trades,
# and update journal/JOURNAL.md with the current weight of every signal.
# Not scheduled by default. See README "Daily journal" for a cron line.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
mkdir -p journal/logs
suffix=""
[[ " $* " == *" spread "* ]] && suffix="-spread"
stock-agents daily -v "$@" 2>&1 | tee "journal/logs/$(date +%F)${suffix}.log"
