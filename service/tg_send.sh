#!/bin/bash
# tg_send.sh — send a message through the Telegram bot the Hermes gateway already uses.
# The token lives in the gateway process environment, not in this shell, so it is read
# from /proc/<pid>/environ and never written to disk or echoed.
#
#   bash tg_send.sh "message text"
set -u

MSG="${1:-}"
[ -n "$MSG" ] || { echo "usage: tg_send.sh <message>" >&2; exit 1; }

TOKEN=""; CHAT=""
for p in $(pgrep -f "gateway" | head -40); do
  env_dump=$(tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null) || continue
  if printf '%s\n' "$env_dump" | grep -q '^TELEGRAM_BOT_TOKEN='; then
    TOKEN=$(printf '%s\n' "$env_dump" | sed -n 's/^TELEGRAM_BOT_TOKEN=//p' | head -1)
    CHAT=$(printf '%s\n' "$env_dump" | sed -n 's/^TELEGRAM_HOME_CHANNEL=//p' | head -1)
    break
  fi
done

[ -n "$TOKEN" ] || { echo "no TELEGRAM_BOT_TOKEN found in any gateway process" >&2; exit 1; }
[ -n "$CHAT" ] || { echo "no TELEGRAM_HOME_CHANNEL found" >&2; exit 1; }

resp=$(curl -sS --max-time 30 -X POST "https://api.telegram.org/bot${TOKEN}/sendMessage" \
  --data-urlencode "chat_id=${CHAT}" \
  --data-urlencode "text=${MSG}" \
  --data-urlencode "disable_web_page_preview=true")
ok=$(printf '%s' "$resp" | sed -n 's/.*"ok":\(true\|false\).*/\1/p')
if [ "$ok" = "true" ]; then
  echo "sent to chat ${CHAT}"
else
  echo "send failed: $(printf '%s' "$resp" | head -c 300)" >&2
  exit 1
fi