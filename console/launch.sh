#!/bin/bash
# Starts the agent2vla console if it is not running, then opens its window.
D=$(dirname "$(readlink -f "$0")"); URL=http://127.0.0.1:8765
if ! curl -s -m 1 -o /dev/null $URL/ping; then
  mkdir -p ~/.cache/agent2vla
  nohup python3 "$D/app.py" >> ~/.cache/agent2vla/app.log 2>&1 &
  for i in $(seq 40); do curl -s -m 1 -o /dev/null $URL/ping && break; sleep 0.25; done
fi
if command -v google-chrome > /dev/null; then exec google-chrome --app=$URL/ --window-size=1500,950
else exec xdg-open $URL/; fi
