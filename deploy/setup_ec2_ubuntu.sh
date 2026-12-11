#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_URL="${REPO_URL:-}"
APP_DIR="${APP_DIR:-/opt/chan}"
APP_USER="${APP_USER:-ubuntu}"
LOCAL_SOURCE_DIR="${LOCAL_SOURCE_DIR:-}"
APP_DIR_RESOLVED="$(readlink -f "$APP_DIR" 2>/dev/null || printf '%s' "$APP_DIR")"

if [ -z "$LOCAL_SOURCE_DIR" ] && [ -f "$SCRIPT_DIR/../main.py" ] && [ -d "$SCRIPT_DIR/../chan" ]; then
  LOCAL_SOURCE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
fi

sudo apt-get update
sudo apt-get install -y git python3 python3-venv python3-pip rsync

sudo install -d -o "$APP_USER" -g "$APP_USER" "$(dirname "$APP_DIR")"

if [ -n "$LOCAL_SOURCE_DIR" ]; then
  LOCAL_SOURCE_RESOLVED="$(readlink -f "$LOCAL_SOURCE_DIR" 2>/dev/null || printf '%s' "$LOCAL_SOURCE_DIR")"

  if [ "$LOCAL_SOURCE_RESOLVED" != "$APP_DIR_RESOLVED" ]; then
    sudo rm -rf "$APP_DIR"
    sudo install -d -o "$APP_USER" -g "$APP_USER" "$APP_DIR"
    sudo rsync -a --delete \
      --exclude '.git/' \
      --exclude '.venv/' \
      --exclude '__pycache__/' \
      "$LOCAL_SOURCE_DIR/" "$APP_DIR/"
  fi
elif [ ! -d "$APP_DIR/.git" ]; then
  if [ -z "$REPO_URL" ]; then
    cat <<EOF
Set REPO_URL to an authenticated Git URL for first-time server installs, for example:

  REPO_URL=git@github.com:WanruXX/chan.git ./setup_ec2_ubuntu.sh

Or run this script from a checked-out copy of the repository so it deploys from local files.
EOF
    exit 1
  fi

  sudo -u "$APP_USER" git clone "$REPO_URL" "$APP_DIR"
else
  sudo -u "$APP_USER" git -C "$APP_DIR" pull --ff-only
fi

sudo chown -R "$APP_USER:$APP_USER" "$APP_DIR"
sudo -u "$APP_USER" python3 -m venv "$APP_DIR/.venv"
sudo -u "$APP_USER" "$APP_DIR/.venv/bin/pip" install --upgrade pip
sudo -u "$APP_USER" "$APP_DIR/.venv/bin/pip" install -r "$APP_DIR/requirements.txt"

if [ ! -f "$APP_DIR/.env" ]; then
  cat <<EOF
Create $APP_DIR/.env before starting the service, for example:

GATE_API_KEY=...
GATE_API_SECRET=...
CHAN_GATE_ENV=live
EOF
fi

sudo cp "$APP_DIR/deploy/chan-live-trader.service" /etc/systemd/system/chan-live-trader.service
sudo install -m 755 "$APP_DIR/deploy/chan-live-trader" "$APP_DIR/.venv/bin/chan-live-trader"
sudo ln -sfn "$APP_DIR/.venv/bin/chan-live-trader" /usr/local/bin/chan-live-trader
sudo systemctl daemon-reload
sudo systemctl enable chan-live-trader.service

cat <<EOF
Setup complete.

Next steps:
1. Create $APP_DIR/.env with Gate.io credentials.
2. Start service: sudo systemctl start chan-live-trader
3. View logs: sudo journalctl -u chan-live-trader -f
4. Tail this month's runtime log: tail -F "$APP_DIR/chan/logs/runtime-\$(date -u +%Y-%m).log"
EOF
