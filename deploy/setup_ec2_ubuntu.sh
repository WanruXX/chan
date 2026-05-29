#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/WanruXX/chan.git}"
APP_DIR="${APP_DIR:-/opt/chan}"
APP_USER="${APP_USER:-ubuntu}"

sudo apt-get update
sudo apt-get install -y git python3 python3-venv python3-pip

if [ ! -d "$APP_DIR/.git" ]; then
  sudo git clone "$REPO_URL" "$APP_DIR"
else
  sudo git -C "$APP_DIR" pull --ff-only
fi

sudo chown -R "$APP_USER:$APP_USER" "$APP_DIR"
python3 -m venv "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/pip" install --upgrade pip
"$APP_DIR/.venv/bin/pip" install -r "$APP_DIR/requirements.txt"

if [ ! -f "$APP_DIR/.env" ]; then
  cat <<EOF
Create $APP_DIR/.env before starting the service, for example:

GATE_API_KEY=...
GATE_API_SECRET=...
CHAN_GATE_ENV=live
EOF
fi

sudo cp "$APP_DIR/deploy/chan-live-trader.service" /etc/systemd/system/chan-live-trader.service
sudo systemctl daemon-reload
sudo systemctl enable chan-live-trader.service

cat <<EOF
Setup complete.

Next steps:
1. Create $APP_DIR/.env with Gate.io credentials.
2. Start service: sudo systemctl start chan-live-trader
3. View logs: sudo journalctl -u chan-live-trader -f
EOF