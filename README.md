# Chan Live Trader

Terminal runner for a Chan FX-driven ETH futures strategy using Gate.io REST APIs.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `.env` locally with the required credentials. Do not commit `.env`.

```text
GATE_API_KEY=...
GATE_API_SECRET=...
GATE_DEMO_API_KEY=...
GATE_DEMO_API_SECRET=...
```

## Run

Live trading:

```powershell
$env:CHAN_GATE_ENV="live"
python main.py
```

Gate.io demo/testnet:

```powershell
$env:CHAN_GATE_ENV="demo"
python main.py
```

The runner prints the initial futures account balance after startup. Press `Ctrl+C` for manual shutdown; it requires two confirmations and reports any open position first.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

Gate.io demo tests use `GATE_DEMO_API_KEY` and `GATE_DEMO_API_SECRET`. Write-style demo calls are skipped unless `GATE_DEMO_ENABLE_WRITE_CALLS=1` is set.

## Deployment Notes

Use environment variables or a secrets manager for credentials on AWS. Runtime logs are written under `chan/logs/`; generated log files are ignored by Git.

For a basic EC2 Ubuntu deployment:

```bash
curl -fsSL https://raw.githubusercontent.com/WanruXX/chan/main/deploy/setup_ec2_ubuntu.sh -o setup_ec2_ubuntu.sh
chmod +x setup_ec2_ubuntu.sh
./setup_ec2_ubuntu.sh
```

Then create `/opt/chan/.env` on the instance with live Gate.io credentials and start the service:

```bash
sudo systemctl start chan-live-trader
sudo journalctl -u chan-live-trader -f
```
