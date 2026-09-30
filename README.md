# Chan Live Trader

Terminal runner for a Chan FX-driven ETH futures strategy using Gate.io REST APIs.

## Setup

Initialize the Jiushu submodule before running or installing Chan:

```powershell
git submodule update --init --recursive
```

Chan imports its feature enum, local feature count, feature groups, and discrete-feature
metadata from Jiushu. `chan.utils.utilities` re-exports these definitions for existing
callers; `FEAT_NUM` is an alias of Jiushu's `LOCAL_FEAT_NUM` (currently 53). The local
tensor width excludes macro counts and model-output features. Computing the new local
features and migrating legacy model artifacts are separate refactor steps.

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

For a basic EC2 Ubuntu deployment, SSH into the instance first.

If the GitHub repo is public, you can bootstrap directly from GitHub:

```bash
curl -fsSL https://raw.githubusercontent.com/WanruXX/chan/main/deploy/setup_ec2_ubuntu.sh -o setup_ec2_ubuntu.sh
chmod +x setup_ec2_ubuntu.sh
./setup_ec2_ubuntu.sh
```

If the GitHub repo is private, use one of these approaches instead:

```bash
# Option 1: clone with an authenticated Git URL after configuring SSH or a token
git clone git@github.com:WanruXX/chan.git
cd chan
./deploy/setup_ec2_ubuntu.sh

# Option 2: copy the repo to the server first, then run the script from that checkout
cd chan
./deploy/setup_ec2_ubuntu.sh
```

For first-time private-repo installs that should clone directly to `/opt/chan`, set an authenticated `REPO_URL`:

```bash
REPO_URL=git@github.com:WanruXX/chan.git ./deploy/setup_ec2_ubuntu.sh
```

Then create `/opt/chan/.env` on the instance with live Gate.io credentials and start the service:

```bash
sudo systemctl start chan-live-trader
sudo journalctl -u chan-live-trader -f
tail -f /opt/chan/chan/logs/runtime.log
```

For AWS Console launch, security group, and Windows SSH `.pem` usage notes, see [deploy/aws_ec2_quickstart.md](deploy/aws_ec2_quickstart.md).
