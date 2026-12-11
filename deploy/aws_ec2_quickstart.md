# AWS EC2 Quickstart

These notes cover the practical AWS Console and SSH steps used to deploy this terminal app on Ubuntu EC2.

## Launching The Instance

Use `EC2 -> Launch instance` with these settings:

- AMI: Ubuntu Server 22.04 or 24.04
- Instance type: `t3.small` to start, `t3.medium` if the model memory footprint is higher
- Storage: at least `20 GB` gp3
- Key pair: create or select an existing `.pem` key
- Security group inbound rule: `SSH`, `TCP`, port `22`, source `My IP`

This app is a background terminal service. It does not need HTTP or HTTPS ports open.

## Port 22 And SSH

Keep SSH on port `22` unless there is a concrete reason to change it.

- Port `22` is the standard SSH port and is the simplest option
- Restricting the source IP matters more than changing the port number
- Changing SSH to `20022` is optional and can break the AWS browser-based EC2 Instance Connect flow
- If you want to remove inbound SSH entirely later, use AWS Systems Manager Session Manager instead

To confirm your current public IP from Windows PowerShell:

```powershell
(Invoke-RestMethod "https://checkip.amazonaws.com").Trim()
```

The security group source for port `22` should match that public IP.

## Connecting From Windows With A PEM Key

Use PowerShell and the built-in SSH client:

```powershell
ssh -i "C:\Users\YOUR_USER\Downloads\your-key.pem" ubuntu@YOUR_EC2_PUBLIC_IP
```

Example:

```powershell
ssh -i "C:\Users\15357\Downloads\myawskey.pem" ubuntu@56.228.8.46
```

For Ubuntu AMIs, the username is usually `ubuntu`.

If Windows complains about key permissions, run:

```powershell
icacls "C:\Users\15357\Downloads\myawskey.pem" /inheritance:r
icacls "C:\Users\15357\Downloads\myawskey.pem" /grant:r "$($env:USERNAME):(R)"
```

For connection debugging:

```powershell
ssh -vvv -i "C:\Users\15357\Downloads\myawskey.pem" ubuntu@56.228.8.46
```

Common meanings:

- `Connection timed out`: security group, subnet routing, or missing public IP
- `Permission denied (publickey)`: wrong username or wrong key pair
- `Connection refused`: SSH service on the instance is not accepting connections

## Deploying The App On The Instance

After SSH works, run:

```bash
curl -fsSL https://raw.githubusercontent.com/WanruXX/chan/main/deploy/setup_ec2_ubuntu.sh -o setup_ec2_ubuntu.sh
chmod +x setup_ec2_ubuntu.sh
./setup_ec2_ubuntu.sh
```

Then create the runtime environment file:

```bash
sudo tee /opt/chan/.env > /dev/null <<'EOF'
GATE_API_KEY=your_live_key
GATE_API_SECRET=your_live_secret
CHAN_GATE_ENV=live
EOF
```

Then start and inspect the service:

```bash
sudo systemctl start chan-live-trader
sudo systemctl status chan-live-trader --no-pager
sudo journalctl -u chan-live-trader -f
```

### Running the static-cell policy

The default unit now runs the static-cell policy in production. Its pickle
uses the static-cell loader and does not require legacy `feature_config`.

Deploy the static-cell code and its Jiushu submodule, and place the trusted
policy at `/opt/chan/chan/models/ETH_policy_v1.pkl`, readable by the service
user. For production, set `GATE_API_KEY` and `GATE_API_SECRET` in
`/opt/chan/.env` and restrict access to that file. Use a dedicated
account in standard Hedge mode (not One-Way or Hedge Split), with no existing
ETH_USDT positions or open orders on either side.
Stop any other process trading that contract on the same account.

On an existing installation, update the drop-in with `sudo systemctl edit
chan-live-trader`. Older overrides replace `ExecStart`, so make sure it
includes the shutdown socket:

```ini
[Unit]
RefuseManualStop=yes

[Service]
RuntimeDirectory=chan-live-trader
RuntimeDirectoryMode=0700
ExecStart=
ExecStart=/opt/chan/.venv/bin/python /opt/chan/main.py --static-cell-live --shutdown-socket /run/chan-live-trader/shutdown.sock
Restart=no
OOMScoreAdjust=-250
```

`OOMScoreAdjust=-250` makes Chan less likely to be selected by the kernel's
OOM killer; it does not reserve memory or prevent an OOM kill. Chan checks
Linux `MemAvailable` every 30 seconds and, below 512 MiB, attempts a guarded
history trim at most once every five minutes. It keeps at least 4,320 candles
and skips the trim if the indicators need older anchors. Trimming only sheds
history; it cannot free the model's baseline memory or replace RAM headroom.
After starting the service, verify the setting with
`cat /proc/$(systemctl show -p MainPID --value chan-live-trader)/oom_score_adj`.

`--static-cell-live` **trades real funds**. For the first upgrade, confirm
Gate is flat with no open ETH_USDT orders and stop the old service before
enabling this guard. Then reload and start; don't use `restart`:

```bash
sudo systemctl daemon-reload
sudo systemctl start chan-live-trader
sudo journalctl -u chan-live-trader -n 50 --no-pager
sudo tail -F /opt/chan/chan/logs/runtime.log
```

For routine shutdown or before deploying updates, run from an SSH terminal:

```bash
sudo /opt/chan/.venv/bin/python /opt/chan/main.py --shutdown
```

Chan pauses new entries while you review Gate's open orders and positions.
Choose:

1. **Market close and stop:** type `Y` at each applicable prompt to cancel
   outstanding orders and market-close exposure, including fills that race
   cancellation. The estimated return uses Gate's mark price and average entry
   before fees; it is not a guaranteed execution price.
2. **Scheduled stop:** confirm with `Y` to cancel unfilled entry quantities and
   pause new entries. Filled positions and their exits keep running under the
   normal strategy. The command returns after scheduling, not after shutdown.
3. **Cancel:** leave Chan running without applying the shutdown request.

To undo a scheduled stop before Chan exits:

```bash
sudo /opt/chan/.venv/bin/python /opt/chan/main.py --resume
```

Resuming enables new entries; it does not recreate cancelled orders or replay
missed signals. It cannot undo an approved immediate market close. Disconnecting
before approval or letting the preview expire leaves the service running. If
the order or position snapshot changes, request a fresh preview.

After approval, wait for Gate flatness confirmation and check that systemd
reports `inactive` before deploying. If Gate cannot confirm the cleanup,
Chan continues managing the drain with new entries paused. Manual service
stop/restart is refused, but crashes, forced signals and host shutdown can
still interrupt the process. Do not rely on this guard for restart recovery.

Startup checks the open-order list and both Hedge legs in Gate.io's futures
positions list. If a private REST request fails, look for `Gate.io label:` in
the journal for the exchange's error code. A failed lookup does not count as a
flat account.

After a crash, check both ETH_USDT positions and open orders directly in Gate
before restarting. The runner does not recover its in-memory order tracking or
manage positions left behind by a previous process.

For testnet instead, use `--static-cell-demo` with `GATE_DEMO_API_KEY` and
`GATE_DEMO_API_SECRET`. Finished slots are archived separately by mode:
`chan/logs/live_finished_orders.jsonl` and `chan/logs/demo_finished_orders.jsonl`.

## Do You Need To Keep SSH Open?

No. The app should run as a `systemd` service.

This repo includes [chan-live-trader.service](./chan-live-trader.service), which is installed by [setup_ec2_ubuntu.sh](./setup_ec2_ubuntu.sh). Once the service is enabled and started, it continues running after you close the SSH session.

Useful checks after reconnecting later:

```bash
sudo systemctl is-enabled chan-live-trader
sudo systemctl is-active chan-live-trader
sudo systemctl status chan-live-trader --no-pager
```

You want `enabled` and `active`.