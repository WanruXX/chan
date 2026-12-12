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
ssh -i "C:\Users\15357\.ssh\myjiushuserver_key.pem" ubuntu@51.21.159.15
```

For Ubuntu AMIs, the username is usually `ubuntu`.

If Windows complains about key permissions, run:

```powershell
icacls "C:\Users\15357\.ssh\myjiushuserver_key.pem" /inheritance:r
icacls "C:\Users\15357\.ssh\myjiushuserver_key.pem" /grant:r "$($env:USERNAME):(R)"
```

For connection debugging:

```powershell
ssh -vvv -i "C:\Users\15357\Downloads\myawskey.pem" ubuntu@51.21.159.15
```

Common meanings:

- `Connection timed out`: security group, subnet routing, or missing public IP
- `Permission denied (publickey)`: wrong username or wrong key pair
- `Connection refused`: SSH service on the instance is not accepting connections

## Deploying The App On The Instance

After SSH works, clone Chan and its Jiushu submodule on the EC2 instance as
`ubuntu`. Use HTTPS to clone the public repositories without GitHub
credentials. The EC2 `.pem` key only gets you onto the server; it does not
authenticate you to GitHub.

```bash
sudo apt-get update && sudo apt-get install -y git &&
  git clone --recurse-submodules https://github.com/WanruXX/chan.git ~/chan-src &&
  cd ~/chan-src &&
  bash deploy/setup_ec2_ubuntu.sh
```

Downloading just the installer does not download the application. Running it
from the checkout uses the local source instead of requiring `REPO_URL`.
These commands are for a fresh install: the local-source installer replaces
`/opt/chan`, including any existing `.env` and runtime logs there.

The installer runs pip as `ubuntu`, uses a temporary directory under `/var/tmp`
instead of the smaller `/tmp` mount, and disables pip's download cache. Make
sure both `/var/tmp` and `/opt/chan` have enough free space for the PyTorch
download, unpacking, and installation.

If an older installer stopped during dependency installation and already
created `/opt/chan/.venv`, resume from the `ubuntu` shell without replacing
`/opt/chan`:

```bash
(
  pip_tmp=$(mktemp -d /var/tmp/chan-pip.XXXXXX) || exit
  trap 'rmdir -- "$pip_tmp"' EXIT
  TMPDIR="$pip_tmp" /opt/chan/.venv/bin/python -m pip install \
    --no-cache-dir -r /opt/chan/requirements.txt
)
```

#### Registering the service after a manual pip install

If pip succeeds but `systemctl start` reports `Unit chan-live-trader.service
not found`, the installer stopped before copying the unit. `daemon-reload`
alone cannot install it. Run the following on EC2 after pip succeeds. If pip
already succeeded, skip the preceding pip command and run only this block:

```bash
sudo install -m 644 /opt/chan/deploy/chan-live-trader.service /etc/systemd/system/chan-live-trader.service &&
  sudo install -m 755 /opt/chan/deploy/chan-live-trader /opt/chan/.venv/bin/chan-live-trader &&
  sudo ln -sfn /opt/chan/.venv/bin/chan-live-trader /usr/local/bin/chan-live-trader &&
  sudo systemctl daemon-reload &&
  systemctl show -p LoadState -p FragmentPath chan-live-trader.service
```

Confirm the output shows `LoadState=loaded` and
`FragmentPath=/etc/systemd/system/chan-live-trader.service`. If a source file
is missing under `/opt/chan/deploy`, use the corresponding file from
`~/chan-src/deploy` only if that checkout matches the deployed revision.
These commands do not start the service. Do not rerun the installer just to
register the unit; it can replace `/opt/chan`.

Upload the trusted V2 model separately to `~/chan-models` as the service user.
Set `CHAN_MODEL_PATH` to the absolute path of the uploaded file.
After the installer finishes, stay logged in to the instance as `ubuntu`
and create or edit the private runtime environment file:

```bash
umask 077
touch /opt/chan/.env &&
  chmod 600 /opt/chan/.env &&
  nano /opt/chan/.env
```

`touch` does not overwrite an existing file. For a fresh install, paste the
example below and replace the placeholders. If the file already exists,
edit only the settings you need and leave any `CHAN_V2_MILESTONE_STATE=`
line untouched. In Nano, press **Ctrl+O**, then **Enter** to save, and
**Ctrl+X** to exit. Do not rerun the installer just to edit this file.

```dotenv
GATE_API_KEY=your_live_key
GATE_API_SECRET=your_live_secret
CHAN_GATE_ENV=live
CHAN_MODEL_PATH=/home/ubuntu/chan-models/ETH_policy_v2.pkl
CHAN_V2_INITIAL_BASE_USDT=1000
CHAN_V2_INITIAL_POOL_USDT=4000
# Optional live monitoring; uncomment and replace with your private ping URL.
# CHAN_HEARTBEAT_URL=https://hc-ping.com/your-check-uuid
```

### Running the static-cell policy

The installer installs the service unit without enabling or starting it.
Deploy this Chan revision, its Jiushu submodule, and the trusted V2 model.
Use a dedicated Gate account in standard Hedge mode (not One-Way or Hedge
Split). On every start, the entire USDT futures account must have no open
orders or positions. Do not run another trader against it. Before the
first start, verify that the flat futures balance equals the configured
base and that available spot USDT covers the configured virtual pool.
Chan does not transfer funds on first start.

With `CHAN_GATE_ENV=live`, the service refuses to start unless
`CHAN_V2_ENABLE_LIVE=1` is set. Leaving it unset is not a dry run. When ready
to supervise the run, add `CHAN_V2_ENABLE_LIVE=1` to `/opt/chan/.env`, then
start the service. This **trades real funds and automatically transfers
funds at milestones**. Keep the service disabled at boot so a restart is
always deliberate:

```bash
sudo systemctl daemon-reload
sudo systemctl start chan-live-trader
sudo journalctl -u chan-live-trader --since "2 minutes ago" --no-pager
sudo tail -F "/opt/chan/chan/logs/runtime-$(date -u +%Y-%m).log"
```

Re-run the `tail` command at the start of a new UTC month to follow the new file.

For warmup, Chan fetches two days of one-minute candles and uses native
five-minute candles for the older part of its ten-day k5 history. Requesting
ten days of one-minute candles would exceed Gate's trailing 10,000-candle limit
even with pagination.

Once the service is running, verify its OOM score adjustment with
`cat /proc/$(systemctl show -p MainPID --value chan-live-trader)/oom_score_adj`.
`OOMScoreAdjust=-250` makes Chan less likely to be selected by the kernel's
OOM killer; it does not reserve memory or prevent an OOM kill. Chan checks
Linux `MemAvailable` every 30 seconds and, below 512 MiB, attempts a guarded
history trim at most once every five minutes. It keeps at least 4,320 candles
and skips the trim if the indicators need older anchors. Trimming only sheds
history; it cannot free the model's baseline memory or replace RAM headroom.

At a milestone Chan keeps existing entries, positions, and exits. It waits five
seconds after the transfer attempt before comparing wallet balances. If funding
does not match, Chan continues posting at the original base and withholds the
heartbeat. It rechecks without resending and activates the new base only after
the wallet changes and live exposure reconcile.

The futures wallet total must move by the exact amount, excluding unrealized
P&L. If spot is readable both before and after the transfer, its change must
match too; otherwise Chan can confirm on futures alone. Do not move funds
manually while an intent is pending. The runtime log records the transfer
direction and amount and the confirmation mode. If Gate cannot release enough
available collateral for a milestone, check the runtime log and Gate.

After a crash, check Gate directly. Cancel resting orders, close both Hedge
legs, and check any unresolved funding transfer before restarting. Keep the
saved checkpoint; Chan continues toward the same target using the realized
futures balance rather than resetting to the initial balance.

Chan checks signed Gate liquidation history for ETH_USDT at 23:55:30 UTC if
the last post-close futures balance is below 50 USDT. Live marked equity below
50 USDT also enables the daily check, even if no order close was observed.
A post-close balance of 5 USDT or less, or live marked equity falling to
that level, triggers an immediate lookup.
On restart, the check runs only if the flat balance is below 50 USDT. Events
from before the first monitored launch are not eligible for automatic recovery. If Gate
confirms a liquidation, Chan suspends new entries, cancels remaining entries,
and keeps normal exit management for reconciled surviving Hedge legs. Once
the entire USDT futures account is flat with a nonnegative balance, Chan can
transfer the full current stage base from spot, no earlier than the next UTC
day. Any positive residual stays in futures. The virtual pool and any readable
spot balance must cover the full amount. A failed spot read does not by itself
prevent the transfer attempt. If the refill is not confirmed, Chan keeps
entries paused and withholds the heartbeat. The stage and target do not change.
If the history lookup fails during trading, Chan
withholds new entries while retrying every five minutes. Nonpositive equity
without a confirmed liquidation also blocks entries, but does not trigger a transfer.

If Chan reports `liquidation_requires_operator_review` or stops before finishing
tracked-order reconciliation, check the Gate history,
remaining orders and both Hedge legs, futures balance, and any pending transfer
against the saved checkpoint. Unmatched or remaining exposure blocks the refill.
Do not send funds or clear the saved checkpoint
without reconciling it first.

For routine pauses that leave the service running, see the
[operator controls](../README.md#operator-controls). `resume` clears a manual
trading pause; `--resume` cancels a scheduled stop.

#### Healthchecks.io heartbeat

To enable monitoring, set `CHAN_HEARTBEAT_URL` in the server's `/opt/chan/.env`
to your private Healthchecks.io ping URL before starting Chan. Leave it unset
to disable monitoring. The live runner pings after
warmup when it has fresh completed candles, then every 15 minutes. Delivery runs off
the trading loop; failed requests are retried after one minute. Demo and
offline runs do not ping.

In the Healthchecks.io dashboard, set the check's **Period** to **15 minutes**
and **Grace Time** to **5 minutes**. Healthchecks.io alerts about **20 minutes
after the last successful ping**, not necessarily 20 minutes after a crash.
A deliberate shutdown also stops pings; pause the check in Healthchecks.io
during planned downtime.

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

## Deploying a Pulled Revision

The service runs from `/opt/chan`, not `~/chan-src`. Pulling updates the
checkout but does not deploy them. If Chan is running, use the supervised
shutdown procedure above and wait for it to stop. After a crash, verify
open orders and positions directly in Gate before restarting.

On the instance, run as `ubuntu`:

```bash
(
  set -e -o pipefail
  cd ~/chan-src
  git pull --ff-only
  git submodule update --init --recursive
  git ls-files --recurse-submodules -z |
    rsync -a --from0 --files-from=- \
      --exclude='/.env' --exclude='/.venv/***' \
      --exclude='/chan/logs/***' --exclude='/logs/***' \
      ./ /opt/chan/
)
```

This copies tracked files, including Jiushu, without deleting anything from
the installation. It preserves `/opt/chan/.env` and its funding checkpoint,
the virtual environment, runtime logs, and the separately uploaded model.
If the release requires removing an obsolete installed file, follow that
release's migration instructions. Do not rerun the fresh-install script to
deploy an update.

If dependencies changed, install the updated requirements into the existing
virtual environment before starting. If the service unit changed, copy it
from `/opt/chan/deploy` into `/etc/systemd/system` and run
`sudo systemctl daemon-reload`. Neither step is needed for a code-only update.

When ready to supervise live trading, start the installed revision and check
the journal for the warmup-complete message:

```bash
sudo systemctl start chan-live-trader
sudo journalctl -u chan-live-trader -n 50 -f
```

Press **Ctrl+C** to exit the journal view; Chan keeps running.

## Do You Need To Keep SSH Open?

No. The app should run as a `systemd` service.

This repo includes [chan-live-trader.service](./chan-live-trader.service), which is installed by [setup_ec2_ubuntu.sh](./setup_ec2_ubuntu.sh). Once the service is enabled and started, it continues running after you close the SSH session.

Useful checks after reconnecting later:

```bash
sudo systemctl is-enabled chan-live-trader
sudo systemctl is-active chan-live-trader
sudo systemctl status chan-live-trader --no-pager
```

During a supervised live run these should report `disabled` and `active`.