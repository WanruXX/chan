# Chan Live Trader

Terminal runner for a Chan FX-driven ETH futures strategy using Gate.io REST APIs.

## Setup

Chan runs and replays exported V2 policies. Model training and export live in
the [Jiushu submodule](./jiushu/), not in Chan.

Initialize the Jiushu submodule before running or installing Chan:

```powershell
git submodule update --init --recursive
```

Chan imports its feature enum, local feature count, feature groups, and discrete-feature
metadata from Jiushu. `chan.utils.utilities` re-exports these definitions for existing
callers; `FEAT_NUM` is an alias of Jiushu's `LOCAL_FEAT_NUM` (currently 53). The local
tensor width excludes macro counts and model-output features. Computing the new local
features and integrating the unfinished decision model are separate refactor steps.

## Static-cell V2 offline replay

Run the supplied model and fixture without contacting Gate:

```powershell
python -m scripts.static_cell_v2_replay
```

Set `CHAN_V2_INITIAL_BASE_USDT=1000` and `CHAN_V2_INITIAL_POOL_USDT=4000`
in your local `.env`, or use `--base 1000` to run a fresh replay with a pool
four times that base. These are starting values, not a live milestone record.
The replay reports its minimum virtual pool, and exits nonzero on a negative
pool or any mismatch. The supplied V2 fixture has 10 days of warmup
(2,880 completed five-minute bars) before the seven-day replay window.
The final day is reserved for resolving existing orders, with no new k1
entries. For shorter fixtures, `--prefix` accepts earlier consecutive candles
in the same JSON format. Export the k5 expectations from the same history,
including the preceding mature EX donors. The fixture does not include
expected funded V2 account outcomes.

No orders or transfers are sent by this replay.

Run `python -m pytest -q -rs tests/test_v2_account_resume.py` to check the
separate production funded-account fixture in `scripts/executor_fixture`.
These tests resume from the saved checkpoint and use the fixture's candidate
events to validate account execution independently of model inference.
They compare each close through the two-day follow-up and require a complete
post-refill trade in the liquidation case.
Missing cases are reported as skipped, not passed.

The live milestone controller sizes crossing-bar posts against the old base,
then calculates the 4:1 pool-to-futures split from the saved crossing mark,
including overshoot. Open positions, resting entries, and exit deadlines carry
through unchanged. The controller briefly pauses new posts while it checks
funding and continues normal fill and exit handling. If the milestone transfer
does not reconcile, Chan keeps trading on the old base, withholds the heartbeat,
and does not send another transfer. It reconciles live orders and Hedge
positions before activating the new base. Gate must have enough available
futures collateral for the full transfer; Chan does not flatten or clip it.
The stage and transfer intent are saved in `CHAN_V2_MILESTONE_STATE` in `.env`.

Chan reads balances before moving funds, then waits five seconds after the
submission attempt before comparing balance changes. It requires the exact
futures wallet delta (excluding unrealized P&L) and, when readable before and
after, the matching spot delta. If spot cannot be read, futures alone can
confirm funding. A readable spot mismatch is not ignored. Chan logs the
amount, direction, and whether confirmation was `spot_and_futures` or
`futures_only`; it does not depend on the transfer-status endpoint. Realized
P&L or other wallet activity can prevent an exact match.
The offline replay still applies milestone resets immediately, as
specified by the historical policy.

## Supervised Gate.io production (V2)

Production requires `CHAN_V2_ENABLE_LIVE=1` and a dedicated, flat USDT futures
account. It resumes the saved funding checkpoint and automatically handles
milestone transfers, but does not restore open orders or positions after a
crash. Chan checks signed Gate ETH_USDT liquidation history at 23:55:30 UTC
only if the last post-close futures balance or live marked equity is below
50 USDT. A post-close balance of 5 USDT or less, or live marked equity falling
to that level, triggers an immediate lookup. On restart, Chan checks only if
the flat balance is below 50 USDT.
An order closure or low balance alone never authorizes a refill.
After a confirmed liquidation, Chan refills exactly the current stage base
no earlier than the next UTC day, and only after all USDT futures orders and
positions are gone, tracked orders are reconciled, the virtual pool can fund it,
and any readable spot balance is sufficient. Chan attempts the refill even if
the spot read fails. Chan cancels pending entries and continues normal exits for
surviving Hedge exposure that matches its tracked quantities. After a definitive
taker fallback rejection or a confirmed partial liquidation, Chan reconciles
the affected leg against Gate. It waits until all remaining lots on that leg
are due, reconciles and cancels outstanding maker exits, then sends a
reduce-only taker order for the actual remaining size. If a submission outcome
is unknown, Chan checks its client order ID before sending another. A positive
residual stays in futures: Chan transfers the full base, not the difference.
Unmatched exposure or an unconfirmed refill keeps new entries blocked and the
heartbeat quiet.
Chan skips entries that cannot meet Gate's minimum size. A definite Gate
size or insufficient-futures-balance rejection skips that slot without
reserving margin or retrying it. An unconfirmed submission is not treated as a
rejection.
See the [EC2 launch and recovery instructions](deploy/aws_ec2_quickstart.md#running-the-static-cell-policy).

## Gate.io testnet (V2)

With `GATE_DEMO_API_KEY` and `GATE_DEMO_API_SECRET` in `.env`, use a dedicated
Gate.io testnet account in standard Hedge mode with no existing ETH_USDT orders
or position:

```powershell
python main.py --static-cell-demo
```

The runner fetches ten days of completed one-minute candles in pages,
maintains independent k1 and k5 state, and then
targets a one-second fill polling interval (REST latency and feature calculation
can extend it). Exchange trade timestamps determine the fill bar. The runner
requests decimal Gate.io contract sizes and tracks fractional fills without
rounding. On each lot's exit deadline
(native k1 t3 or the assigned k5 cross), it cancels remaining maker exits before
sending reduce-only IOC orders for the slot's remaining quantity. If Gate
rejects a post-only take-profit because it would fill immediately, the runner
immediately tries a reduce-only market IOC for that lot. The market fill can
differ from the target price, and any unfilled quantity stays tracked for t3.
Long and short slots can coexist; exits reduce only their own leg. One-Way and
Hedge Split modes are not supported by this runner.

`Config.max_hold_len` caps each slot's lifetime from entry order submission
(180 minutes by default). At expiry, the runner cancels any unfilled entry
and resting exits, reconciles their fills, and sends a reduce-only market
IOC for the confirmed remainder. It checks this deadline on polls even
without a new candle or MACD crossing. The cap requires the runner to be alive.

If managing a tracked slot fails, the runner cancels that slot's remaining
entry and resting exits, reconciles fills, and attempts a reduce-only market
exit for its confirmed open quantity. Other slots and new entries continue.
If an exit submission's outcome is unknown, the runner looks up its client
order ID before sending another close. Watch for `emergency_close_unconfirmed`
and check Gate directly if reconciliation keeps failing. This does not cover
errors outside slot management or recover state after a process restart.

The static-cell runner has no fixed order-count limit. For ETH_USDT, it skips
any new slot that would put the combined entry margin of pending orders and
filled-but-not-closed contracts above 75% of account equity, summing both sides
without netting. Each slot reserves its V2 sleeve allocation against the
lesser of current futures equity and the testnet starting equity; contract
size is rounded to the nearest supported decimal precision for decimal-enabled
contracts (tenths of a contract for ETH_USDT, with ties rounded up). Whole-contract
sizes still round down. Orders whose rounded size is below Gate's minimum are
skipped. A round-up must fit both available collateral and the 75% cap.
Confirmed
cancellations and exit fills free capacity; resting exit orders do not count
as additional exposure. Existing slots are not resized.

State is in memory. If the runner stops or a submission is unconfirmed,
inspect and reconcile the demo account before restarting. It does not take over
pre-existing orders or positions.

The runtime log records confirmed entry submissions, entry fills,
take-profit quotes, t2 cancellations, exit fills (including t3), and balance
after a filled slot closes. Exit returns are gross price returns before fees
and leverage. Missing exchange execution data is logged as unavailable rather
than using the order's limit price as the fill price.
Repeated polling warnings and errors are logged at most once every five
minutes per order and issue. The first occurrence is logged immediately;
polling and recovery retries continue at their usual cadence.
The first `ORDER_NOT_FOUND` while polling an acknowledged entry is retried
on the next poll without cancelling it. If the lookup still fails, the runner
uses its normal slot recovery and requires confirmation before treating the
order as finished. Entry deadlines still apply while the lookup is pending.
`chan/logs/live_finished_orders.jsonl` and `chan/logs/demo_finished_orders.jsonl`
archive one record per finished slot in their respective modes,
including raw entry, entry trades, and terminal exit responses. Unfilled
cancellations are archived without a post-close balance lookup.

The static-cell runner attempts to trim k1 candle and indicator
history every 10,080 completed minutes (weekly), retaining 4,320 bars. On
Linux it also checks available RAM every 30 seconds and attempts an early trim
below 512 MiB, at most once every five minutes. It skips a trim if it would
discard indicators' required recent anchors. The static-cell runner does not
attach a fixed price stop to entry orders; its max-hold safeguard remains in place.

### Update the model without restarting

Before starting Chan, set `CHAN_MODEL_PATH` in `.env` to the trusted V2
bundle. Relative paths are resolved from the directory containing `.env`.
There is no built-in startup model path. If upgrading an installation that
used `chan-runtime.yaml`, copy its active model path into `.env` before
restarting.

Upload the trusted V2 pickle directly to EC2. From Windows PowerShell, replace
the key path, instance address, and local model path:

```powershell
$key = "$HOME\Downloads\chan-ec2.pem"
$server = "ubuntu@YOUR_EC2_PUBLIC_IP"
$model = "C:\path\to\ETH_policy_v2_20261212.pkl"

ssh -i $key $server 'install -d -m 700 "$HOME/chan-models"'
scp -i $key $model "${server}:chan-models/ETH_policy_v2_20261212.pkl"
ssh -i $key $server
```

Use a new versioned filename for each upload; don't overwrite the active bundle.
This keeps model files outside the Git checkout, so no commit or `git pull` is
needed for model updates.

After the upload succeeds, run this on EC2 as the service user (`ubuntu`):

```shell
chan-live-trader update --model-path "$HOME/chan-models/ETH_policy_v2_20261212.pkl"
```

The EC2 setup installs `chan-live-trader`; on an existing deployment you can
also run `/opt/chan/.venv/bin/python /opt/chan/main.py update --model-path …`.
The command acknowledges the request; check the runtime log for
`model_update_activated` or `model_update_failed`.

Chan loads and warms the replacement in the background while the old model
continues trading. The update does not cancel orders or close positions.
Once the replacement is caught up and both Chan and Gate confirm there are
no outstanding orders or positions, Chan briefly pauses new entries to switch
between completed minutes. It updates `CHAN_MODEL_PATH` atomically at activation;
if preparation or persistence fails, the old model remains active. A busy
account may delay activation indefinitely. The runner needs a control socket.

### Operator controls

Use the running service's local control socket without restarting:

```sh
chan-live-trader pause --new-entries
chan-live-trader pause --all
chan-live-trader resume
chan-live-trader pause-heartbeat
chan-live-trader resume-heartbeat
```

`--new-entries` leaves resting orders to follow their normal deadlines. `--all`
also cancels resting entry orders (including the unfilled part of a partial
fill), but does not close positions or cancel their protective exits. Chan
keeps managing fills and exits in both modes. `resume` clears only the operator
trading pause; it does not restore canceled orders, bypass funding safeguards,
or cancel a scheduled stop (`--resume` does that).

Heartbeat controls are independent of trading. `resume-heartbeat` re-enables
normal pings only while the runner is healthy. These operator settings are
in-memory and reset on process restart.

### Manual Gate transfer smoke test

To read production USDT spot and futures balances without sending a transfer
or placing orders, run from the checkout with the configured Gate credentials:

```powershell
python -m scripts.gate_check_balances
```

Run from the checkout. The command previews by default without reading `.env`
or contacting Gate:

```powershell
python -m scripts.gate_transfer_smoke --direction spot-to-futures --amount 1000 --id chan-smoke-in-001
```

Add `--submit` only to send a real transfer using the configured Gate API
credentials. If confirmation is missing, use `--status` with the **same**
amount, direction, and ID, or check Gate's transfer history. If Gate returned
a transaction ID, pass it as `--tx-id` with `--status`. Do not retry
with a new ID. To transfer back, first confirm the inbound transfer, then
use `--direction futures-to-spot` with a different unused ID. Run while Chan
is stopped, before initializing its live funding state: this manual test does
not update the virtual pool checkpoint.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

To run the optional history-trimming test, set `CHAN_TEST_MODEL_PATH` to an
absolute path to a trusted V2 policy and keep the local candle fixture in
`scripts/executor_fixture`. The test does not read the live `.env`.

Gate.io demo tests use `GATE_DEMO_API_KEY` and `GATE_DEMO_API_SECRET`. Write-style demo calls are skipped unless `GATE_DEMO_ENABLE_WRITE_CALLS=1` is set.

## Deployment Notes

Use environment variables or a secrets manager for credentials on AWS. Chan
writes `runtime-YYYY-MM.log` under `chan/logs/`, using UTC timestamps. The first
message of a new UTC month opens a new file without a restart. Older logs
are kept, and `error.log` and the order archives are unchanged. Generated logs
are ignored by Git.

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
tail -F "/opt/chan/chan/logs/runtime-$(date -u +%Y-%m).log"
```

For AWS Console launch, security group, and Windows SSH `.pem` usage notes, see [deploy/aws_ec2_quickstart.md](deploy/aws_ec2_quickstart.md).
