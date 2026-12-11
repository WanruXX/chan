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

V2 Gate execution is disabled pending fixture parity and live order, milestone,
and transfer reconciliation. No orders or transfers are sent by this replay.

The live milestone controller pauses new entries at a milestone, cancels
unfilled entry quantities, and keeps managing fills until both the runner and
the venue confirm there are no remaining orders or positions. It then uses the
actual flat balance to calculate the split, including any gain or loss during
the drain. The controller stores the stage and pending transfer in
`CHAN_V2_MILESTONE_STATE` in the local `.env`, separate from the initial
settings. It does not retry an uncertain transfer; it waits for confirmation
of that exact transfer and the new balance before unpausing.

For a confirmed liquidation, the live refill guard requires the full current
base to be covered by both available spot funds and the virtual pool. On a
confirmed shortfall it records a shutdown reason, allows no partial refill
or new entries, and exits only after reconciliation confirms flatness. The
checkpoint keeps the runner stopped across restarts pending operator review.

This controller has been tested with a fake venue. The V2 CLI remains disabled:
it does not yet wire up Gate liquidation detection, transfers, or live order
recovery after a restart. The offline replay still applies milestone resets immediately, as
specified by the historical policy.

## Static-cell v1 replay

Run from the checkout with the trusted `chan\models\ETH_policy_v1.pkl` and the
Jiushu replay sample in `scripts\executor_sample`:

```powershell
python -m scripts.static_cell_replay
```

For the incremental check, run
`python -m scripts.static_cell_replay --minute-by-minute`. It feeds one
completed candle at a time into the same stateful feature updater as demo mode.
It treats candle touches as fills at bar end; a new exit quote cannot fill on
its entry fill bar. The default replay remains the offline batch reference.

The replay loads `artifact["model"]` directly and reconstructs inputs from
`klines.json`: signals on the original minute axis, local feature pairs,
four-hour macro features, 24-hour volatility, and 24-hour EX surprise history.
Only bounded EX outcomes that mature strictly before a signal contribute to
that signal's surprise context. The fixture pickle provides assertions, not
inference inputs. The replay compares test-window features, BCRCM ranks,
forecasts, t0 plans, fill/cancel/exit events, and fee-net returns.

The supplied sample has 2,880 warmup candles and 10,080 test-window candles.
The training notebook reserves the last 1,440 candles for resolving outcomes
without opening new signals. Warmup starts from a cold EMA state, so the earliest
warmup rows aren't claimed to match the trainer and never place orders.

The order lifecycle uses candle touches and long-MACD histogram crossings.
The fill-bar close determines each slot's maker exit; the first crossing
cancels unfilled entries, and the second closes remaining positions after
checking for maker fills. This is an offline batch check, not a live or
incremental startup test.

### Gate.io demo and production (V1 only)

With `GATE_DEMO_API_KEY` and `GATE_DEMO_API_SECRET` in `.env`, use a dedicated
Gate.io testnet account in standard Hedge mode with no existing ETH_USDT orders
or position:

```powershell
python main.py --static-cell-demo --model chan\models\ETH_policy_v1.pkl
```

For a compatible V1 bundle, use `--static-cell-live --model` with its path,
with `GATE_API_KEY`
and `GATE_API_SECRET`. This uses the fixed production host and requires a
flat ETH_USDT account in standard Hedge mode. Keep the first run supervised
and don't run another trader against the same account and contract. See the
[EC2 setup](deploy/aws_ec2_quickstart.md#running-the-static-cell-policy) for the
service override.

Both modes run the static-cell policy. They fetch 4,320
completed minute candles in pages and then
target a one-second fill polling interval (REST latency and feature calculation
can extend it). Exchange trade timestamps determine the fill bar. The runner
requests full-precision Gate.io contract sizes and tracks fractional fills
without rounding, even for whole-contract entries. At t3 it cancels remaining maker exits before
sending reduce-only IOC orders for the slot's remaining quantity. If Gate
rejects a post-only take-profit because it would fill immediately, the runner
immediately tries a reduce-only market IOC for that lot. The market fill can
differ from the target price, and any unfilled quantity stays tracked for t3.
Long and short slots can coexist; exits reduce only their own leg. One-Way and
Hedge Split modes are not supported by this runner.

`Config.max_hold_len` caps each slot's lifetime from entry order submission
(300 minutes by default). At expiry, the runner cancels any unfilled entry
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
filled-but-not-closed contracts above 70% of account equity, summing both sides
without netting. Margin is based on
the rounded entry price, contract quantity, and leverage. Confirmed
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

After the three-day warmup, the static-cell runner attempts to trim candle and indicator
history every 10,080 completed minutes (weekly), retaining 4,320 bars. On
Linux it also checks available RAM every 30 seconds and attempts an early trim
below 512 MiB, at most once every five minutes. It skips a trim if it would
discard indicators' required recent anchors. The static-cell runner does not
attach a fixed price stop to entry orders; its max-hold safeguard remains in place.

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
