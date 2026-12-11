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

### Gate.io demo and production

With `GATE_DEMO_API_KEY` and `GATE_DEMO_API_SECRET` in `.env`, use a dedicated
Gate.io testnet account in standard Hedge mode with no existing ETH_USDT orders
or position:

```powershell
python main.py --static-cell-demo
```

For real funds, use `python main.py` with `CHAN_GATE_ENV=live` (the default)
or explicitly use `python main.py --static-cell-live`, with `GATE_API_KEY`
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
discard indicators' required recent anchors. The legacy executor's separate
1,440-bar refresh setting is unchanged.

## Legacy Decision Model

This executor remains available for legacy offline tools, not via `main.py`.

The executor now evaluates only `t3_t1` transitions. Inject a callable model as the
second argument to `TradingExecutor`; the provisional input is a single row with
T1 local features (53), previous T3 local features (53), T1 four-hour macro means
flattened in feature-major, same-side/opposite-side order (14), and `is_long` (1).
The callable returns one `action_index`. This 121-value raw input contract is
provisional; feature selection and encoding can be adapted when the model is ready.

The executor snapshots `model.tp_rate_grid` and its length `tp_num_thresholds`.
Action `0` means no entry; actions `1` through `tp_num_thresholds` select
`tp_rate_grid[action_index - 1]`. Indices outside that range are rejected.
Positive actions request long entries for bottom T1 points and short entries for
top T1 points, subject to the configured position-slot limit.

`Config.gate_max_open_positions` defaults to 7 simultaneous tracked orders/positions,
including pending maker entries. This limit is configured only in Chan and is not
loaded from the model pickle.

Entries use the latest consumed candle close as their limit price and sizing basis.
Gate orders are post-only (`tif="poc"`), with the configured balance fraction and
leverage; a price that would cross the book can be rejected rather than filled as
a taker. TP is entry price times `(1 + selected_rate)` for longs or
`(1 - selected_rate)` for shorts. Pending orders count toward the slot limit;
unfilled terminal orders release their slots and canceled partial fills retain only
their filled quantity. Offline simulation assumes immediate fills at the requested
price and charges maker entry fees, without modeling queue priority or rejection.

Bounded-loss exits match training's next long-MACD histogram zero crossing: a
strict negative-to-positive or positive-to-negative sign change. Touching zero
alone is not a crossing. After consuming fresh klines, the executor reconciles
exchange TP/SL closures first, then market-closes every remaining confirmed fill
on a crossing, even without a T1 entry signal. Partial maker fills have their
unfilled remainder canceled before the confirmed quantity is market-closed.
Failed exits remain marked for retry after subsequent kline updates. Crossings
within a newly appended batch are detected, not only at its final candle.

Runtime order checks, cancellation deadlines, exits, and entries happen only
after a successful kline query/update. Loops outside the configured kline-query
window do not execute trading actions. Exit reconciliation precedes entry inference.

After 60 seconds from submission, any open maker remainder is canceled. Confirmed
unfilled cancellations release the slot; fills racing cancellation are retained.
Filled positions still tracked at `max_hold_len * 60` seconds from submission
are closed with reduce-only IOC market orders as takers. Deadline checks bypass
the normal polling schedule and run after the next kline query/update. Failed queries,
cancellations, or closes keep the slot for retry; partially filled market closes
retain only the remaining quantity. These deadlines require the runner to be active.

The legacy offline runners load the configured model
before constructing feature indicators. Legacy probability thresholds, grouped entry rules,
Legacy passive strategy stops have been removed. Holding-time exits now
use the exported training horizon.
Account updates, exchange order checks, and emergency closing after sync loss remain.
Legacy encoders, UEIM models, and their artifact-comparison script have been removed.

Runtime features contain only the current/previous local rows, FX points, and T1
macro context. Previous-label-known calculations, passive-stop training targets,
synthetic-candle insertion/reconciliation, and unused legacy enums/helpers have
been removed from Chan. Jiushu remains the canonical training feature definition.

Order handling separates lifecycle orchestration, per-position reconciliation,
and market-close retry handling. Display status is derived from tracked positions,
not maintained as a second copy of position state.

### Pickle Export

Set `Config.model_pickle_path` to your exported pickle. The default is
`chan/models/checkpoints/decision_model.pkl`, relative to the working directory.
The file must contain this mapping:

```python
artifact = {
	"model": final_inference_model,
	"feature_config": {
		"macd_s_param": (8, 17, 9),
		"macd_l_param": (24, 50, 27),
		"macd_q_param": (72, 150, 81),
		"boll_l_param": (20, 2.0),
		"max_lookup_len": 1440,
		"stop_loss_rate": 0.0139,
		"position_fraction": 0.1,
		"maker_fee_rate": 0.0002,
		"taker_fee_rate": 0.0005,
		"max_hold_len": 120,
		"leverage": 50,
	},
}
```

`model` must be the complete `torch.nn.Module`, including encoders and TP/BL grids.
Its `tp_rate_grid` must be a nonempty one-dimensional tensor of finite fractional
rates strictly between zero and one, in action-index order.
Chan moves it to CPU and calls `eval()`. All eleven exported settings are required,
validated, and applied to `Config` before indicator construction. Exchange connection
settings are not taken from the pickle. Macro history remains a fixed four-hour window.
Export the actual training values, not necessarily the example defaults above.

`position_fraction` maps to `gate_entry_balance_fraction` and must be greater than
zero and at most one. `maker_fee_rate` and `taker_fee_rate` map to their `gate_`
settings and must be fractional rates at least zero and less than one.
`leverage` is a positive integer and maps to `gate_leverage`.
`max_hold_len` is a positive integer one-minute candle count and enables the
holding-time market exit, measured from order submission rather than fill time.

`stop_loss_rate` is a fractional price distance, strictly between zero and one.
Each Gate opening order attaches a hard stop at its requested limit price times
`(1 - stop_loss_rate)` for longs or `(1 + stop_loss_rate)` for shorts, independently
of any stop price on the decision. TP and SL are based on the requested price,
not recalculated from the eventual fill. Offline simulation uses the same price.

Custom model classes must live in importable modules available in Chan's environment,
not only in notebook `__main__`. There is no custom class remapping or old artifact
schema support. Only load trusted pickle files: unpickling can execute arbitrary code.
The final forward API is still provisional; this loader does not validate it.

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

The runner logs readiness in `chan/logs/runtime.log`. Press `Ctrl+C` to stop;
stopping does not cancel open orders or close positions.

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
