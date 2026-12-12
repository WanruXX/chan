"""Live-only milestone and transfer state machine."""

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from pathlib import Path
from time import time
from typing import Protocol
from uuid import uuid4

from requests import RequestException

from chan.config.runtime import replace_env_file


_KEY = "CHAN_V2_MILESTONE_STATE="
_UTC_DAY = 86400
_CONFIRM_SECONDS = 5


@dataclass(frozen=True)
class Transfer:
    id: str
    to_pool: Decimal
    base: Decimal
    pool: Decimal
    target: Decimal
    spot_before: Decimal | None = None
    tx_id: str | None = None
    with_exposure: bool = False
    futures_before: Decimal | None = None
    confirm_after: float = 0.
    confirmation_failed: bool = False


@dataclass(frozen=True)
class MilestoneState:
    base: Decimal
    pool: Decimal
    target: Decimal
    stage: int = 0
    draining: bool = False
    transfer: Transfer | None = None
    shutdown_reason: str | None = None
    liquidation_at: int | None = None
    last_refilled_at: int | None = None
    milestone_equity: Decimal | None = None
    liquidation_since: int | None = None
    liquidation_order_id: str | None = None
    liquidation_reconcile_required: bool = False

    @classmethod
    def initial(cls, base: Decimal):
        if not base.is_finite() or base <= 0:
            raise ValueError("Initial milestone base must be positive and finite")
        return cls(base, 4 * base, 8 * base)


class MilestoneStore:
    """Keep the live checkpoint separate from the initial settings in local .env."""

    def __init__(self, path: Path):
        self.path = path

    def load(self, initial: MilestoneState) -> MilestoneState:
        rows = [line[len(_KEY):] for line in self.path.read_text(encoding="utf-8").splitlines()
                if line.startswith(_KEY)]
        if not rows:
            return initial
        if len(rows) != 1:
            raise ValueError("Duplicate live milestone checkpoint")
        row = json.loads(rows[0], parse_float=Decimal)
        transfer = row.pop("transfer")
        if transfer is not None:
            spot_before = transfer.get("spot_before")
            futures_before = transfer.get("futures_before", "0")
            if transfer.get("with_exposure") and "confirm_after" not in transfer:
                futures_before = None
            transfer = Transfer(
                transfer["id"], *(Decimal(transfer[k]) for k in ("to_pool", "base", "pool", "target")),
                spot_before=None if spot_before is None else Decimal(spot_before), tx_id=transfer.get("tx_id"),
                with_exposure=transfer.get("with_exposure", False),
                futures_before=None if futures_before is None else Decimal(futures_before),
                confirm_after=float(transfer.get("confirm_after", 0)),
                confirmation_failed=transfer.get("confirmation_failed", False),
            )
        if row.get("milestone_equity") is not None:
            row["milestone_equity"] = Decimal(row["milestone_equity"])
        for key in ("base", "pool", "target"):
            row[key] = Decimal(row[key])
            if not row[key].is_finite() or row[key] < 0 or (row[key] == 0 and key != "pool"):
                raise ValueError("Invalid live milestone balance or target")
        state = MilestoneState(**row, transfer=transfer)
        if transfer is not None and not state.draining:
            raise ValueError("Pending funding transfer without a drain")
        if state.liquidation_at is not None and not state.draining:
            raise ValueError("Pending liquidation refill without a drain")
        if state.milestone_equity is not None and (
            not state.draining or not state.milestone_equity.is_finite() or state.milestone_equity <= 0
        ):
            raise ValueError("Invalid live milestone crossing equity")
        return state

    def save(self, state: MilestoneState) -> None:
        payload = _KEY + json.dumps(asdict(state), default=str, separators=(",", ":"))
        with self.path.open(encoding="utf-8", newline="") as stream:
            text = stream.read()
        lines = text.splitlines(keepends=True)
        indexes = [i for i, line in enumerate(lines) if line.startswith(_KEY)]
        if len(indexes) > 1:
            raise ValueError("Duplicate live milestone checkpoint")
        if indexes:
            i = indexes[0]
            old = lines[i]
            lines[i] = payload + old[len(old.rstrip("\r\n")):]
            text = "".join(lines)
        else:
            newline = "\r\n" if "\r\n" in text else "\n"
            tail = newline if text and not text.endswith(("\r", "\n")) else ""
            text += tail + payload + newline
        replace_env_file(self.path, text)
        if os.name == "posix":
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)


class MilestoneVenue(Protocol):
    def liquidations_since(self, since: int) -> list[tuple[int, str]]:
        ...

    def exposure_matches(self, orders: dict[str, Decimal], positions: dict[str, Decimal]) -> bool:
        ...

    def available_spot(self) -> Decimal:
        """Return confirmed transferable USDT from spot."""
        ...

    def flat_equity(self) -> Decimal | None:
        """Return marked equity only when positions and orders are confirmed absent."""
        ...

    def futures_balance(self) -> Decimal:
        """Return the futures wallet total, excluding unrealized P&L."""
        ...

    def check_transfer(self, transfer: Transfer) -> Decimal:
        """Check venue collateral and return the pre-transfer futures wallet total."""
        ...

    def submit_transfer(self, transfer: Transfer) -> str | None:
        """Submit once and return the venue's transaction ID if supplied."""
        ...


class LiveMilestone:
    def __init__(self, initial: MilestoneState, store: MilestoneStore, venue: MilestoneVenue, logger):
        self.store, self.venue, self.logger = store, venue, logger
        self.state = store.load(initial)
        self._checkpoint_failed = False
        self._next_confirmation_at = 0.

    @property
    def paused(self) -> bool:
        transfer = self.state.transfer
        trading_old_base = transfer is not None and transfer.with_exposure and transfer.confirmation_failed
        return (self.state.shutdown_reason is not None or self._checkpoint_failed
                or (self.state.draining and not trading_old_base))

    @property
    def needs_review(self) -> bool:
        return self.state.draining or self.paused

    @property
    def cancel_entries(self) -> bool:
        return self.state.liquidation_at is not None or self.state.shutdown_reason is not None

    def check_liquidation_refill(self, spot_available: Decimal | None) -> bool:
        """Check confirmed spot availability before attempting the full liquidation refill."""
        if self.state.shutdown_reason is not None:
            return False
        if spot_available is not None and (not spot_available.is_finite() or spot_available < 0):
            raise ValueError("Invalid spot balance for liquidation refill")
        if self.state.pool >= self.state.base and (spot_available is None or spot_available >= self.state.base):
            return True
        self._checkpoint(replace(self.state, shutdown_reason="liquidation_refill_shortfall"))
        self.logger.error("liquidation_refill_shortfall base=%s spot_available=%s virtual_pool=%s; "
                          "no transfer attempted, shutting down when flat",
                          self.state.base, spot_available, self.state.pool)
        return False

    def shutdown_ready(self, *, locally_flat: bool) -> bool:
        if (self.state.shutdown_reason is None or self._checkpoint_failed
                or not locally_flat or self.state.transfer is not None):
            return False
        equity = self.venue.flat_equity()
        return equity is not None and equity.is_finite() and equity >= 0

    def observe_close(self, marked_equity: Decimal) -> None:
        if not marked_equity.is_finite():
            raise ValueError("Invalid marked futures equity for milestone check")
        if self.state.draining or self.paused:
            return
        if marked_equity <= 0:
            self._checkpoint(replace(self.state, shutdown_reason="nonpositive_futures_equity"))
            self.logger.error("Nonpositive futures equity; stop when flat and reconcile in Gate before resuming")
        elif marked_equity + self.state.pool >= self.state.target:
            self._checkpoint(replace(self.state, draining=True, milestone_equity=marked_equity))
            self.logger.info("milestone_hit stage=%s equity=%s pool=%s target=%s",
                             self.state.stage, marked_equity, self.state.pool, self.state.target)

    def observe_liquidation(self, confirmed_at: int, *, order_id: str | None = None,
                            reconcile_required: bool = False) -> None:
        """Persist a confirmed exchange liquidation time in Unix seconds."""
        if confirmed_at <= 0:
            raise ValueError("Invalid liquidation timestamp")
        if self.state.shutdown_reason is not None or (
            self.state.last_refilled_at is not None and confirmed_at <= self.state.last_refilled_at
        ) or confirmed_at == self.state.liquidation_at:
            return
        if self.state.transfer is not None or self.state.liquidation_at is not None:
            raise RuntimeError("Reconcile pending funding before recording another liquidation")
        self._checkpoint(replace(self.state, draining=True, liquidation_at=confirmed_at, milestone_equity=None,
                                 liquidation_order_id=order_id, liquidation_reconcile_required=reconcile_required))
        self.logger.warning("liquidation_refill_pending stage=%s order=%s liquidation_at=%s",
                            self.state.stage, order_id, confirmed_at)

    def start_liquidation_monitor(self, now: int) -> None:
        if self.state.liquidation_since is None:
            self._checkpoint(replace(self.state, liquidation_since=now))

    def check_gate_liquidation(self, *, locally_flat: bool) -> None:
        state = self.state
        since = state.liquidation_since
        if since is None or state.shutdown_reason is not None or state.liquidation_at is not None:
            return
        new = [event for event in self.venue.liquidations_since(since)
               if event[0] >= since and event[1] != state.liquidation_order_id
               and (state.last_refilled_at is None or event[0] > state.last_refilled_at)]
        if not new:
            return
        confirmed_at, order_id = max(new)
        if state.transfer is not None:
            self._checkpoint(replace(state, shutdown_reason="liquidation_requires_operator_review",
                                     liquidation_order_id=order_id))
            self.logger.error("liquidation_requires_operator_review order=%s time=%s; pending transfer",
                              order_id, confirmed_at)
            return
        self.observe_liquidation(confirmed_at, order_id=order_id, reconcile_required=not locally_flat)

    def finish_liquidation_reconciliation(self) -> None:
        if self.state.liquidation_reconcile_required:
            self._checkpoint(replace(self.state, liquidation_reconcile_required=False))

    def _spot_snapshot(self, phase: str) -> Decimal | None:
        try:
            return self.venue.available_spot()
        except (RequestException, ValueError, ArithmeticError, KeyError, TypeError) as exc:
            self.logger.warning("funding_spot_unavailable phase=%s error=%s", phase, exc)
            return None

    def _confirmation(self, transfer: Transfer) -> str | None:
        spot = self._spot_snapshot("confirm")
        futures = self.venue.futures_balance() if transfer.with_exposure else self.venue.flat_equity()
        expected = None if transfer.futures_before is None else transfer.futures_before - transfer.to_pool
        if expected is None or futures != expected:
            if not transfer.confirmation_failed:
                self.logger.error("funding_futures_mismatch id=%s expected=%s actual=%s", transfer.id, expected, futures)
            return None
        if spot is None or transfer.spot_before is None:
            return "futures_only"
        expected_spot = transfer.spot_before + transfer.to_pool
        if spot != expected_spot:
            if not transfer.confirmation_failed:
                self.logger.error("funding_spot_mismatch id=%s expected=%s actual=%s", transfer.id, expected_spot, spot)
            return None
        return "spot_and_futures"

    def _confirmation_failed(self, transfer: Transfer):
        if not transfer.confirmation_failed:
            self._checkpoint(replace(self.state, transfer=replace(transfer, confirmation_failed=True)))
            self.logger.error("funding_unconfirmed id=%s; heartbeat suppressed; %s; do not resend",
                              transfer.id, "trading at original base" if transfer.with_exposure else "entries paused")

    def advance(self, *, locally_flat: bool, now: int | None = None,
                exposure_reconciled: Callable[[], bool] | None = None) -> None:
        if (self._checkpoint_failed or self.state.shutdown_reason is not None or self.state.liquidation_reconcile_required
                or not self.state.draining):
            return
        transfer = self.state.transfer
        liquidation = self.state.liquidation_at
        clock = time() if now is None else now
        with_exposure = liquidation is None and (transfer is None or transfer.with_exposure)
        if with_exposure and transfer is None:
            if exposure_reconciled is None or not exposure_reconciled():
                return
        elif not with_exposure and not locally_flat:
            return
        if transfer is None:
            if liquidation is not None:
                if clock < (liquidation // _UTC_DAY + 1) * _UTC_DAY:
                    return
                equity = self.venue.flat_equity()
                if equity is None:
                    return
                if not equity.is_finite() or equity < 0:
                    raise RuntimeError("Refill requires a confirmed nonnegative flat futures balance")
                spot_before = self._spot_snapshot("before")
                if not self.check_liquidation_refill(spot_before):
                    return
                base = self.state.base
                transfer = Transfer(uuid4().hex, -base, base, self.state.pool - base, self.state.target, spot_before,
                                    futures_before=equity)
            else:
                equity = self.state.milestone_equity
                if equity is None:
                    raise RuntimeError("Legacy milestone has no saved crossing equity; reconcile it before resuming")
                combined = equity + self.state.pool
                base = combined / 5
                pool = combined - base
                delta = equity - base
                spot_before = self._spot_snapshot("before") if delta else None
                transfer = Transfer(uuid4().hex, delta, base, pool, pool + 4 * base, spot_before,
                                    with_exposure=True)
            if transfer.to_pool:
                futures_before = self.venue.check_transfer(transfer)
                transfer = replace(transfer, futures_before=futures_before, confirm_after=clock + _CONFIRM_SECONDS)
            self._checkpoint(replace(self.state, transfer=transfer))
            if transfer.to_pool:
                direction = "futures->spot" if transfer.to_pool > 0 else "spot->futures"
                self.logger.info("funding_transfer_submit id=%s direction=%s amount=%s USDT",
                                 transfer.id, direction, abs(transfer.to_pool))
                tx_id = None
                try:
                    tx_id = self.venue.submit_transfer(transfer)
                finally:
                    completed = time() if now is None else now
                    transfer = replace(transfer, tx_id=tx_id, confirm_after=completed + _CONFIRM_SECONDS)
                    self._checkpoint(replace(self.state, transfer=transfer))
                return
        confirmation = "no_transfer"
        if transfer.to_pool:
            if clock < max(transfer.confirm_after, self._next_confirmation_at):
                return
            self._next_confirmation_at = clock + _CONFIRM_SECONDS
            try:
                confirmation = self._confirmation(transfer)
            except (RequestException, RuntimeError, ValueError, ArithmeticError, KeyError, TypeError):
                self._confirmation_failed(transfer)
                raise
            if confirmation is None:
                self._confirmation_failed(transfer)
                return
        if with_exposure:
            if exposure_reconciled is None or not exposure_reconciled():
                return
        # Ignore delayed records from the depleted account, including other orders in the same event.
        since = self.state.liquidation_since
        if liquidation is not None and since is not None:
            since = int(time()) if now is None else now
        self._checkpoint(MilestoneState(
            transfer.base, transfer.pool, transfer.target,
            stage=self.state.stage + (liquidation is None),
            last_refilled_at=liquidation if liquidation is not None else self.state.last_refilled_at,
            liquidation_since=since,
            liquidation_order_id=self.state.liquidation_order_id,
        ))
        event = "milestone_reset" if liquidation is None else "liquidation_refill"
        self.logger.info("%s_confirmed stage=%s base=%s pool=%s target=%s confirmation=%s",
                         event, self.state.stage, transfer.base, transfer.pool, transfer.target, confirmation)

    def _checkpoint(self, state: MilestoneState) -> None:
        self._checkpoint_failed = True
        self.store.save(state)
        self.state = state
        self._checkpoint_failed = False
