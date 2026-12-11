"""Live-only milestone drain and transfer state machine."""

import json
import os
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol
from uuid import uuid4


_KEY = "CHAN_V2_MILESTONE_STATE="


@dataclass(frozen=True)
class Transfer:
    id: str
    to_pool: Decimal
    base: Decimal
    pool: Decimal
    target: Decimal


@dataclass(frozen=True)
class MilestoneState:
    base: Decimal
    pool: Decimal
    target: Decimal
    stage: int = 0
    draining: bool = False
    transfer: Transfer | None = None
    shutdown_reason: str | None = None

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
            transfer = Transfer(transfer["id"], *(Decimal(transfer[k]) for k in ("to_pool", "base", "pool", "target")))
        for key in ("base", "pool", "target"):
            row[key] = Decimal(row[key])
            if not row[key].is_finite() or row[key] < 0 or (row[key] == 0 and key != "pool"):
                raise ValueError("Invalid live milestone balance or target")
        state = MilestoneState(**row, transfer=transfer)
        if transfer is not None and not state.draining:
            raise ValueError("Pending milestone transfer without a drain")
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
        temp = None
        try:
            with NamedTemporaryFile("w", dir=self.path.parent, encoding="utf-8", newline="",
                                    delete=False) as stream:
                temp = Path(stream.name)
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self.path)
            if os.name == "posix":
                directory = os.open(self.path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


class MilestoneVenue(Protocol):
    def flat_equity(self) -> Decimal | None:
        """Return marked equity only when positions and orders are confirmed absent."""
        ...

    def submit_transfer(self, transfer: Transfer) -> None:
        """Submit the exact signed amount once, or raise without assuming success."""
        ...

    def transfer_confirmed(self, transfer: Transfer) -> bool:
        """Verify the exact event, direction and amount, not merely a balance change."""
        ...


class LiveMilestone:
    def __init__(self, initial: MilestoneState, store: MilestoneStore, venue: MilestoneVenue, logger):
        self.store, self.venue, self.logger = store, venue, logger
        self.state = store.load(initial)
        self._checkpoint_failed = False

    @property
    def paused(self) -> bool:
        return self.state.draining or self.state.shutdown_reason is not None or self._checkpoint_failed

    def check_liquidation_refill(self, spot_available: Decimal) -> bool:
        """Check confirmed spot availability before attempting the full liquidation refill."""
        if self.state.shutdown_reason is not None:
            return False
        if not spot_available.is_finite() or spot_available < 0:
            raise ValueError("Invalid spot balance for liquidation refill")
        if min(spot_available, self.state.pool) >= self.state.base:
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
        if not self.paused and marked_equity + self.state.pool >= self.state.target:
            self._checkpoint(replace(self.state, draining=True))
            self.logger.info("milestone_drain_started stage=%s", self.state.stage)

    def advance(self, *, locally_flat: bool) -> None:
        if (self._checkpoint_failed or self.state.shutdown_reason is not None
                or not self.state.draining or not locally_flat):
            return
        transfer = self.state.transfer
        if transfer is None:
            equity = self.venue.flat_equity()
            if equity is None:
                return
            if not equity.is_finite() or equity <= 0:
                raise RuntimeError("Cannot reset milestone without positive confirmed futures equity")
            combined = equity + self.state.pool
            base = combined / 5
            pool = combined - base
            transfer = Transfer(uuid4().hex, equity - base, base, pool, pool + 4 * base)
            self._checkpoint(replace(self.state, transfer=transfer))
            if transfer.to_pool:
                self.venue.submit_transfer(transfer)
        if transfer.to_pool and not self.venue.transfer_confirmed(transfer):
            return
        if self.venue.flat_equity() != transfer.base:
            raise RuntimeError("Confirmed milestone transfer does not match the flat futures reset balance")
        self._checkpoint(MilestoneState(transfer.base, transfer.pool, transfer.target, stage=self.state.stage + 1))
        self.logger.info("milestone_reset_confirmed stage=%s base=%s pool=%s target=%s",
                         self.state.stage, transfer.base, transfer.pool, transfer.target)

    def _checkpoint(self, state: MilestoneState) -> None:
        self._checkpoint_failed = True
        self.store.save(state)
        self.state = state
        self._checkpoint_failed = False
