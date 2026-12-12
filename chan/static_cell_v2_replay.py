"""Offline V2 order lifecycle and signed funding ledger. No exchange I/O."""

from dataclasses import dataclass
from math import isfinite

import torch

from chan.static_cell_v2_stream import V2Bar
from common.data_config import KCol
from policy.policy_v2 import ProductionStaticCellV2


# Both-tuned current-equity schedule, indexed by native depth and planner A-band index.
_A = {
    (0, 0): (.5, 35.), (0, 1): (40., 4.), (1, 0): (34.5, .5),
    (2, 0): (.5, 40.), (3, 0): (.5, 35.5), (4, 0): (.5, 20.7),
    (5, 0): (.5, 40.), (6, 0): (37.5, 37.), (8, 0): (39., 35.5),
    (10, 0): (18.5, 39.5), (11, 0): (16., 40.),
}
_B = {2: (40., 40.), 4: (40., 40.), 5: (40., 37.), 6: (40., .5),
      7: (40., .5), 8: (40., 40.), 9: (40., .5), 10: (40., 40.), 11: (7.5, 40.)}
_DAY_SECONDS = 86400
_FUNDING_CLOSE = _DAY_SECONDS - 60
_LEVERAGE = 50
_MAKER = .0002
_TAKER = .0005


def margin_coefficient(plan, index):
    side = 0 if bool(plan["is_long"][0]) else 1
    depth, band = (int(plan[key][0, index]) for key in ("in_depth", "a_band"))
    a, b = (float(plan[key][0, index]) for key in ("a_margin_weight", "b_margin_weight"))
    return ((a * _A[depth, band][side] if a else 0.) + (b * _B[depth][side] if b else 0.)) / 100


@dataclass
class V2Slot:
    origin: int
    index: int
    plan: dict
    margin: float
    quantity: float
    entry: float
    is_long: bool
    cycle: int | None
    cycle_closed: bool = False
    crossed: int = 0
    fill: int | None = None
    exit_quote: float | None = None
    overlay: bool = False
    exit: int | None = None
    exit_price: float | None = None
    status: str = "pending"

    def pnl(self, price):
        return (price - self.entry) * self.quantity * (1 if self.is_long else -1)

    def net_pnl(self, price, exit_fee=0.):
        return self.pnl(price) - self.quantity * (self.entry * _MAKER + price * exit_fee)


class StaticCellV2Replay:
    def __init__(self, model: ProductionStaticCellV2, base: float):
        if not isfinite(base) or base <= 0:
            raise ValueError("V2 starting equity must be positive and finite")
        self.model = model
        self.base = self.cash = self.equity = base
        self.pool = self.minimum_pool = 4 * base
        self.target = 8 * base
        self.active: list[V2Slot] = []
        self.slots: list[V2Slot] = []
        self.milestones: list[tuple[int, float, float]] = []
        self.refills: list[tuple[int, float]] = []
        self.liquidations: list[int] = []
        self.refill_at: int | None = None
        self.rejected = 0
        self.budget_rejections: list[tuple[int, tuple[int, int]]] = []

    def _close(self, slot, now, price, reason, fee):
        self.cash += slot.pnl(price) - price * slot.quantity * fee
        slot.exit, slot.exit_price, slot.status = now, price, reason

    def _book_fill(self, slot, now):
        self.cash -= slot.entry * slot.quantity * _MAKER
        slot.fill, slot.status = now, "open"

    def _fill(self, slot, bar, close, now):
        self._book_fill(slot, now)
        filled = torch.zeros_like(slot.plan["active"])
        filled[0, slot.index] = True
        on_time = slot.cycle is not None and not slot.cycle_closed
        update = self.model.policy_update_t1(
            slot.plan, torch.full(filled.shape, close, dtype=torch.float64), filled,
            k5_overlay_on_time=filled if on_time else torch.zeros_like(filled),
        )
        slot.overlay = bool(update["use_k5_t2"][0, slot.index])
        if slot.overlay and slot.cycle == bar.closed_k5_cycle:
            return
        if bool(update["post_exit"][0, slot.index]):
            slot.exit_quote = float(update["exit_price"][0, slot.index])

    def _advance(self, bar, low, high, close):
        now = bar.close_time
        for slot in self.active:
            if bar.k1_cross:
                slot.crossed += 1
            if slot.fill is None:
                if low <= slot.entry if slot.is_long else high >= slot.entry:
                    self._fill(slot, bar, close, now)
                elif slot.crossed:
                    slot.status, slot.exit = "expired", now
                elif slot.cycle is not None and slot.cycle == bar.closed_k5_cycle:
                    slot.cycle_closed = True
            elif slot.exit_quote is not None and (
                high >= slot.exit_quote if slot.is_long else low <= slot.exit_quote
            ):
                self._close(slot, now, slot.exit_quote, "maker", _MAKER)
            if slot.status == "open" and (
                slot.cycle == bar.closed_k5_cycle if slot.overlay else slot.crossed >= 2
            ):
                self._close(slot, now, close, "fallback", _TAKER)
        self.active = [slot for slot in self.active if slot.status in {"pending", "open"}]

    def _admit(self, native_id, plan):
        window = plan["long_window"][0]
        for index in plan["active"][0].nonzero().flatten().tolist():
            self._post(native_id, index, plan, margin_coefficient(plan, index),
                       float(plan["entry_price"][0, index]), bool(plan["is_long"][0]),
                       window.cycle if window else None)

    def _post(self, native_id, index, plan, coefficient, entry, is_long, cycle):
        margin = min(self.base, self.equity) * coefficient
        if sum(slot.margin for slot in self.active) + margin > .75 * self.equity + 1e-12:
            self.rejected += 1
            self.budget_rejections.append((native_id, (native_id, index)))
            return
        slot = V2Slot(native_id, index, plan, margin, _LEVERAGE * margin / entry, entry, is_long, cycle)
        self.active.append(slot)
        self.slots.append(slot)

    def on_bar(self, native_id: int, candle: torch.Tensor, bar: V2Bar, plan=None):
        low, high, close = (float(candle[col]) for col in (KCol.LOW, KCol.HIGH, KCol.CLOSE))
        now = bar.close_time
        if self.refill_at is None:
            self._advance(bar, low, high, close)
        self._settle_bar(now, close, lambda: self._admit(native_id, plan) if plan is not None else None)

    def _settle_bar(self, now, close, post):
        if self.refill_at is None:
            opened = [slot for slot in self.active if slot.fill is not None]
            self.equity = self.cash + sum(slot.pnl(close) for slot in opened)
            gross = sum(slot.quantity for slot in opened) * close
            if gross and self.equity <= .005 * gross:
                for slot in self.active:
                    slot.exit, slot.status = now, "liquidated" if slot.fill is not None else "cancelled"
                    if slot.fill is not None:
                        slot.exit_price = close
                self.active.clear()
                self.cash = self.equity = 0.
                self.liquidations.append(now)
                self.refill_at = now // _DAY_SECONDS * _DAY_SECONDS + _FUNDING_CLOSE
            elif self.equity > 0:
                post()
        if self.refill_at is not None:
            if now == self.refill_at:
                self.pool -= self.base
                self.minimum_pool = min(self.minimum_pool, self.pool)
                self.cash = self.equity = self.base
                self.refills.append((now, self.base))
                self.refill_at = None
        elif self.equity + self.pool >= self.target:
            combined = self.equity + self.pool
            self.base = combined / 5
            self.cash += self.base - self.equity
            self.equity = self.base
            self.pool = combined - self.base
            self.minimum_pool = min(self.minimum_pool, self.pool)
            self.target = self.pool + 4 * self.base
            self.milestones.append((now, combined, self.target))
