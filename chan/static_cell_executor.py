"""Static-cell order lifecycle, independent of candle and order transport."""

from dataclasses import dataclass
from math import isfinite
from typing import Protocol

import torch


class StaticCellModel(Protocol):
    def policy_update_t1(self, plan: dict[str, torch.Tensor], t1_close: torch.Tensor,
                         filled: torch.Tensor) -> dict[str, torch.Tensor]: ...


@dataclass
class StaticCellSlot:
    origin: int
    index: int
    is_long: bool
    cell_type: int
    entry_price: float
    margin: float
    entry_id: int = -1
    cancel_id: int = -1
    exit_id: int = -1
    t1_close: float = float("nan")
    exit_quote: float | None = None
    realized_exit_price: float = float("nan")
    status: str = "entry_pending"


@dataclass
class _Signal:
    plan: dict[str, torch.Tensor]
    slots: dict[int, StaticCellSlot]
    crosses: int = 0


class StaticCellExecutor:
    """Track independent slots. Reconcile fills before advancing each completed bar.

    This models full-slot fills; consuming partial fills and confirming exchange
    cancels or market-close fills are responsibilities of a live adapter.
    """

    def __init__(self, model: StaticCellModel):
        self.model = model
        self._active: dict[int, _Signal] = {}
        self._last_bar: int | None = None

    @property
    def active_slots(self) -> tuple[StaticCellSlot, ...]:
        return tuple(slot for signal in self._active.values() for slot in signal.slots.values()
                     if slot.status in {"entry_pending", "awaiting_fill_close", "exit_pending"})

    def enter(self, origin: int, plan: dict[str, torch.Tensor]) -> tuple[StaticCellSlot, ...]:
        """Register a single-signal plan after processing its t0 bar."""
        if origin != self._last_bar or origin in self._active:
            raise ValueError("Expected one entry plan on the latest completed bar")
        active = plan["active"]
        if active.shape != (1, 4) or active.dtype != torch.bool:
            raise ValueError("Expected a boolean [1,4] active-slot mask")
        slots = {}
        for index in active[0].nonzero(as_tuple=True)[0].tolist():
            price, margin = (float(plan[name][0, index]) for name in ("entry_price", "margin"))
            if not (isfinite(price) and price > 0 and 0 < margin <= 1):
                raise ValueError("An active slot needs a positive limit price and equity fraction")
            slots[index] = StaticCellSlot(origin, index, bool(plan["is_long"][0]),
                                         int(plan["cell_type"][0, index]), price, margin)
        if int(plan["order_num"][0]) != len(slots):
            raise ValueError("Policy order count does not match the active slots")
        self._active[origin] = _Signal(plan, slots)
        return tuple(slots.values())

    def record_entry_fill(self, origin: int, index: int, bar: int) -> None:
        """Accept a fill between candle updates, without using the forming candle close."""
        slot = self._active[origin].slots[index]
        if slot.entry_id == bar:
            return
        if slot.status != "entry_pending" or self._last_bar is None or bar != self._last_bar + 1:
            raise ValueError("Entry fill must be for a pending slot on the next bar")
        slot.entry_id = bar
        slot.status = "awaiting_fill_close"

    def record_maker_fill(self, origin: int, index: int, bar: int, price: float) -> None:
        slot = self._active[origin].slots[index]
        if slot.status == "maker_filled" and slot.exit_id == bar and slot.realized_exit_price == price:
            return
        if (slot.status != "exit_pending" or slot.exit_quote is None or bar <= slot.entry_id
                or self._last_bar is None or bar != self._last_bar + 1
                or not isfinite(price) or price <= 0):
            raise ValueError("Maker fill must be for a resting exit after its fill bar")
        self._close(slot, bar, price, "maker_filled")

    @torch.inference_mode()
    def on_bar(self, bar: int, close: float, *, crossed: bool) -> tuple[StaticCellSlot, ...]:
        """Consume a completed bar and return slots whose state or exit quote changed."""
        if self._last_bar is not None and bar != self._last_bar + 1:
            raise ValueError("Completed bars must arrive in consecutive native-ID order")
        if not isfinite(close) or close <= 0:
            raise ValueError("Completed bar requires a positive finite close")
        changed = []
        for origin, signal in tuple(self._active.items()):
            filled = torch.zeros_like(signal.plan["active"])
            for slot in signal.slots.values():
                if slot.status == "awaiting_fill_close":
                    filled[0, slot.index] = True
            if bool(filled.any()):
                closes = torch.full_like(filled, torch.nan, dtype=signal.plan["t0_close"].dtype)
                closes[filled] = close
                update = self.model.policy_update_t1(signal.plan, closes, filled)
                for slot in signal.slots.values():
                    if not bool(filled[0, slot.index]):
                        continue
                    slot.t1_close = close
                    if bool(update["post_exit"][0, slot.index]):
                        quote = float(update["exit_price"][0, slot.index])
                        if not isfinite(quote) or quote <= 0:
                            raise ValueError("A posted exit needs a positive finite limit price")
                        slot.exit_quote = quote
                    slot.status = "exit_pending"
                    changed.append(slot)
            if crossed:
                signal.crosses += 1
                for slot in signal.slots.values():
                    if signal.crosses == 1 and slot.status == "entry_pending":
                        slot.cancel_id = bar
                        slot.status = "cancelled"
                        changed.append(slot)
                    elif signal.crosses == 2 and slot.status == "exit_pending":
                        status = "maker_missed" if slot.exit_quote is not None else "no_post"
                        self._close(slot, bar, close, status)
                        changed.append(slot)
            if all(slot.status not in {"entry_pending", "awaiting_fill_close", "exit_pending"}
                   for slot in signal.slots.values()):
                del self._active[origin]
        self._last_bar = bar
        return tuple(changed)

    @staticmethod
    def _close(slot: StaticCellSlot, bar: int, price: float, status: str) -> None:
        slot.exit_id = bar
        slot.realized_exit_price = price
        slot.status = status
