"""Causal k1 and k5 inputs for the V2 policy."""

from dataclasses import dataclass

import torch

from chan.config.settings import Config
from chan.static_cell_candles import DAY, TIMESTAMP_ORIGIN
from chan.static_cell_stream import SignalInputs, StaticCellStream
from common.data_config import KCol
from data.kline_preprocessing import resample_klines
from policy.policy_v2 import K5AWindow, K5PostingState, ProductionK5Context, ProductionStaticCellV2, k5_posting_state


@dataclass
class _Candidate:
    origin: int
    plan: dict[str, torch.Tensor]
    a_touch: torch.Tensor
    b_seen: torch.Tensor


@dataclass(frozen=True)
class V2Bar:
    close_time: int
    k1_cross: bool
    k1_signal: SignalInputs | None
    closed_k5_cycle: int | None
    k5_cross: bool
    k5_signal: SignalInputs | None
    k5_plan: dict[str, torch.Tensor] | None
    posting: K5PostingState


class _K5State:
    def __init__(self, model: ProductionK5Context):
        self.model = model
        self.cycle: int | None = None
        self.origins: list[int] = []
        self.candidates: list[_Candidate] = []
        self.b_touches: list[tuple[int, int, int]] = []
        self.missing = False

    def advance(self, now, minute, five, cross, signal, *, history_available):
        closed_cycle = self.cycle if cross else None
        if cross:
            self.cycle = now
            self.origins.clear()
            self.candidates.clear()
            self.b_touches.clear()
            self.missing = False
        for record in self.candidates:
            plan = record.plan
            long = bool(plan["is_long"][0])
            levels = plan["entry_price"]
            side = KCol.LOW if long else KCol.HIGH
            hit = minute[side] <= levels if long else minute[side] >= levels
            scores = plan["a_score"]
            record.a_touch[(record.a_touch < 0) & hit & scores.isfinite()] = now
            if five is not None:
                hit = five[side] <= levels if long else five[side] >= levels
                touched = ~record.b_seen & hit & plan["eligible"]
                if bool(touched.any()):
                    record.b_seen |= touched
                    positive = self.model.gate.stage2_b_at_touch(
                        plan, five[KCol.CLOSE].expand_as(levels), touched,
                    )
                    self.b_touches.extend((record.origin, self.model.gate.depths[j], now)
                                          for j in positive[0].nonzero().flatten().tolist())
        new_plan = None
        if signal is not None:
            self.origins.append(now)
            if not signal.ready or not bool(signal.features["risk_daily_volatility_available"][0]):
                self.missing = True
            else:
                if five is None:
                    raise ValueError("A k5 origin requires a completed five-minute candle")
                inputs = signal.model_inputs()
                new_plan = self.model.candidates(
                    self.model(**inputs), t0_close=five[KCol.CLOSE].reshape(1), is_long=inputs["is_long"],
                )
                self.candidates.append(_Candidate(now, new_plan,
                                                  torch.full_like(new_plan["a_rank"], -1),
                                                  torch.zeros_like(new_plan["eligible"])))
        windows = tuple(
            K5AWindow(record.origin, self.cycle, self.model.gate.depths[j],
                      int(record.plan["a_rank"][0, j]) // 5 * 5, float(record.plan["a_score"][0, j]),
                      bool(record.plan["is_long"][0]),
                      int(record.a_touch[0, j]) if record.a_touch[0, j] >= 0 else None)
            for record in self.candidates
            for j in record.plan["a_score"][0].isfinite().nonzero().flatten().tolist()
        ) if self.cycle is not None else ()
        covered = self.cycle is not None and history_available and not self.missing
        return closed_cycle, new_plan, k5_posting_state(
            now=now, covered=covered, has_origin=bool(self.origins),
            a_windows=windows, has_b=bool(self.b_touches),
        )


class StaticCellV2Stream:
    def __init__(self, model: ProductionStaticCellV2, cfg: Config, *, timestamp_origin=TIMESTAMP_ORIGIN):
        if timestamp_origin % 300:
            raise ValueError("V2 requires a UTC five-minute-aligned native origin")
        self.timestamp_origin = timestamp_origin
        self.k1 = StaticCellStream(model.k1, cfg)
        self.k5 = StaticCellStream(model.k5, cfg)
        self.state = _K5State(model.k5)
        self._minutes: list[torch.Tensor] = []
        self._five_count = 0

    def seed_k5(self, native_id: int, candle: torch.Tensor) -> None:
        if self.k1.last_id is not None:
            raise ValueError("Seed native k5 history before appending k1 candles")
        self.k5.append(native_id, candle)
        self._five_count += 1

    @torch.inference_mode()
    def append(self, native_id: int, candle: torch.Tensor, *, detect_k1=True) -> V2Bar:
        k1_cross, k1_signal = self.k1.append(native_id, candle, detect=detect_k1)
        close_time = self.timestamp_origin + 60 * (native_id + 1)
        self._minutes.append(candle)
        five, k5_cross, k5_signal = None, False, None
        if (native_id + 1) % 5 == 0:
            if len(self._minutes) == 5:
                five = resample_klines(torch.stack(self._minutes), 5)[0]
                k5_cross, k5_signal = self.k5.append(native_id // 5, five)
                self._five_count += 1
            self._minutes.clear()
        cycle, plan, posting = self.state.advance(
            close_time, candle, five, k5_cross, k5_signal, history_available=self._five_count >= DAY + 2,
        )
        return V2Bar(close_time, k1_cross, k1_signal, cycle, k5_cross, k5_signal, plan, posting)
