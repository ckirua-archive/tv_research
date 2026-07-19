"""Columnar bar storage — contiguous numpy arrays."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Bars:
    """OHLCV bars as aligned float64/int64 arrays."""

    open_time_ms: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    taker_buy_volume: np.ndarray

    @property
    def n(self) -> int:
        return int(self.open.shape[0])

    @classmethod
    def empty(cls) -> Bars:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        return cls(empty_i, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f)

    def slice(self, start: int, stop: int) -> Bars:
        return Bars(
            self.open_time_ms[start:stop],
            self.open[start:stop],
            self.high[start:stop],
            self.low[start:stop],
            self.close[start:stop],
            self.volume[start:stop],
            self.taker_buy_volume[start:stop],
        )

    def split(self, eval_fraction: float) -> tuple[Bars, Bars]:
        if self.n == 0:
            return self, self
        split_idx = max(int(self.n * (1.0 - eval_fraction)), 1)
        return self.slice(0, split_idx), self.slice(split_idx, self.n)
