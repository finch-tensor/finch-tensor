from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any, Literal

import numpy as np

from finch.algebra import AbstractFillFType, FinchOperator
from finch.finch_logic import Field, StatsFactory

from .numeric_stats import NumericStats
from .tensor_stats import BaseTensorStats, BaseTensorStatsFactory

HybridMode = Literal["arithmetic", "geometric"]


class HybridStatsFactory(
    BaseTensorStatsFactory["HybridStats"], StatsFactory["HybridStats"]
):
    """
    Keeps the statistics of several factories side by side and weights their
    estimates. With ``mode="arithmetic"`` an estimate is the weighted sum of the
    parts' estimates, so a cost which sums estimates is the weighted sum of the
    parts' costs: a small weight on a second statistic breaks the ties of the
    first, as an expected size breaks those of a worst-case bound. With
    ``mode="geometric"`` it is their weighted product, a blend in log space.
    """

    def __init__(
        self,
        parts: Sequence[tuple[StatsFactory[Any], float]],
        mode: HybridMode = "arithmetic",
    ):
        super().__init__(HybridStats)
        if not parts:
            raise ValueError("HybridStatsFactory needs at least one part")
        if mode not in ("arithmetic", "geometric"):
            raise ValueError(f"unknown mode {mode!r}")
        self.factories = tuple(factory for factory, _ in parts)
        self.weights = tuple(float(weight) for _, weight in parts)
        self.mode: HybridMode = mode

    def _wrap(self, parts: Sequence[Any]) -> HybridStats:
        # Every part describes the same tensor, so the first gives the base.
        return HybridStats(parts[0], tuple(parts), self.weights, self.mode)

    def __call__(self, tensor: Any, fields: tuple[Field, ...]) -> HybridStats:
        return self._wrap([factory(tensor, fields) for factory in self.factories])

    def copy(self, stat: HybridStats) -> HybridStats:
        return self._wrap(
            [
                factory.copy(part)
                for factory, part in zip(self.factories, stat.parts, strict=True)
            ]
        )

    def support(self, stat: HybridStats) -> HybridStats:
        return self._wrap(
            [
                factory.support(part)
                for factory, part in zip(self.factories, stat.parts, strict=True)
            ]
        )

    def mapjoin(self, op: FinchOperator, *args: HybridStats) -> HybridStats:
        return self._wrap(
            [
                factory.mapjoin(op, *(arg.parts[i] for arg in args))
                for i, factory in enumerate(self.factories)
            ]
        )

    def aggregate(
        self,
        op: FinchOperator,
        init: Any | None,
        reduce_indices: tuple[Field, ...],
        stats: HybridStats,
    ) -> HybridStats:
        return self._wrap(
            [
                factory.aggregate(op, init, reduce_indices, part)
                for factory, part in zip(self.factories, stats.parts, strict=True)
            ]
        )

    def relabel(
        self, stats: HybridStats, relabel_indices: tuple[Field, ...]
    ) -> HybridStats:
        return self._wrap(
            [
                factory.relabel(part, relabel_indices)
                for factory, part in zip(self.factories, stats.parts, strict=True)
            ]
        )

    def reorder(
        self, stats: HybridStats, reorder_indices: tuple[Field, ...]
    ) -> HybridStats:
        return self._wrap(
            [
                factory.reorder(part, reorder_indices)
                for factory, part in zip(self.factories, stats.parts, strict=True)
            ]
        )


class HybridStats(NumericStats):
    def __init__(
        self,
        base: BaseTensorStats,
        parts: tuple[Any, ...],
        weights: tuple[float, ...],
        mode: HybridMode,
    ):
        super().__init__(base)
        self.parts = parts
        self.weights = weights
        self.mode = mode

    def copy(self) -> HybridStats:
        new = super().copy()
        new.parts = tuple(part.copy() for part in self.parts)
        return new

    @property
    def fill_type(self) -> AbstractFillFType:
        return self._fill_type

    @fill_type.setter
    def fill_type(self, value: AbstractFillFType):
        # The parts read their own fills, so they change with this one.
        self._fill_type = value
        for part in self.parts:
            part.fill_type = value

    def estimate_non_fill_values(self, over: Iterable[Field] = ()) -> float:
        over = tuple(over)
        estimates = [part.estimate_non_fill_values(over) for part in self.parts]
        if self.mode == "arithmetic":
            return float(
                sum(w * e for w, e in zip(self.weights, estimates, strict=True))
            )
        if any(e == 0 for e in estimates):
            return 0.0
        return float(
            math.exp(
                sum(
                    w * math.log(e)
                    for w, e in zip(self.weights, estimates, strict=True)
                )
            )
        )

    def get_embedding(self) -> np.ndarray:
        return np.concatenate([part.get_embedding() for part in self.parts])
