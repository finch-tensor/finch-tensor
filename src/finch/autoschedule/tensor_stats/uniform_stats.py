from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from finch.algebra.algebra import FinchOperator, is_annihilator, is_identity
from finch.finch_logic import Field, StatsFactory

from .numeric_stats import NumericStats
from .tensor_stats import BaseTensorStats, BaseTensorStatsFactory
from .util import get_lp_norms


def volume(stats: BaseTensorStats, idxs: Iterable[Field]) -> float:
    """The number of entries over idxs, as a float: a product of many large
    dimensions overflows int64, as get_dim_space_size reports with inf, but a
    float holds it, so densities stay finite."""
    return math.prod(float(stats.dim_sizes[idx]) for idx in idxs)


class UniformStatsFactory(
    BaseTensorStatsFactory["UniformStats"], StatsFactory["UniformStats"]
):
    def __init__(self):
        super().__init__(UniformStats)

    def __call__(self, tensor: Any, fields: tuple[Field, ...]) -> UniformStats:
        base = super().__call__(tensor, fields)

        if tensor.ndim == 0:
            nnz = float(tensor.item() != tensor.fill_value)
        else:
            lps = get_lp_norms(tensor, fields, norms=(1.0,))
            nnz = lps[fields[0]][0]

        return UniformStats(base, nnz=nnz)

    def _mapjoin_union(
        self,
        op: FinchOperator,
        *union_args: UniformStats,
    ) -> UniformStats:
        base = super()._mapjoin_defs(op, *union_args)

        new_vol = volume(base, base.index_order)

        if new_vol == 0.0:
            return UniformStats(base, nnz=0.0)

        inv_p = 1.0

        for s in union_args:
            vol = volume(s, s.index_order)
            if isinstance(s, NumericStats):
                p = s.estimate_non_fill_values() / vol if vol > 0 else 0.0
                inv_p *= 1 - p
            else:
                raise TypeError("Stats Class must be inherit from NumericStats")

        res_p = 1 - inv_p

        return UniformStats(base, nnz=res_p * new_vol)

    def _mapjoin_join(
        self, op: FinchOperator, *join_args: UniformStats
    ) -> UniformStats:
        base = super()._mapjoin_defs(op, *join_args)
        new_vol = volume(base, base.index_order)

        if new_vol == 0.0:
            return UniformStats(base, nnz=0.0)

        res_p = 1.0

        for s in join_args:
            vol = volume(s, s.index_order)
            if isinstance(s, NumericStats):
                p = s.estimate_non_fill_values() / vol if vol > 0 else 0.0
                res_p *= p
            else:
                raise TypeError("Stats Class must be inherit from NumericStats")

        return UniformStats(base, nnz=res_p * new_vol)

    def aggregate(
        self,
        op: FinchOperator,
        init: Any | None,
        reduce_indices: tuple[Field, ...],
        stats: UniformStats,
    ) -> UniformStats:
        base = self.aggregate_def(op, init, reduce_indices, stats)
        res_vol = volume(base, base.index_order)
        red_set = set(reduce_indices) & set(stats.index_order)
        k = volume(stats, red_set)
        old_vol = volume(stats, stats.index_order)
        if isinstance(stats, NumericStats):
            p_old = stats.estimate_non_fill_values() / old_vol if old_vol > 0 else 0.0
        else:
            raise TypeError("Stats Class must be inherit from NumericStats")
        if is_annihilator(op.ftype, stats.fill_type):
            res_p = math.pow(p_old, k)
        elif is_identity(op.ftype, stats.fill_type) or init is None:
            # Without an init, a fold of fills is the new fill, so an output is
            # fill when all of its inputs are, as for an identity.
            # 1 - (1 - p)^k, which rounds to 0 for a small p and a large k.
            res_p = -math.expm1(k * math.log1p(-p_old)) if p_old < 1 else 1.0
        else:
            res_p = 1.0

        return UniformStats(base, nnz=res_p * res_vol)

    def relabel(
        self, stats: UniformStats, relabel_indices: tuple[Field, ...]
    ) -> UniformStats:
        base = self.relabel_def(stats, relabel_indices)
        if isinstance(stats, NumericStats):
            return UniformStats(base, nnz=stats.estimate_non_fill_values())
        raise TypeError("Stats Class must be inherit from NumericStats")

    def reorder(
        self, stats: UniformStats, reorder_indices: tuple[Field, ...]
    ) -> UniformStats:
        base = self.reorder_def(stats, reorder_indices)
        if isinstance(stats, NumericStats):
            return UniformStats(base, nnz=stats.estimate_non_fill_values())
        raise TypeError("Stats Class must be inherit from NumericStats")


class UniformStats(NumericStats):
    nnz: float

    def __init__(
        self,
        base: BaseTensorStats,
        nnz: float,
    ):
        super().__init__(base)
        self.nnz = float(nnz)

    def estimate_non_fill_values(self, over: Iterable[Field] = ()) -> float:
        # Non-fill values are spread evenly over the slices.
        slices = volume(self, set(over) & set(self.index_order))
        return self.nnz / slices

    def get_embedding(self) -> np.ndarray:
        sizes = [float(self.dim_sizes[field]) for field in self.index_order]
        vol = volume(self, self.index_order)

        prob = self.nnz / vol if vol > 0 else 0.0

        uniform_embedding = sizes + [prob]

        return np.log2(uniform_embedding)
