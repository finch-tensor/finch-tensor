import math

import pytest

import numpy as np

import finch as ft
from finch.algebra import StaticFillFType
from finch.autoschedule.tensor_stats import (
    HybridStatsFactory,
    LPStatsFactory,
    UniformStatsFactory,
)
from finch.autoschedule.tensor_stats.memo_stats import MemoStatsFactory
from finch.finch_logic import Field
from finch.tests.stats_cases import KERNELS, make_kernel_estimator, make_kernel_stats


def tensor():
    rng = np.random.default_rng(0)
    return ft.asarray((rng.random((12, 12)) < 0.3).astype(float))


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("mode", ["arithmetic", "geometric"])
def test_hybrid_weights_the_estimates_of_its_parts(kernel, mode):
    data = tensor()
    lp = make_kernel_estimator(MemoStatsFactory(LPStatsFactory()), data)(kernel)
    uniform = make_kernel_estimator(UniformStatsFactory(), data)(kernel)
    hybrid = HybridStatsFactory(
        [(MemoStatsFactory(LPStatsFactory()), 0.95), (UniformStatsFactory(), 0.05)],
        mode=mode,
    )
    expected = (
        0.95 * lp + 0.05 * uniform
        if mode == "arithmetic"
        else math.exp(0.95 * math.log(lp) + 0.05 * math.log(uniform))
    )
    estimate = make_kernel_estimator(hybrid, data)(kernel)
    assert estimate == pytest.approx(expected)


@pytest.mark.parametrize("kernel", KERNELS)
def test_a_hybrid_of_one_part_is_that_part(kernel):
    data = tensor()
    uniform = make_kernel_estimator(UniformStatsFactory(), data)(kernel)
    hybrid = HybridStatsFactory([(UniformStatsFactory(), 1.0)])
    assert make_kernel_estimator(hybrid, data)(kernel) == pytest.approx(uniform)


def test_hybrid_slices_fills_and_copies_reach_its_parts():
    data = tensor()
    factory = HybridStatsFactory(
        [(MemoStatsFactory(LPStatsFactory()), 0.5), (UniformStatsFactory(), 0.5)]
    )
    i, j = Field("i"), Field("j")
    stats = make_kernel_stats(factory, data)("SpGEMM")
    assert stats.estimate_non_fill_values((i,)) == pytest.approx(
        sum(0.5 * part.estimate_non_fill_values((i,)) for part in stats.parts)
    )
    copied = factory.copy(stats)
    copied.fill_type = StaticFillFType(False)
    assert all(part.fill_type == StaticFillFType(False) for part in copied.parts)
    assert stats.fill_type != StaticFillFType(False)
    support = factory.support(stats)
    assert all(part.fill_type == StaticFillFType(False) for part in support.parts)
    assert factory.reorder(stats, (j, i)).index_order == (j, i)
    assert len(stats.get_embedding()) == sum(
        len(part.get_embedding()) for part in stats.parts
    )
