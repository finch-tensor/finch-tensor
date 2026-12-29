"""Pattern tensors compiled natively, against the `contains` which defines them."""

import pytest

import numpy as np
import scipy.sparse as sps

import finch
from finch.algebra import DynamicFill
from finch.autoschedule import COMPILE_C, COMPILE_NUMBA, INTERPRET_ASSEMBLY
from finch.tensor import (
    ChunkMaskTensor,
    EyeTensor,
    FillTensor,
    IndexTensor,
    LowerTriangleTensor,
    OddEvenMergeSortLowerMaskTensor,
    OddEvenMergeSortPartnerMaskTensor,
    OneHotMaskTensor,
    PairCarryTensor,
    PairSumTensor,
    ParityMaskTensor,
    RandomMaskTensor,
    RepeatTensor,
    ReshapeMaskTensor,
    ReverseTensor,
    RollTensor,
    SplitMaskTensor,
    UpperTriangleTensor,
)

COMPILERS = [
    pytest.param(COMPILE_NUMBA, id="numba"),
    pytest.param(COMPILE_C, marks=pytest.mark.c_backend, id="c"),
]

SHAPES = [(4, 4), (3, 5), (5, 3), (0, 3), (3, 0)]

MASKS = [
    *(
        cls(shape, k=k)
        for cls in (EyeTensor, UpperTriangleTensor, LowerTriangleTensor)
        for shape in SHAPES
        for k in (-6, -1, 0, 2)
    ),
    *(cls(shape) for cls in (PairSumTensor, PairCarryTensor) for shape in SHAPES),
    PairSumTensor((3, 6)),
    PairCarryTensor((7, 3)),
    *(ReverseTensor(shape) for shape in SHAPES),
    *(RollTensor(shape, k=k) for shape in SHAPES for k in (-4, 0, 1, 7)),
    *(RepeatTensor(shape, k=k) for shape in SHAPES for k in (-1, 0, 1, 2)),
    RepeatTensor((3, 6), k=2),
    ChunkMaskTensor((4, 10), b=3),
    ChunkMaskTensor((3, 6), b=2, dtype=np.int32),
    ChunkMaskTensor((3, 3), b=1),
    ChunkMaskTensor((1, 2), b=5),
    ChunkMaskTensor((0, 0), b=3),
    SplitMaskTensor((3, 10)),
    SplitMaskTensor((3, 6), dtype=np.float64),
    SplitMaskTensor((5, 3)),
    SplitMaskTensor((3, 0)),
    *(RandomMaskTensor((3, 5), p, seed=42) for p in (0.0, 0.4, 1.0)),
    RandomMaskTensor(9, 0.5, seed=0),
    RandomMaskTensor((2, 3, 4), 0.4, seed=(1 << 64) - 1, dtype=np.intp),
    RandomMaskTensor((3, 0), 0.5, seed=42),
    RandomMaskTensor((), 0.4, seed=42),
    RandomMaskTensor((), 0.5, seed=1 << 63),
    *(
        mask
        for n in (0, 1, 7, 8)
        for p, k in ((1, 1), (2, 1), (4, 2), (4, 4))
        for mask in (
            OddEvenMergeSortPartnerMaskTensor((n, n), p=p, k=k),
            OddEvenMergeSortLowerMaskTensor(n, p=p, k=k),
        )
    ),
    *(OneHotMaskTensor(n, index=i) for n in (0, 5) for i in (-1, 0, 2, 5)),
    *(ParityMaskTensor(n, parity=p) for n in (0, 5, 6) for p in (-1, 0, 1, 2)),
    ReshapeMaskTensor((2, 3), (3, 2)),
    ReshapeMaskTensor((12,), (2, 3, 2)),
    ReshapeMaskTensor((2, 3, 2), (4, 3)),
    ReshapeMaskTensor((2, 3), (6,)),
    ReshapeMaskTensor((), (1, 1)),
    ReshapeMaskTensor((1, 1), ()),
    ReshapeMaskTensor((), ()),
    ReshapeMaskTensor((0, 3), (2, 0)),
]


def _expected(tensor):
    return np.array(
        [tensor[idx].item() for idx in np.ndindex(tensor.shape)],
        dtype=np.asarray(tensor.fill_value).dtype,
    ).reshape(tensor.shape)


def _check(tensor, ctx):
    data = np.arange(np.prod(tensor.shape, dtype=int)).reshape(tensor.shape)
    result = finch.compute(finch.defer(tensor) + finch.defer(data), ctx=ctx)
    np.testing.assert_array_equal(result.to_numpy(), _expected(tensor) + data)
    # On its own, the tensor gives the loops their extents.
    result = finch.compute(finch.defer(tensor) + np.int64(1), ctx=ctx)
    np.testing.assert_array_equal(result.to_numpy(), _expected(tensor) + 1)


def _mask_id(mask):
    kwargs = ",".join(f"{k}={v}" for k, v in mask._constructor_kwargs)
    return f"{type(mask).__name__}-{mask.shape}-{kwargs}"


@pytest.mark.parametrize("ctx", COMPILERS)
@pytest.mark.parametrize("mask", MASKS, ids=_mask_id)
def test_mask(mask, ctx):
    _check(mask, ctx)


@pytest.mark.parametrize("mask", MASKS, ids=_mask_id)
def test_mask_interpreted(mask):
    _check(mask, INTERPRET_ASSEMBLY)


@pytest.mark.parametrize("ctx", COMPILERS)
@pytest.mark.parametrize(
    "tensor",
    [
        *(FillTensor(shape, np.float64(2.5)) for shape in ((), (3,), (2, 3), (0, 3))),
        FillTensor((np.int32(2), np.int32(3)), DynamicFill(np.int64(7))),
        *(IndexTensor(shape) for shape in ((), (4,), (2, 3), (2, 3, 4), (2, 0))),
        IndexTensor((3, 2), np.float32),
        EyeTensor((3, 3)).with_fill(DynamicFill(np.float64(5))),
    ],
    ids=lambda x: f"{type(x).__name__}-{x.shape}" if hasattr(x, "shape") else None,
)
def test_fill_and_index(tensor, ctx):
    tensor_t = tensor.ftype
    _check(tensor, ctx)
    # A kernel writes the shape of its arguments back.
    assert tensor.ftype == tensor_t


@pytest.mark.parametrize(
    "ctx", [*COMPILERS, pytest.param(INTERPRET_ASSEMBLY, id="interpreter")]
)
@pytest.mark.parametrize("index_type", [np.int32, np.int64])
@pytest.mark.parametrize(
    "masks",
    [
        [EyeTensor((5, 5), k=1)],
        [EyeTensor((5, 5), k=1), EyeTensor((5, 5), k=-1)],
        [UpperTriangleTensor((5, 5), k=-2), RollTensor((5, 5), k=2)],
        [RandomMaskTensor((5, 5), 0.7, seed=3, dtype=np.float64)],
    ],
    ids=["eye", "eyes", "triu-roll", "random"],
)
def test_masks_share_sparse_loops(masks, index_type, ctx):
    """Masks split each other's loops, and those of a sparse tensor."""
    data = np.arange(1.0, 26.0).reshape(5, 5) * (np.eye(5, k=1) + np.eye(5, k=-2))
    csr = sps.csr_array(data)
    csr.indices = csr.indices.astype(index_type)
    csr.indptr = csr.indptr.astype(index_type)
    prgm = finch.defer(finch.FiberTensor.from_scipy_csr(csr))
    for mask in masks:
        prgm = prgm + finch.defer(mask)
        data = data + _expected(mask)
    np.testing.assert_array_equal(finch.compute(prgm, ctx=ctx).to_numpy(), data)


_MATRIX = np.array([[3.0, 1, 4, 1], [5, 9, 2, 6], [5, 3, 5, 8]])


@pytest.mark.parametrize("ctx", COMPILERS)
@pytest.mark.parametrize(
    "op, np_op",
    [
        pytest.param(lambda xp, x: xp.triu(x, k=1), None, id="triu"),
        pytest.param(lambda xp, x: xp.tril(x, k=-1), None, id="tril"),
        pytest.param(lambda xp, x: xp.flip(x, axis=1), None, id="flip"),
        pytest.param(lambda xp, x: xp.roll(x, -3, axis=1), None, id="roll"),
        pytest.param(lambda xp, x: xp.roll(x, 2), None, id="roll-flat"),
        pytest.param(lambda xp, x: xp.repeat(x, 3, axis=0), None, id="repeat"),
        pytest.param(lambda xp, x: xp.reshape(x, (2, 3, 2)), None, id="reshape"),
        pytest.param(
            lambda xp, x: xp.cumulative_sum(x, axis=1),
            lambda xp, x: xp.cumsum(x, axis=1),
            id="cumulative_sum",
        ),
        pytest.param(lambda xp, x: xp.sort(x, axis=1), None, id="sort"),
        pytest.param(lambda xp, x: xp.sum(xp.triu(x)), None, id="sum-triu"),
    ],
)
@pytest.mark.parametrize("sparse", [False, True])
def test_interface(op, np_op, sparse, ctx):
    x = _MATRIX
    if sparse:
        x = finch.FiberTensor.from_scipy_csr(sps.csr_array(x))
    result = finch.compute(op(finch, finch.defer(x)), ctx=ctx)
    np.testing.assert_array_equal(result.to_numpy(), (np_op or op)(np, _MATRIX))


@pytest.mark.parametrize(
    "ctx, name",
    [
        pytest.param(COMPILE_NUMBA, "argmin", id="numba-argmin"),
        pytest.param(
            COMPILE_NUMBA,
            "argmax",
            marks=pytest.mark.xfail(reason="Numba lacks neg", raises=TypeError),
            id="numba-argmax",
        ),
        *(
            pytest.param(
                COMPILE_C,
                name,
                marks=[
                    pytest.mark.c_backend,
                    pytest.mark.xfail(
                        reason="C lacks minby and maxby", raises=TypeError
                    ),
                ],
                id=f"c-{name}",
            )
            for name in ("argmin", "argmax")
        ),
    ],
)
@pytest.mark.parametrize("axis", [None, 0])
def test_argmin_argmax(ctx, name, axis):
    result = getattr(finch, name)(finch.defer(_MATRIX), axis=axis)
    result = finch.compute(result, ctx=ctx)
    np.testing.assert_array_equal(
        result.to_numpy(), getattr(np, name)(_MATRIX, axis=axis)
    )
