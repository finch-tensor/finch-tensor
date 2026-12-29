"""Pattern tensors compiled natively, against the `contains` which defines them."""

import pytest

import numpy as np
import scipy.sparse as sps

import finch
from finch.algebra import DynamicFill
from finch.autoschedule import COMPILE_C, COMPILE_NUMBA, INTERPRET_ASSEMBLY
from finch.tensor import EyeTensor, FillTensor, IndexTensor

COMPILERS = [
    pytest.param(COMPILE_NUMBA, id="numba"),
    pytest.param(COMPILE_C, marks=pytest.mark.c_backend, id="c"),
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
    ],
    ids=["eye", "eyes"],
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
