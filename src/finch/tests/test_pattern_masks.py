"""Pattern tensors compiled natively, against the `contains` which defines them."""

import pytest

import numpy as np
import scipy.sparse as sps

import finch
from finch.autoschedule import COMPILE_C, COMPILE_NUMBA
from finch.tensor import EyeTensor

COMPILERS = [
    pytest.param(COMPILE_NUMBA, id="numba"),
    pytest.param(COMPILE_C, marks=pytest.mark.c_backend, id="c"),
]


def _expected(tensor):
    return np.array(
        [tensor[idx].item() for idx in np.ndindex(tensor.shape)],
        dtype=np.asarray(tensor.fill_value).dtype,
    ).reshape(tensor.shape)


@pytest.mark.parametrize("ctx", COMPILERS)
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
