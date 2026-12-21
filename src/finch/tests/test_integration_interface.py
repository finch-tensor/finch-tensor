import string

import pytest

import numpy as np

from hypothesis import given, settings
from hypothesis import strategies as st

import finch
from finch.autoschedule import (
    COMPILE_JULIA,
    COMPILE_JULIA_GALLEY,
    COMPILE_MLIR,
    COMPILE_NUMBA,
    COMPILE_NUMBA_GALLEY,
    INTERPRET_ASSEMBLY,
    INTERPRET_LOGIC,
    INTERPRET_NOTATION,
    INTERPRET_NOTATION_GALLEY,
)
from finch.codegen import NumbaCompiler
from finch.compile_jl.julia import julia_available
from finch.tensor import dense, element, fiber_tensor

from .conftest import finch_assert_allclose
from .test_sparse_update import LEVELS, run_copy

REQUIRES_JULIA = pytest.mark.skipif(
    not julia_available(),
    reason="the julia extra (juliapkg, juliacall) is not installed",
)


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(INTERPRET_LOGIC, id="interpret_logic"),
        pytest.param(INTERPRET_NOTATION, id="interpret_notation"),
        pytest.param(INTERPRET_NOTATION_GALLEY, id="interpret_notation_galley"),
        pytest.param(INTERPRET_ASSEMBLY, id="interpret_assembly"),
        pytest.param(COMPILE_NUMBA, id="compile_numba"),
        pytest.param(COMPILE_NUMBA_GALLEY, id="compile_numba_galley"),
        pytest.param(COMPILE_MLIR, id="compile_mlir", marks=pytest.mark.mlir_backend),
        pytest.param(COMPILE_JULIA, id="compile_julia", marks=REQUIRES_JULIA),
        pytest.param(
            COMPILE_JULIA_GALLEY, id="compile_julia_galley", marks=REQUIRES_JULIA
        ),
    ],
)
def pipeline(request):
    return request.param


# The Logic and Notation interpreters only run on ndarrays.
@pytest.fixture(scope="module")
def ndarray_only(pipeline):
    return pipeline in (INTERPRET_LOGIC, INTERPRET_NOTATION, INTERPRET_NOTATION_GALLEY)


PROGRAMS = {
    "add": (
        finch.add,
        np.add,
        [(3, 4), (3, 4)],
    ),
    "elementwise_mul": (
        finch.multiply,
        np.multiply,
        [(3, 4, 5), (3, 4, 5)],
    ),
    "elementwise_max": (
        finch.maximum,
        np.maximum,
        [(3, 4, 5), (3, 4, 5)],
    ),
    "sum": (
        finch.sum,
        np.sum,
        [(3, 4, 2)],
    ),
    "sum_axis": (
        lambda x: finch.sum(x, axis=(0, 2)),
        lambda x: np.sum(x, axis=(0, 2)),
        [(3, 4, 2)],
    ),
    "matmul": (
        finch.matmul,
        np.matmul,
        [(4, 3), (3, 5)],
    ),
    "matmul_chain": (
        lambda a, b, c: finch.matmul(finch.matmul(a, b), c),
        lambda a, b, c: a @ b @ c,
        [(4, 3), (3, 5), (5, 2)],
    ),
    "einsum_8_indices": (
        lambda *xs: finch.einsum("ijkl,lmn,knop,m->poij", *xs),
        lambda *xs: np.einsum("ijkl,lmn,knop,m->poij", *xs),
        [(2, 2, 2, 2), (2, 2, 2), (2, 2, 2, 2), (2,)],
    ),
    "tensor_product_2d": (
        lambda x, y: finch.tensordot(x, y, axes=0),
        lambda x, y: np.tensordot(x, y, axes=0),
        [(3,), (4,)],
    ),
    "tensor_product_4d": (
        lambda x, y: finch.tensordot(x, y, axes=0),
        lambda x, y: np.tensordot(x, y, axes=0),
        [(2, 3), (4, 2)],
    ),
}


# Copied from test_sparse_update.py
@pytest.fixture(params=["ndarray", "DD", "DS", "SS", "DH", "DB"])
def fmt(request, ndarray_only):
    if ndarray_only and request.param != "ndarray":
        pytest.skip("interpreter only runs on ndarrays")
    return request.param


# Draws an input format: "ndarray", or one LEVELS letter per dimension.
def formats(ndim, ndarray_only):
    if ndarray_only:
        return st.just("ndarray")
    levels = st.text("".join(LEVELS), min_size=ndim, max_size=ndim)
    return st.one_of(st.just("ndarray"), levels)


# Converts a numpy array into a finch tensor of the given format.
def _tensor(arr, fmt):
    if fmt == "ndarray":
        return finch.asarray(arr)
    source_lvl = target_lvl = element(np.int64(0))
    for char in reversed(fmt):
        source_lvl, target_lvl = dense(source_lvl), LEVELS[char](target_lvl)
    source = fiber_tensor(source_lvl).from_numpy(arr)
    if source_lvl == target_lvl:
        return source
    target = fiber_tensor(target_lvl).construct(shape=arr.shape, fill_value=np.int64(0))
    return run_copy(NumbaCompiler(), source, target)


# Random array.
def _random(rng, shape):
    arr = rng.integers(1, 10, size=shape)
    return arr * (rng.random(shape) < 0.5)


# Runs a program on a pipeline and compares it with numpy.
def _check(pipeline, prgm, np_prgm, arrays, fmts):
    args = [finch.defer(_tensor(a, f)) for a, f in zip(arrays, fmts, strict=True)]
    result = finch.compute(prgm(*args), ctx=pipeline)
    finch_assert_allclose(result, np_prgm(*arrays))


@pytest.mark.parametrize("program", list(PROGRAMS))
def test_program(rng, pipeline, program, fmt):
    prgm, np_prgm, shapes = PROGRAMS[program]
    arrays = [_random(rng, s) for s in shapes]
    # Outer letter on all but the last dimension of every input.
    fmts = [fmt if fmt == "ndarray" else fmt[0] * (a.ndim - 1) + fmt[1] for a in arrays]
    _check(pipeline, prgm, np_prgm, arrays, fmts)


@st.composite
def einsum_programs(draw, ndarray_only):
    letters = string.ascii_lowercase[:6]
    sizes = {c: draw(st.integers(1, 10)) for c in letters}
    idx = st.lists(st.sampled_from(letters), min_size=1, max_size=3, unique=True)
    inputs = draw(st.lists(idx, min_size=1, max_size=3))
    used = sorted(set().union(*inputs))
    output = draw(st.permutations(used))[: draw(st.integers(0, len(used)))]
    subscripts = ",".join(map("".join, inputs)) + "->" + "".join(output)
    shapes = [tuple(sizes[c] for c in i) for i in inputs]
    fmts = [draw(formats(len(i), ndarray_only)) for i in inputs]
    return subscripts, shapes, fmts, draw(st.integers(0, 2**32 - 1))


@given(data=st.data())
@settings(max_examples=5, deadline=None)
def test_random_program(pipeline, ndarray_only, data):
    subscripts, shapes, fmts, seed = data.draw(einsum_programs(ndarray_only))
    rng = np.random.default_rng(seed)
    arrays = [_random(rng, s) for s in shapes]
    _check(
        pipeline,
        lambda *xs: finch.einsum(subscripts, *xs),
        lambda *xs: np.einsum(subscripts, *xs),
        arrays,
        fmts,
    )
