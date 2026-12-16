import re
from pathlib import Path

import pytest

import numpy as np
from numpy.random import default_rng
from numpy.testing import assert_allclose, assert_equal

from finch import (
    Tensor,
    dense,
    element,
    fiber_tensor,
    ftype,
    get_default_scheduler,
    set_default_scheduler,
)
from finch.algebra import ftypes
from finch.autoschedule import (
    COMPILE_C,
    COMPILE_MLIR,
    COMPILE_NUMBA,
    INTERPRET_LOGIC,
    LogicExecutor,
    LogicNormalizer,
)
from finch.codegen import NumpyBufferFType
from finch.finch_logic import Field
from finch.interface.constructor import to_numpy
from finch.tensor import BufferizedNDArrayFType


@pytest.fixture(scope="session")
def lazy_datadir() -> Path:
    return Path(__file__).parent / "reference"


@pytest.fixture(scope="session")
def original_datadir() -> Path:
    return Path(__file__).parent / "reference"


@pytest.fixture
def rng():
    return default_rng(42)


@pytest.fixture
def random_wrapper(rng):
    def _random_wrapper_applier(arrays, wrapper):
        """
        Applies a wrapper to each array in the list with a 50% chance.
        Args:
            arrays: A list of NumPy arrays.
            wrapper: A function to apply to the arrays.
        """
        return [wrapper(arr) if rng.random() > 0.5 else arr for arr in arrays]

    return _random_wrapper_applier


@pytest.fixture
def interpreter_scheduler():
    ctx = get_default_scheduler()
    yield set_default_scheduler(ctx=INTERPRET_LOGIC)
    set_default_scheduler(ctx=ctx)


def _clear_kernel_cache(scheduler):
    # Tests that read the compile log need their kernels compiled afresh, not
    # taken from a cache an earlier test on the same worker filled.
    match scheduler:
        case LogicNormalizer(ctx=LogicExecutor() as executor):
            executor.cached_kernels.clear()


@pytest.fixture
def numba_compiler():
    ctx = get_default_scheduler()
    _clear_kernel_cache(COMPILE_NUMBA)
    yield set_default_scheduler(ctx=COMPILE_NUMBA)
    set_default_scheduler(ctx=ctx)


@pytest.fixture
def c_compiler():
    ctx = get_default_scheduler()
    _clear_kernel_cache(COMPILE_C)
    yield set_default_scheduler(ctx=COMPILE_C)
    set_default_scheduler(ctx=ctx)


@pytest.fixture
def mlir_compiler():
    ctx = get_default_scheduler()
    _clear_kernel_cache(COMPILE_MLIR)
    yield set_default_scheduler(ctx=COMPILE_MLIR)
    set_default_scheduler(ctx=ctx)


@pytest.fixture
def tp_0():
    return (Field("A1"), Field("A3"))


@pytest.fixture
def tp_1():
    return (Field("A0"), Field("A1"), Field("A2"), Field("A3"))


@pytest.fixture
def tp_2():
    return (Field("A3"), Field("A1"))


@pytest.fixture
def tp_3():
    return (Field("A0"), Field("A3"), Field("A2"), Field("A1"))


@pytest.fixture(
    scope="session",
    params=[
        pytest.param(
            lambda dtype: BufferizedNDArrayFType(
                buffer_type=NumpyBufferFType(ftype(dtype)),
                ndim=2,
                dimension_type=(ftypes.intp, ftypes.intp),
            ),
            id="BufferizedNDArrayFType",
        ),
        pytest.param(
            lambda dtype: fiber_tensor(
                dense(
                    dense(
                        element(
                            dtype(0), ftype(dtype), ftype(np.intp), NumpyBufferFType
                        )
                    )
                )
            ),
            id="fiber_tensor",
        ),
    ],
)
def fmt_fn(request):
    yield request.param


# TODO Remove once we solve #280
def reset_name_counts(prgm: str) -> str:
    counter = 0
    visited = set()
    matched = re.finditer(r"#(?P<alias>\w+)#(?P<counter>\d+)", prgm)
    for m in matched:
        label = m.group(0)
        if label not in visited:
            visited.add(label)
            counter += 1
            prgm = prgm.replace(label, f"#{m.group('alias')}#{counter}")
    return prgm


def finch_assert_equal(result, expected, **kwargs):
    if isinstance(result, Tensor):
        result = to_numpy(result)
    elif hasattr(result, "to_numpy"):
        result = result.to_numpy()
    if isinstance(expected, Tensor):
        expected = to_numpy(expected)
    elif hasattr(expected, "to_numpy"):
        expected = expected.to_numpy()
    assert_equal(result, expected, **kwargs)


def finch_assert_allclose(result, expected, **kwargs):
    if isinstance(result, Tensor):
        result = to_numpy(result)
    elif hasattr(result, "to_numpy"):
        result = result.to_numpy()
    if isinstance(expected, Tensor):
        expected = to_numpy(expected)
    elif hasattr(expected, "to_numpy"):
        expected = expected.to_numpy()
    assert_allclose(result, expected, **kwargs)
