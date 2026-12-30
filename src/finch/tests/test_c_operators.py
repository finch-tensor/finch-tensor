from pathlib import Path

import pytest

import numpy as np

import finch
from finch import COMPILE_C, ffuncs
from finch.interface import lazy
from finch.util import config

pytestmark = pytest.mark.c_backend

xfail_msvc = pytest.mark.xfail(
    Path(str(config.get("cc"))).stem == "cl", reason="MSVC doesn't support `_Complex`"
)

FLOATS = [0.0, 1.0, -1.5, 2.5, 0.3, np.nan, np.inf, -np.inf]
INTS = [0, 1, -1, 2, -7, 5, 100]

ARITHMETIC = ["abs", "neg", "pos", "square", "sign"]
MATH = [
    *("sin", "cos", "tan", "sinh", "cosh", "tanh", "exp", "expm1", "sqrt"),
    *("asin", "acos", "atan", "asinh", "acosh", "atanh"),
    *("log", "log1p", "log2", "log10"),
]
ROUNDING = ["round", "floor", "ceil", "trunc"]
PREDICATES = ["isfinite", "isinf", "isnan", "truth", "logical_not"]
COMPLEX = ["real", "imag", "conj", "iscomplexobj"]

DIVISION = ["truediv", "divide", "floordiv", "mod", "remainder"]
FLOAT_BINARY = ["pow", "hypot", "atan2", "copysign", "nextafter", "logaddexp"]
LOGICAL = ["logical_and", "logical_or", "logical_xor", "equal", "not_equal"]
ORDERING = ["less", "less_equal", "greater", "greater_equal", "min", "max"]


def check(names, *args):
    """Compile the operators into one kernel, and compare them to numpy's."""
    ops = [getattr(ffuncs, name) for name in names]
    exprs = tuple(finch.elementwise(op, *map(finch.defer, args)) for op in ops)
    results = finch.compute(exprs, ctx=COMPILE_C)
    for name, op, result in zip(names, ops, results, strict=True):
        with np.errstate(all="ignore"):
            expected = np.array([op(*vals) for vals in zip(*args, strict=True)])
        actual = result.to_numpy()
        assert actual.dtype == expected.dtype, name
        np.testing.assert_allclose(actual, expected, 1e-5, 1e-7, err_msg=name)


def pairs(vals):
    x, y = np.meshgrid(vals, vals)
    return x.ravel(), y.ravel()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_operators(dtype):
    vals = np.array(FLOATS, dtype)
    unary = [
        *ARITHMETIC,
        "reciprocal",
        *MATH,
        *ROUNDING,
        *PREDICATES,
        *COMPLEX,
        "signbit",
    ]
    check(unary, vals)
    check([*DIVISION, *FLOAT_BINARY, *LOGICAL, *ORDERING], *pairs(vals))


@pytest.mark.parametrize("dtype", [np.int8, np.int32, np.int64, np.uint8, np.uint64])
def test_int_operators(dtype):
    vals = np.abs(INTS) if np.issubdtype(dtype, np.unsignedinteger) else INTS
    vals = np.array(vals, dtype)
    check([*ARITHMETIC, *ROUNDING, *PREDICATES, *COMPLEX, "invert"], vals)
    # The reciprocal of an integer zero depends on the platform.
    check(["reciprocal"], vals[1:])
    x, y = pairs(vals)
    check([*DIVISION, *LOGICAL, *ORDERING], x, y)
    check(["pow"], x, np.maximum(y, 0))


def test_int_division_overflow():
    x = np.array([-(2**63), -(2**63)])
    check(["floordiv", "mod"], x, np.array([-1, 0]))


def test_bool_operators():
    vals = np.array([False, True])
    check(["abs", "square", "reciprocal", "logical_not", "invert"], vals)
    check([*LOGICAL, *ORDERING, "and_", "or_", "xor"], *pairs(vals))


@xfail_msvc
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_operators(dtype):
    vals = np.array([0, 1 + 2j, -3.5 + 0.5j, -1j, 2], dtype)
    check(["abs", "neg", "square", "sign", *PREDICATES, *COMPLEX, "round"], vals)
    # numpy's logarithm of zero has a NaN or infinite imaginary part.
    check(MATH, vals[1:])
    check(["add", "sub", "mul", "pow", *LOGICAL], *pairs(vals))
    x, y = pairs(vals)
    check(["truediv"], x[y != 0], y[y != 0])


@pytest.mark.parametrize("ord", [1, 2, 3, -1, -2, np.inf])
@pytest.mark.parametrize("vals", [[3.0, -4.0, 1e200], [0.0, 2.0], [np.nan, 1.0]])
def test_vector_norm(ord, vals):
    x = np.array(vals)
    with finch.with_default_scheduler(COMPILE_C), np.errstate(all="ignore"):
        norm = finch.linalg.vector_norm(x, ord=ord).item()
    # numpy overflows where the scaled norm doesn't.
    scale = np.max(np.abs(x)) if ord > 0 else 1
    expected = np.linalg.norm(x / scale, ord=ord) * scale
    np.testing.assert_allclose(norm, expected)


@pytest.mark.parametrize("vals", [[3, 1, 1, 3], [np.nan, 2, 1], [1, np.nan, 0, 5]])
def test_argmin_argmax(vals):
    x = finch.defer(np.array(vals, float))
    for arg in lazy.argmin(x), lazy.argmax(x):
        expected = finch.compute(arg, ctx=finch.INTERPRET_NOTATION)
        assert finch.compute(arg, ctx=COMPILE_C).item() == expected.item()


def test_mask_and_fill_tensors():
    x = np.array([[1, 5, 2], [7, 0, 7]])
    with finch.with_default_scheduler(COMPILE_C):
        np.testing.assert_array_equal(finch.argmax(x, axis=1).to_numpy(), [1, 0])
        np.testing.assert_array_equal(finch.triu(x).to_numpy(), np.triu(x))
        np.testing.assert_array_equal(finch.clip(x, max=5).to_numpy(), x.clip(max=5))


@pytest.mark.parametrize(
    "fill",
    [np.nan, np.inf, -np.inf, pytest.param(complex(1, np.inf), marks=xfail_msvc)],
)
def test_special_literals(fill):
    x = finch.compute(finch.defer(finch.full((2,), fill)), ctx=COMPILE_C)
    total = finch.compute(finch.defer(x) + fill, ctx=COMPILE_C)
    np.testing.assert_array_equal(total.to_numpy(), np.full(2, fill) + fill)


def test_transpose_with_dependent_selects():
    """`k` is selected inside the loop of `l`, which is selected too."""
    a = np.arange(16.0).reshape((2, 2, 2, 2))
    with finch.with_default_scheduler(COMPILE_C):
        result = finch.einop("C[j, i, l, k] += A[i, j, k, l]", A=a)
    np.testing.assert_array_equal(result.to_numpy(), a.transpose(1, 0, 3, 2))
