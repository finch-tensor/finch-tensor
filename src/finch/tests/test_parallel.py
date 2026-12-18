import pytest

import numpy as np

from finch import finch_assembly as asm
from finch.algebra import ffuncs, ftypes
from finch.codegen import CCompiler, MLIRCompiler, NumbaCompiler, NumpyBuffer

parallel_c = CCompiler()
parallel_c.cflags = [*parallel_c.cflags, "-fopenmp"]


@pytest.mark.parametrize(
    "compiler",
    [
        pytest.param(parallel_c, marks=pytest.mark.c_backend),
        pytest.param(MLIRCompiler(), marks=pytest.mark.mlir_backend),
        NumbaCompiler(),
        asm.AssemblyInterpreter(),
    ],
)
@pytest.mark.parametrize(
    "loop_type",
    [asm.ForLoop, asm.ParallelForLoop],
    ids=["sequential", "parallel"],
)
def test_parallel_gemv(compiler, loop_type):
    m, n = 4, 3

    # Input matrices and vectors
    A = np.arange(1, 13, dtype=np.float64).reshape(m, n)
    x = np.array([1, 2, 3], dtype=np.float64)
    y = np.zeros(m, dtype=np.float64)

    kernel, (a_buf, x_buf, y_buf) = build_gemv(compiler, loop_type, A, x, y)

    # Execute the compiled GEMV kernel
    kernel(a_buf, x_buf, y_buf)

    # Compare against NumPy
    expected = A @ x

    np.testing.assert_allclose(
        y_buf.arr,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def build_gemv(compiler, loop_type, A, x, y):
    m, n = A.shape
    # Finch buffers
    a_buf = NumpyBuffer(A.ravel())
    x_buf = NumpyBuffer(x)
    y_buf = NumpyBuffer(y)

    # Assembly variables and slots
    a_v = asm.Variable("a", a_buf.ftype)
    a_slt = asm.Slot("a_", a_buf.ftype)

    x_v = asm.Variable("x", x_buf.ftype)
    x_slt = asm.Slot("x_", x_buf.ftype)

    y_v = asm.Variable("y", y_buf.ftype)
    y_slt = asm.Slot("y_", y_buf.ftype)

    # Loop variables
    i = asm.Variable("i", ftypes.intp)
    j = asm.Variable("j", ftypes.intp)

    # Flattened matrix index: i * n + j
    a_idx = asm.Call(
        asm.Literal(ffuncs.add),
        (
            asm.Call(
                asm.Literal(ffuncs.mul),
                (i, asm.Literal(np.intp(n))),
            ),
            j,
        ),
    )

    # GEMV computation: y[i] += A[i*n+j] * x[j]
    body = asm.Store(
        y_slt,
        i,
        asm.Call(
            asm.Literal(ffuncs.add),
            (
                asm.Load(y_slt, i),
                asm.Call(
                    asm.Literal(ffuncs.mul),
                    (
                        asm.Load(a_slt, a_idx),
                        asm.Load(x_slt, j),
                    ),
                ),
            ),
        ),
    )

    # Sequential inner loop over columns
    inner_loop = asm.ForLoop(
        j,
        asm.Literal(np.intp(0)),
        asm.Literal(np.intp(n)),
        asm.Block((body,)),
    )

    # Outer loop over rows
    outer_loop = loop_type(
        i,
        asm.Literal(np.intp(0)),
        asm.Literal(np.intp(m)),
        asm.Block((inner_loop,)),
    )

    # Construct complete Finch Assembly program
    prgm = asm.Module(
        (
            asm.Function(
                asm.Variable(
                    "gemv",
                    asm.AssemblyKernelFType(
                        "gemv",
                        (
                            a_v.result_type,
                            x_v.result_type,
                            y_v.result_type,
                        ),
                        ftypes.none_,
                    ),
                ),
                (a_v, x_v, y_v),
                asm.Block(
                    (
                        asm.Unpack(a_slt, a_v),
                        asm.Unpack(x_slt, x_v),
                        asm.Unpack(y_slt, y_v),
                        outer_loop,
                        asm.Repack(a_slt),
                        asm.Repack(x_slt),
                        asm.Repack(y_slt),
                        asm.Return(asm.Literal(None)),
                    )
                ),
            ),
        )
    )

    library = compiler(prgm)
    kernel = library.gemv

    return kernel, (a_buf, x_buf, y_buf)


@pytest.mark.parametrize(
    "compiler",
    [
        pytest.param(parallel_c, marks=pytest.mark.c_backend),
        pytest.param(MLIRCompiler(), marks=pytest.mark.mlir_backend),
        NumbaCompiler(),
        asm.AssemblyInterpreter(),
    ],
)
@pytest.mark.parametrize(
    "loop_type",
    [asm.ForLoop, asm.ParallelForLoop],
    ids=["sequential", "parallel"],
)
def test_parallel_sddmm(compiler, loop_type):
    # input matrices
    A = np.arange(5, 17, dtype=np.float64).reshape(4, 3)
    B = np.arange(3, 27, dtype=np.float64).reshape(3, 8)
    row = np.array([0, 3, 5, 8, 10], dtype=np.intp)
    col = np.array([0, 3, 7, 1, 5, 0, 2, 6, 4, 7], dtype=np.intp)
    C = np.zeros(len(col), dtype=np.float64)

    # Finch tensor
    a_buf = NumpyBuffer(A.ravel())
    b_buf = NumpyBuffer(B.ravel())
    row_buf = NumpyBuffer(row)
    col_buf = NumpyBuffer(col)
    c_buf = NumpyBuffer(C)

    # assembly variables and slot
    a_v = asm.Variable("a", a_buf.ftype)
    a_slt = asm.Slot("a_", a_buf.ftype)
    b_v = asm.Variable("b", b_buf.ftype)
    b_slt = asm.Slot("b_", b_buf.ftype)
    c_v = asm.Variable("c", c_buf.ftype)
    c_slt = asm.Slot("c_", c_buf.ftype)
    row_v = asm.Variable("row", row_buf.ftype)
    row_slt = asm.Slot("row_", row_buf.ftype)
    col_v = asm.Variable("col", col_buf.ftype)
    col_slt = asm.Slot("col_", col_buf.ftype)

    # index variable
    i = asm.Variable("i", ftypes.intp)
    p = asm.Variable("p", ftypes.intp)
    k = asm.Variable("k", ftypes.intp)

    a_idx = asm.Call(
        asm.Literal(ffuncs.add),
        (asm.Call(asm.Literal(ffuncs.mul), (i, asm.Literal(np.intp(3)))), k),
    )
    b_idx = asm.Call(
        asm.Literal(ffuncs.add),
        (
            asm.Call(asm.Literal(ffuncs.mul), (k, asm.Literal(np.intp(8)))),
            asm.Load(col_slt, p),
        ),
    )
    update = asm.Store(
        c_slt,
        p,
        asm.Call(
            asm.Literal(ffuncs.add),
            (
                asm.Load(c_slt, p),
                asm.Call(
                    asm.Literal(ffuncs.mul),
                    (asm.Load(a_slt, a_idx), asm.Load(b_slt, b_idx)),
                ),
            ),
        ),
    )
    next_row = asm.Call(asm.Literal(ffuncs.add), (i, asm.Literal(np.intp(1))))
    dot_loop = asm.ForLoop(
        k,
        asm.Literal(np.intp(0)),
        asm.Literal(np.intp(3)),
        asm.Block((update,)),
    )
    entry_loop = loop_type(
        p,
        asm.Load(row_slt, i),
        asm.Load(row_slt, next_row),
        asm.Block((asm.Store(c_slt, p, asm.Literal(np.float64(0))), dot_loop)),
    )
    outer_loop = asm.ForLoop(
        i,
        asm.Literal(np.intp(0)),
        asm.Literal(np.intp(4)),
        asm.Block((entry_loop,)),
    )
    args = (a_v, b_v, row_v, col_v, c_v)
    prgm = asm.Module(
        (
            asm.Function(
                asm.Variable(
                    "sddmm",
                    asm.AssemblyKernelFType(
                        "sddmm", tuple(arg.result_type for arg in args), ftypes.none_
                    ),
                ),
                args,
                asm.Block(
                    (
                        asm.Unpack(a_slt, a_v),
                        asm.Unpack(b_slt, b_v),
                        asm.Unpack(row_slt, row_v),
                        asm.Unpack(col_slt, col_v),
                        asm.Unpack(c_slt, c_v),
                        outer_loop,
                        asm.Repack(a_slt),
                        asm.Repack(b_slt),
                        asm.Repack(row_slt),
                        asm.Repack(col_slt),
                        asm.Repack(c_slt),
                        asm.Return(asm.Literal(None)),
                    )
                ),
            ),
        )
    )
    compiler(prgm).sddmm(a_buf, b_buf, row_buf, col_buf, c_buf)

    dense = A @ B
    rows = np.repeat(np.arange(A.shape[0]), np.diff(row))
    np.testing.assert_allclose(c_buf.arr, dense[rows, col], rtol=1e-12, atol=1e-12)
