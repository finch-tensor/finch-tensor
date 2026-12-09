"""Compare sequential and parallel GEMV on C, MLIR, and Numba.

Uses a 10,000 x 10,000 float64 matrix and matching vectors.
Reports the median of five kernel timings after one warmup call, excluding
compilation and output resets. Both variants use identical inputs.

    # MLIR
    pixi run -e test-mlir python -m pytest benchmarks/test_parallel.py \
        -m mlir_backend -s -q --no-cov

    # C (Pixi selects the environment's C compiler)
    pixi run -e test-c python -m pytest benchmarks/test_parallel.py \
        -m c_backend -s -q --no-cov

    # Numba
    pixi run -e test python -m pytest benchmarks/test_parallel.py \
        -m 'not c_backend and not mlir_backend' -s -q --no-cov
"""

import os
from time import perf_counter

# MLIR and C thread declaration
os.environ["OMP_NUM_THREADS"] = "4"

# Numba thread declaration
os.environ["NUMBA_NUM_THREADS"] = "4"


import pytest

import numpy as np

from finch import finch_assembly as asm
from finch.codegen import CCompiler, MLIRCompiler, NumbaCompiler
from finch.tests.test_parallel import build_gemv


@pytest.mark.parametrize(
    "compiler",
    [
        pytest.param("c", marks=pytest.mark.c_backend),
        pytest.param("mlir", marks=pytest.mark.mlir_backend),
        "numba",
    ],
)
@pytest.mark.parametrize("workload", ["gemv"])
def test_parallel(compiler, workload):
    match compiler:
        case "c":
            backend = CCompiler()
            backend.cflags = [*backend.cflags, "-fopenmp"]
        case "mlir":
            backend = MLIRCompiler()
        case "numba":
            backend = NumbaCompiler()
    timings = []
    for loop_type in (asm.ForLoop, asm.ParallelForLoop):
        rng = np.random.default_rng(42)
        a = rng.random((10000, 10000))
        x = rng.random(10000)
        y = np.zeros(10000)
        kernel, buffers = build_gemv(backend, loop_type, a, x, y)
        samples = []
        for iteration in range(6):
            buffers[-1].arr.fill(0)
            start = perf_counter()
            kernel(*buffers)
            elapsed = perf_counter() - start
            if iteration > 0:
                samples.append(elapsed)
        timings.append(float(np.median(samples)))
    sequential, parallel = timings
    print(
        f"{compiler} {workload}: {sequential:.4f}s → {parallel:.4f}s "
        f"({sequential / parallel:.2f}x)"
    )
