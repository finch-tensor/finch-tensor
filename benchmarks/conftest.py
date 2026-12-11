import pytest

import finch as ft
from finch.autoschedule import (
    COMPILE_C,
    COMPILE_MLIR,
    COMPILE_NUMBA,
    COMPILE_NUMBA_GALLEY,
)


@pytest.fixture(
    params=[
        pytest.param(COMPILE_NUMBA_GALLEY, id="compile_numba_galley"),
        pytest.param(COMPILE_NUMBA, id="compile_numba"),
        pytest.param(COMPILE_C, id="compile_c"),
        pytest.param(COMPILE_MLIR, id="compile_mlir", marks=pytest.mark.mlir_backend),
    ]
)
def scheduler(request):
    # MLIR benchmarks run in the separate benchmark-mlir environment.
    if request.param is COMPILE_MLIR:
        pytest.importorskip("mlir", reason="MLIR Python bindings not installed.")
    old = ft.get_default_scheduler()
    ft.set_default_scheduler(ctx=request.param)
    yield
    ft.set_default_scheduler(ctx=old)
