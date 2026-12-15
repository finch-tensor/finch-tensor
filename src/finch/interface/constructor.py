from __future__ import annotations

from typing import Any, overload

import numpy as np
import scipy.sparse as sps

from finch.algebra import (
    Tensor,
    TensorFType,
    ftype,
    normalize_device,
)
from finch.autoschedule import get_default_scheduler
from finch.finch_assembly import Buffer
from finch.finch_logic import (
    Field,
    HardAlias,
    Plan,
    Produces,
    Query,
    Table,
)
from finch.interface.array_conversion import (
    asarray as _asarray,
)
from finch.interface.array_conversion import (
    from_numpy as from_numpy,
)
from finch.interface.array_conversion import (
    from_parts_coo as from_parts_coo,
)
from finch.interface.array_conversion import (
    from_parts_csr as from_parts_csr,
)
from finch.interface.array_conversion import (
    from_pydata as from_pydata,
)
from finch.interface.array_conversion import (
    from_scipy as from_scipy,
)
from finch.interface.lazy import LazyTensor, defer
from finch.symbolic import gensym
from finch.tensor import (
    BufferizedNDArray,
    FiberTensor,
    FiberTensorFType,
)
from finch.tensor.level import (
    DenseLevel,
    DenseLevelFType,
    ElementLevel,
    ElementLevelFType,
    SparseCOOLevel,
    SparseListLevel,
    dense,
    element,
)
from finch.tensor.scalar import Scalar


def is_dense_chain(lvl) -> bool:
    match lvl:
        case ElementLevel():
            return True
        case DenseLevel(lvl=inner):
            return is_dense_chain(inner)
        case _:
            return False


def _is_dense_format(lvl_fmt) -> bool:
    if isinstance(lvl_fmt, ElementLevelFType):
        return True
    if isinstance(lvl_fmt, DenseLevelFType):
        return _is_dense_format(lvl_fmt.lvl_t)
    return False


def _dense_format(tensor):
    lvl_fmt = element(
        fill_type=tensor.fill_value,
        element_type=tensor.element_type,
        position_type=tensor.position_type,
    )
    for dim in reversed(tensor.shape):
        lvl_fmt = dense(lvl_fmt, dimension_type=ftype(dim))
    return FiberTensorFType(lvl_fmt, tensor.device)


def to_numpy(tensor) -> np.ndarray:
    if isinstance(tensor, BufferizedNDArray):
        return tensor.to_numpy()
    if isinstance(tensor, Buffer):
        return tensor.to_numpy()
    if isinstance(tensor, Scalar):
        return np.asarray(tensor.val)

    if is_dense_chain(tensor.lvl):
        flat = to_numpy(tensor.lvl.val)
        return np.reshape(flat, tensor.shape, copy=False)

    dense_tensor = reformat(
        tensor,
        format=_dense_format(tensor),
        device=tensor.device,
    )
    flat = to_numpy(dense_tensor.lvl.val)
    return np.reshape(flat, tensor.shape, copy=False)


def to_scipy(tensor):
    # Scipy does not support > 3D or 1D
    if tensor.ndim != 2:
        raise ValueError("SciPy sparse arrays must be two-dimensional.")

    if tensor.fill_value != 0:
        raise ValueError("SciPy CSR conversion requires a zero fill value.")

    if tensor.pos != 0:
        raise ValueError("SciPy conversion require position 0, got {self.pos!r}")

    match tensor.lvl:
        case SparseCOOLevel(
            lvl=ElementLevel() as element,
            tbl=(row, col),
        ):
            return sps.coo_array(
                (to_numpy(element.val), (to_numpy(row), to_numpy(col))),
                shape=tensor.shape,
                copy=False,
            )

        case DenseLevel(
            lvl=SparseListLevel(
                lvl=ElementLevel() as element,
                ptr=ptr,
                idx=idx,
            )
        ):
            return sps.csr_array(
                (to_numpy(element.val), to_numpy(idx), to_numpy(ptr)),
                shape=tensor.shape,
                copy=False,
            )

        case _:
            raise NotImplementedError(
                f"Finch format {tensor.ftype} is not supported by SciPy conversion."
            )


def reformat(tensor, format, *, device=None):
    if tensor.ftype == format:
        return tensor

    if not isinstance(tensor, LazyTensor):
        tensor = defer(tensor)

    out_alias = HardAlias(gensym("A"))
    idxs = tuple(Field(gensym("i")) for _ in range(tensor.ndim))
    query = Query(Table(out_alias, idxs), Table(tensor.data, idxs))
    plan = Plan((*tensor.ctx.trace(), query, Produces((out_alias,))))

    placeholder = format.construct(tensor.shape)
    bindings = {out_alias: placeholder}

    scheduler = get_default_scheduler()
    results = scheduler(plan, bindings)

    result = results[-1]
    return result.to_device(device) if device is not None else result


@overload
def asarray(
    obj: np.ndarray,
    /,
    *,
    dtype=None,
    device=None,
    copy=None,
    format: None = None,
) -> BufferizedNDArray: ...


@overload
def asarray(
    obj: sps.spmatrix | sps.sparray,
    /,
    *,
    dtype=None,
    device=None,
    copy=None,
    format: None = None,
) -> FiberTensor: ...


@overload
def asarray(
    obj: Any,
    /,
    *,
    dtype=None,
    device=None,
    copy=None,
    format: FiberTensorFType,
) -> FiberTensor: ...


@overload
def asarray(
    obj: np.generic | complex,
    /,
    *,
    dtype=None,
    device=None,
    copy=None,
    format: None = None,
) -> Scalar: ...


@overload
def asarray(
    obj: Any,
    /,
    *,
    dtype=None,
    device=None,
    copy=None,
    format: TensorFType | None = None,
) -> Tensor: ...


def asarray(
    obj: Any,
    /,
    *,
    dtype=None,
    device=None,
    copy=None,
    format: TensorFType | None = None,
) -> Tensor:
    explicit_device = device is not None
    tensor = _asarray(obj, dtype=dtype, device=device, copy=copy)
    device = normalize_device(device)

    if format is not None:
        tensor = reformat(tensor, format, device=device)
    return tensor.to_device(device) if explicit_device else tensor
