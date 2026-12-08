from __future__ import annotations

from contextlib import nullcontext
from typing import Any, overload

import numpy as np
import scipy.sparse as sps

import sparse as pydata_sparse

from finch.algebra import (
    Tensor,
    TensorFType,
    ftype,
    normalize_device,
    np_dtype,
)
from finch.autoschedule import (
    INTERPRET_ASSEMBLY,
    get_default_scheduler,
    with_default_scheduler,
)
from finch.codegen.buffers.numpy_buffer import NumpyBuffer
from finch.finch_assembly import Buffer
from finch.finch_logic import (
    Field,
    HardAlias,
    Plan,
    Produces,
    Query,
    Table,
)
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
    sparse_list,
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


def _dense_from_numpy(array, format, copy):
    if ftype(array.dtype) != format.element_type:
        if copy is False:
            raise ValueError(
                "Unable to avoid a copy when converting to the requested element type."
            )
        array = array.astype(np_dtype(format.element_type))
    elif copy is True:
        array = array.copy()
    return format.from_numpy(array)


def _dense_format(tensor):
    lvl_fmt = element(
        fill_type=tensor.fill_value,
        element_type=tensor.element_type,
        position_type=tensor.position_type,
    )
    for dim in reversed(tensor.shape):
        lvl_fmt = dense(lvl_fmt, dimension_type=ftype(dim))
    return FiberTensorFType(lvl_fmt, tensor.device)


def _coo_to_csr(tensor):
    match tensor.lvl:
        case SparseCOOLevel(
            lvl=ElementLevel() as element,
            tbl=(row, col),
        ):
            coo = sps.coo_array(
                (to_numpy(element.val), (to_numpy(row), to_numpy(col))),
                shape=tensor.shape,
            )
            return from_scipy(coo.tocsr(), device=tensor.device).with_fill(tensor.fill)
        case _:
            return tensor


def to_numpy(tensor) -> np.ndarray:
    if isinstance(tensor, BufferizedNDArray):
        return tensor.to_numpy()
    if isinstance(tensor, Buffer):
        return tensor.to_numpy()

    if is_dense_chain(tensor.lvl):
        flat = to_numpy(tensor.lvl.val)
        return np.reshape(flat, tensor.shape, copy=False)

    dense_tensor = asarray(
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


def from_numpy(arr: np.ndarray, *, device=None, copy=None) -> BufferizedNDArray:
    """Zero-copy constructor from a NumPy array."""
    return BufferizedNDArray.from_numpy(arr, device=device)


def from_scipy(obj: sps.spmatrix | sps.sparray, *, device=None, dtype=None, copy=None):
    """Zero-copy constructor from a SciPy sparse matrix or array."""
    obj: Any = obj
    if obj.format == "csc":  # CSC has no native Finch layout yet
        if dtype is not None or copy is True:
            raise NotImplementedError(
                "asarray cannot honor dtype or copy for CSC input; "
                "convert to CSR or COO first."
            )
        return obj
    if copy is False and not (
        obj.format in ("coo", "csr") and obj.has_canonical_format
    ):
        raise ValueError("Unable to avoid copy while creating an array as requested.")
    if obj.format not in ("coo", "csr"):
        obj = obj.asformat("coo")

    if dtype is not None:
        if copy is False:
            obj = obj.astype(dtype, copy=False)
        else:
            obj = obj.astype(dtype, copy=True)

    if not obj.has_canonical_format:
        obj = obj.copy()
        obj.sum_duplicates()

    match obj.format:
        case "csr":
            return from_parts_csr(
                data=obj.data,
                indices=obj.indices,
                indptr=obj.indptr,
                shape=obj.shape,
                device=device,
            )
        case "coo":
            return from_parts_coo(
                np.stack([obj.row, obj.col]),
                obj.data,
                obj.shape,
                device=device,
            )
    raise ValueError(f"Unexpected SciPy format after normalization: {obj.format}")


def from_pydata(
    obj: Any,
    *,
    device=None,
    dtype=None,
    copy=None,
) -> FiberTensor:
    """Zero-copy constructor from a pydata/sparse.COO array."""
    if not isinstance(obj, pydata_sparse.COO):
        raise TypeError(
            f"Expected pydata/sparse.COO, got {type(obj).__name__}. "
            "GCXS and other pydata formats are not supported."
        )

    if dtype is not None:
        if copy is False:
            obj = obj.astype(dtype, copy=False)
        else:
            obj = obj.astype(dtype, copy=True)

    return from_parts_coo(obj.coords, obj.data, obj.shape, device=device)


def from_parts_csr(data, indices, indptr, shape, *, device=None) -> FiberTensor:
    """
    Constructs a FiberTensor from CSR parts.
    """
    if len(shape) != 2:
        raise ValueError(f"Expected 2D shape for CSR parts, got {shape}.")
    if len(indptr) != shape[0] + 1:
        raise ValueError(
            f"Expected indptr length {shape[0] + 1} for CSR parts, got {len(indptr)}."
        )

    if len(indices) != len(data):
        raise ValueError(
            f"Expected indices length {len(data)} for CSR parts, got {len(indices)}."
        )

    element_lvl = element(
        fill_type=np.zeros((), dtype=data.dtype)[()],
        element_type=ftype(data.dtype),
        position_type=ftype(indices.dtype),
    )
    sparse_lvl = sparse_list(element_lvl, dimension_type=ftype(indptr.dtype))
    dense_lvl = dense(sparse_lvl, dimension_type=ftype(indices.dtype))
    return FiberTensor(
        DenseLevel(
            SparseListLevel(
                ElementLevel(
                    _format=element_lvl,
                    _val=NumpyBuffer(data),
                ),
                dimension=sparse_lvl.dimension_type(shape[1]),
                ptr=NumpyBuffer(indptr),
                idx=NumpyBuffer(indices),
            ),
            dimension=dense_lvl.dimension_type(shape[0]),
        ),
        _device=device,
    )


def from_parts_coo(coords, data, shape=None, *, device=None) -> FiberTensor:
    """
    Constructs a FiberTensor from COO parts.

    ``coords`` contains one coordinate vector per dimension, and ``data``
    contains the corresponding values. If ``shape`` is omitted, it is inferred
    from the largest coordinate in each dimension.
    """
    coords = np.asarray(coords)
    data = np.asarray(data)

    if coords.ndim != 2:
        raise ValueError(f"Expected 2D coords for COO parts, got {coords.ndim}D.")
    ndim = coords.shape[0]
    if shape is None:
        if coords.shape[1] == 0:
            raise ValueError(
                "Cannot infer shape from empty COO coordinates; provide shape."
            )
        shape = tuple(np.max(coords[d]) + 1 for d in range(ndim))
    if len(shape) != ndim:
        raise ValueError(f"Expected {ndim}D shape for COO parts, got {shape}.")
    if coords.shape[1] != len(data):
        raise ValueError(
            f"Expected coords second dimension {len(data)} "
            f"for COO parts, got {coords.shape[1]}."
        )
    ordering = np.lexsort(coords[::-1])
    coords = np.ascontiguousarray(coords[:, ordering])
    data = data[ordering]
    index_type = ftype(coords.dtype)

    element_lvl = element(
        fill_type=np.zeros((), dtype=data.dtype)[()],
        element_type=ftype(data.dtype),
        position_type=index_type,
    )
    tbl = tuple(NumpyBuffer(coords[d]) for d in range(ndim))

    return FiberTensor(
        SparseCOOLevel(
            ElementLevel(
                _format=element_lvl,
                _val=NumpyBuffer(data),
            ),
            shape=tuple(index_type(d) for d in shape),
            tbl=tbl,
        ),
        _device=device,
    )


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
    """
    Convert given argument and return wrapper type instance.
    If input argument is already array type, return unchanged.
    https://data-apis.org/array-api/latest/API_specification/generated/array_api.asarray.html
    """
    from finch.interface.fuse import compute
    from finch.interface.lazy import defer

    explicit_device = device is not None
    device = normalize_device(device)

    if (
        isinstance(format, FiberTensorFType)
        and _is_dense_format(format.lvl_t)
        and isinstance(obj, BufferizedNDArray | np.ndarray)
    ):
        array = to_numpy(obj) if isinstance(obj, BufferizedNDArray) else obj
        tensor = _dense_from_numpy(array, format, copy)
    elif isinstance(obj, Scalar):
        if copy is True or (explicit_device and obj.device != device):
            tensor = Scalar(obj.val, fill_value=obj.fill_value, device=device)
        else:
            tensor = obj
    elif isinstance(obj, BufferizedNDArray):
        if copy is True:
            tensor = BufferizedNDArray.from_numpy(
                to_numpy(obj), fill_value=obj.fill_value, device=device
            )
        elif explicit_device and obj.device != device:
            tensor = obj.to_device(device)
        else:
            tensor = obj
    elif isinstance(obj, Tensor) and copy is not True:
        if explicit_device and obj.device != device:
            tensor = obj.to_device(device)
        else:
            tensor = obj
    elif isinstance(obj, np.ndarray):
        tensor = from_numpy(obj, device=device, copy=copy)
    elif sps.issparse(obj):
        tensor = from_scipy(obj, device=device, dtype=dtype, copy=copy)
    elif isinstance(obj, pydata_sparse.COO):
        tensor = from_pydata(obj, device=device, dtype=dtype, copy=copy)
    elif np.isscalar(obj) or obj is None:
        if dtype is not None:
            obj = ftype(dtype)(obj)
        elif isinstance(obj, bool | int | float | complex):
            obj = np.asarray(obj)[()]
        tensor = Scalar(obj, device=device)
    else:
        try:
            np_arr = np.asarray(obj)
            if np_arr.dtype != object:
                if dtype is not None:
                    np_arr = np_arr.astype(np_dtype(ftype(dtype)))
                tensor = BufferizedNDArray.from_numpy(np_arr, device=device)
            else:
                raise TypeError(
                    f"Cannot convert {type(obj).__name__} to a Finch tensor"
                )
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Cannot convert {type(obj).__name__} to a Finch tensor"
            ) from exc

    if format is not None and tensor.ftype != format:
        if (
            isinstance(format, FiberTensorFType)
            and isinstance(tensor, FiberTensor)
            and format == _dense_format(tensor)
            and isinstance(tensor.lvl, SparseCOOLevel)
        ):
            tensor = _coo_to_csr(tensor)
        scheduler_context = (
            with_default_scheduler(INTERPRET_ASSEMBLY)
            if isinstance(format, FiberTensorFType)
            else nullcontext()
        )
        with scheduler_context:
            lazy = reformat(defer(tensor), format, device=device)
            tensor = compute(lazy)
    return tensor.to_device(device) if explicit_device else tensor


def reformat(tensor, format, *, device=None, copy=None):
    from finch.interface.lazy import (
        LazyTensor,
        defer,
    )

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
