from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sps

import sparse as pydata_sparse

from finch.algebra import Tensor, ftype, normalize_device, np_dtype
from finch.codegen.buffers.numpy_buffer import NumpyBuffer
from finch.tensor import BufferizedNDArray, FiberTensor
from finch.tensor.level import (
    DenseLevel,
    ElementLevel,
    SparseCOOLevel,
    SparseListLevel,
    dense,
    element,
    sparse_list,
)
from finch.tensor.scalar import Scalar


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
        obj = obj.astype(dtype, copy=copy is not False)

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
    """Construct a FiberTensor from a pydata/sparse COO or GCXS array."""
    if isinstance(obj, pydata_sparse.GCXS):
        if copy is False:
            raise ValueError(
                "Unable to avoid copy while creating an array as requested."
            )
        obj = obj.asformat("coo")
    elif not isinstance(obj, pydata_sparse.COO):
        raise TypeError(
            f"Expected pydata/sparse.COO or GCXS, got {type(obj).__name__}."
        )

    if dtype is not None:
        obj = obj.astype(dtype, copy=copy is not False)

    return from_parts_coo(obj.coords, obj.data, obj.shape, device=device)


def from_parts_csr(data, indices, indptr, shape, *, device=None) -> FiberTensor:
    """Construct a FiberTensor from CSR parts."""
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
    """Construct a FiberTensor from COO parts."""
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


def asarray(obj: Any, /, *, dtype=None, device=None, copy=None) -> Tensor:
    explicit_device = device is not None
    device = normalize_device(device)

    if isinstance(obj, Scalar):
        if copy is True or (explicit_device and obj.device != device):
            tensor = Scalar(obj.val, fill_value=obj.fill_value, device=device)
        else:
            tensor = obj
    elif isinstance(obj, BufferizedNDArray):
        if copy is True:
            tensor = BufferizedNDArray.from_numpy(
                obj.to_numpy(), fill_value=obj.fill_value, device=device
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
    elif isinstance(obj, (pydata_sparse.COO, pydata_sparse.GCXS)):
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

    return tensor.to_device(device) if explicit_device else tensor
