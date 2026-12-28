from __future__ import annotations

import builtins
import math
import operator
from abc import abstractmethod
from copy import copy
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from finch import finch_assembly as asm
from finch import finch_notation as ntn
from finch.algebra import (
    AbstractFill,
    AbstractFillFType,
    DynamicFill,
    FType,
    ImmutableStructFType,
    MutableStructFType,
    StaticFill,
    StaticFillFType,
    TupleFType,
    as_fill,
    ffuncs,
    ftype,
    is_dynamic,
    resolve_fill,
)
from finch.compile import looplets as lplt
from finch.compile.lower import FinchTensorFType
from finch.finch_assembly import parse_assembly

from .level import LevelFType
from .override_tensor import OverrideTensor
from .scalar import Scalar
from .traits import (
    Blocked,
    Dense,
    FormatProperty,
    Repeated,
)


def _shape_size(shape: tuple) -> int:
    return int(np.prod(shape, dtype=np.intp)) if shape else 1


def _call(op, *args) -> ntn.Call:
    """Call `op` on index expressions, where Python ints are literals."""
    return ntn.Call(
        ntn.L(op),
        tuple(
            ntn.L(np.intp(x)) if isinstance(x, int | np.integer) else x for x in args
        ),
    )


def _lower_flat_index(idxs, shape):
    """The expression of the row-major position of `idxs`."""
    flat = ntn.L(np.intp(0))
    for idx, dim in zip(idxs, shape, strict=True):
        flat = _call(ffuncs.add, _call(ffuncs.mul, flat, dim), idx)
    return flat


def _interval(inside, outside, start=None, stop=None) -> lplt.Looplet:
    """`inside` on `start:stop`, and `outside` elsewhere. None is unbounded."""
    looplet = inside
    if stop is not None:
        looplet = lplt.Sequence(
            head=lambda ctx, idx: inside,
            split=lambda ctx, ext: stop,
            tail=lambda ctx, idx: outside,
        )
    if start is None:
        return looplet
    return lplt.Sequence(
        head=lambda ctx, idx: outside,
        split=lambda ctx, ext: start,
        tail=lambda ctx, idx: looplet,
    )


@dataclass(frozen=True, eq=False)
class ImplicitTensorFType(FinchTensorFType, MutableStructFType):
    """
    The ftype of a tensor that computes its values instead of storing them.
    """

    _fill_type: AbstractFillFType
    _element_type: FType
    _shape_type: tuple[FType, ...]

    @abstractmethod
    def unfurl_dim(self, ctx, tns: ntn.Fiber, ext) -> lplt.Looplet:
        """The looplet of the dimension after those indexed by `tns.idxs`."""

    @property
    def fill_type(self) -> AbstractFillFType:
        return self._fill_type

    @property
    def element_type(self) -> FType:
        return self._element_type

    @property
    def shape_type(self):
        return self._shape_type

    def with_fill(self, fill_type: AbstractFillFType):
        return replace(self, _fill_type=fill_type)

    def from_numpy(self, arr):
        raise NotImplementedError

    def __call__(self, val: Any):
        raise NotImplementedError(
            f"Tensor conversion not yet implemented for {type(self).__name__}"
        )

    @property
    def struct_fields(self):
        fields: list[tuple[str, FType]] = [
            ("shape", TupleFType.from_tuple(self.shape_type))
        ]
        if is_dynamic(self.fill_type):
            fields.append(("fill", self.element_type))
        return fields

    def struct_getattr(self, obj, attr):
        return obj.fill_value if attr == "fill" else getattr(obj, attr)

    def struct_setattr(self, obj, attr, value):
        # Kernels only change the shape.
        if attr == "shape":
            obj._shape = tuple(
                type(old)(dim) for old, dim in zip(obj._shape, value, strict=True)
            )

    def from_fields(self, shape, fill=None):
        if is_dynamic(self.fill_type):
            static = self.with_fill(StaticFillFType(fill))
            return static.construct(shape).with_fill(self.fill_type(fill))
        return self.construct(shape)

    @property
    def lvl_t(self):
        return ImplicitLevelFType(self)

    def get_child_type(self, attr):
        if attr != "lvl":
            raise TypeError(f"{self} does not support child {attr!r}")
        return self.lvl_t

    def get_child(self, obj, attr):
        self.get_child_type(attr)
        return obj

    def dims(self, obj) -> tuple[ntn.Value, ...]:
        shape = asm.GetAttr(obj, asm.Literal("shape"))
        return tuple(
            ntn.Value(asm.GetAttr(shape, asm.Literal(f"element_{r}")), dim_t)
            for r, dim_t in enumerate(self.shape_type)
        )

    def fill(self, obj) -> ntn.NotationExpression:
        match self.fill_type:
            case StaticFillFType() as fill_type:
                return ntn.Literal(fill_type.value)
        return ntn.Value(asm.GetAttr(obj, asm.Literal("fill")), self.element_type)

    def lower_dim(self, ctx, lvl, r):
        return self.lvl_t.level_lower_dim(ctx, ctx(lvl.lvl), r)

    def lower_fill(self, ctx, lvl):
        return ctx(self.fill(ctx(lvl)))

    def lower_unwrap(self, ctx, lvl):
        if self.ndim:
            raise NotImplementedError(f"Unfurl a {self} before reading it")
        return self.lower_fill(ctx, lvl)

    def lower_increment(self, ctx, lvl, op, val):
        raise NotImplementedError(f"Cannot update a {self}")

    def lower_declare(self, ctx, lvl, init, op, shape):
        raise NotImplementedError(f"Cannot declare a {self}")

    def lower_freeze(self, ctx, tns, op):
        return tns

    def lower_thaw(self, ctx, tns, op):
        return tns

    def unfurl(self, ctx, tns, ext, mode, proto):
        return self.unfurl_dim(ctx, ctx.resolve(tns), ext)


@dataclass(frozen=True, eq=False)
class IndexTensorFType(ImplicitTensorFType):
    def __init__(
        self,
        _element_type: FType | type = np.intp,
        _shape_type: tuple[FType | type, ...] = (),
        _fill_type: AbstractFillFType | None = None,
    ):
        # Frozen dataclass: fields have to be set through `object`.
        object.__setattr__(self, "_element_type", ftype(_element_type))
        object.__setattr__(
            self, "_shape_type", tuple(ftype(dim_t) for dim_t in _shape_type)
        )
        object.__setattr__(
            self,
            "_fill_type",
            StaticFillFType(self._element_type(0))
            if _fill_type is None
            else _fill_type,
        )

    @property
    def struct_name(self):
        return "IndexTensor"

    def unfurl_dim(self, ctx, tns, ext):
        if len(tns.idxs) < self.ndim - 1:
            return lplt.Lookup(
                lambda ctx, idx: lplt.Run(
                    replace(
                        tns,
                        lvl=ntn.Child(tns.lvl),
                        idxs=(*tns.idxs, idx),
                    )
                )
            )
        dims = self.dims(ctx(tns))

        def position(ctx, idx):
            flat = _lower_flat_index((*tns.idxs, idx), dims)
            return lplt.Run(ntn.Full(_call(ffuncs.astype(self.element_type), flat)))

        return lplt.Lookup(position)

    @property
    def level_format_properties(self) -> list[FormatProperty]:
        return [Dense(tuple(range(n + 1))) for n in range(self.ndim)]

    def __eq__(self, other):
        if not isinstance(other, IndexTensorFType):
            return False
        return (
            self.fill_type == other.fill_type
            and self._element_type == other._element_type
            and self._shape_type == other._shape_type
        )

    def __hash__(self):
        return hash((self.fill_type, self._element_type, self._shape_type))

    def construct(self, shape: tuple) -> IndexTensor:
        return IndexTensor(shape, self.element_type)


@dataclass(frozen=True, eq=False)
class FillTensorFType(ImplicitTensorFType):
    @property
    def struct_name(self):
        return "FillTensor"

    def unfurl_dim(self, ctx, tns, ext):
        obj = ctx(tns)
        return lplt.Run(ntn.Full(self.fill(obj), self.dims(obj)[len(tns.idxs) + 1 :]))

    @property
    def level_format_properties(self) -> list[FormatProperty]:
        return [Dense(tuple(range(n + 1))) for n in range(self.ndim)] + [
            Repeated(tuple(range(n)), (n,)) for n in range(self.ndim)
        ]

    def __eq__(self, other):
        if not isinstance(other, FillTensorFType):
            return False
        return (
            self._fill_type == other._fill_type
            and self._element_type == other._element_type
            and self._shape_type == other._shape_type
        )

    def __hash__(self):
        return hash((self._fill_type, self._element_type, self._shape_type))

    def construct(self, shape: tuple) -> FillTensor:
        return FillTensor(shape, resolve_fill(self._fill_type))


class FillTensor(OverrideTensor):
    """
    A tensor that has a specific shape but contains no actual data.
    Used primarily for broadcasting operations where a tensor of a specific
    shape is needed but the values are irrelevant.
    """

    def with_fill(self, fill_value: AbstractFill) -> FillTensor:
        return FillTensor(self._shape, fill_value)

    def __init__(self, shape, fill_value):
        self._shape = shape
        self._fill = as_fill(fill_value)

    def __getitem__(self, idxs):
        return Scalar(self._fill.value, fill_value=self._fill)

    def item(self):
        if self.ndim != 0:
            raise ValueError("Cannot convert non-scalar tensor to Python scalar.")
        return self._fill.value

    def to_numpy(self):
        return np.full(self.shape, self.fill_value, np_dtype(self.element_type))

    def to_scipy(self):
        raise NotImplementedError(f"{type(self).__name__} does not support to_scipy.")

    @property
    def shape(self):
        return self._shape

    @property
    def fill_value(self) -> Any:
        """Default fill value."""
        return self._fill.value

    @property
    def element_type(self) -> FType:
        """Data type of the tensor's elements."""
        return self.ftype.element_type

    @property
    def shape_type(self) -> tuple[FType, ...]:
        """Shape type of the tensor."""
        return self.ftype.shape_type

    @property
    def ftype(self):
        return FillTensorFType(
            self._fill.ftype,
            self._fill.element_type,
            tuple(ftype(dim) for dim in self.shape),
        )


class IndexTensor(OverrideTensor):
    """
    A tensor that has a specific shape and returns the linear (flattened) index used
    to access it.
    """

    def __init__(
        self,
        shape,
        element_type: FType | type = np.intp,
        fill_value: AbstractFill | None = None,
    ):
        self._shape = tuple(shape)
        self._element_type = ftype(element_type)
        self._fill = fill_value

    def with_fill(self, fill_value: AbstractFill) -> IndexTensor:
        return IndexTensor(self._shape, self._element_type, fill_value)

    def __getitem__(self, idxs):
        if self.ndim == 0 and idxs in ((), Ellipsis, (...,)):
            return Scalar(self.fill_value, fill_value=self.fill_value)
        if not isinstance(idxs, tuple):
            idxs = (idxs,)
        idxs = tuple(idx for idx in idxs if idx is not Ellipsis)
        if len(idxs) != self.ndim:
            raise IndexError("Incorrect number of indices for IndexTensor.")
        flat_index = 0
        for idx, dim in zip(idxs, self.shape, strict=True):
            flat_index = flat_index * dim + idx
        flat_index = self._element_type(flat_index)
        return Scalar(flat_index, fill_value=self.fill_value)

    def item(self):
        if self.ndim != 0:
            raise ValueError("Cannot convert non-scalar tensor to Python scalar.")
        return self.fill_value

    def to_numpy(self):
        if self.ndim == 0:
            return np.asarray(self.fill_value)
        size = _shape_size(self.shape)
        return np.arange(size, dtype=np_dtype(self.element_type)).reshape(self.shape)

    def to_scipy(self):
        raise NotImplementedError(f"{type(self).__name__} does not support to_scipy.")

    @property
    def shape(self):
        return self._shape

    @property
    def fill_value(self) -> Any:
        """Default fill value."""
        return resolve_fill(self.ftype.fill_type, self._fill).value

    @property
    def element_type(self) -> FType:
        """Data type of the tensor's elements."""
        return self.ftype.element_type

    @property
    def shape_type(self) -> tuple[FType, ...]:
        """Shape type of the tensor."""
        return self.ftype.shape_type

    @property
    def ftype(self):
        return IndexTensorFType(
            self._element_type,
            tuple(ftype(dim) for dim in self.shape),
            None if self._fill is None else self._fill.ftype,
        )


@dataclass(frozen=True, eq=False)
class PatternTensorFType(ImplicitTensorFType):
    _pattern_value: Any
    _tensor_type: type[PatternTensor]
    _constructor_kwargs: tuple[tuple[str, Any], ...]

    @property
    def struct_name(self):
        return self._tensor_type.__name__

    def lower_unwrap(self, ctx, lvl):
        if self.ndim == 0 and self.construct(()).contains():
            return asm.Literal(self._pattern_value)
        return super().lower_unwrap(ctx, lvl)

    def unfurl_dim(self, ctx, tns, ext):
        obj = ctx(tns)
        dims = self.dims(obj)
        nind = len(tns.idxs)
        inside: lplt.Looplet
        if nind == self.ndim - 1:
            inside = lplt.Run(ntn.Full(ntn.Literal(self._pattern_value)))
        else:
            inside = lplt.Lookup(
                lambda ctx, idx: lplt.Run(
                    replace(
                        tns,
                        lvl=ntn.Child(tns.lvl),
                        idxs=(*tns.idxs, idx),
                    )
                )
            )
        return self.unfurl_pattern(
            ctx,
            ext,
            inside,
            lplt.Run(ntn.Full(self.fill(obj), dims[nind + 1 :])),
            tns.idxs,
            dims,
            **dict(self._constructor_kwargs),
        )

    def unfurl_pattern(
        self, ctx, ext, inside, outside, idxs, shape, **kwargs
    ) -> lplt.Looplet:
        """
        The looplet of the dimension after those indexed by `idxs`, made of the
        looplets `inside` where the pattern may hold, and `outside` elsewhere.
        `kwargs` are the constructor's. By default, the pattern holds on an
        interval of the innermost dimension.
        """
        if len(idxs) < len(shape) - 1:
            return inside
        return _interval(inside, outside, *self.bounds(idxs, shape, **kwargs))

    def bounds(self, idxs, shape, **kwargs) -> tuple:
        """The start and stop of the pattern within the innermost dimension."""
        raise NotImplementedError(
            f"{self._tensor_type.__name__} does not support compilation"
        )

    @property
    def level_format_properties(self) -> list[FormatProperty]:
        return self._tensor_type._level_format_properties(self.ndim)

    def default_protocols(self):
        # A pattern is looked up in its outer dimensions, and walked in its
        # innermost one.
        return (ntn.Follow(),) * (self.ndim - 1) + (ntn.Walk(),) if self.ndim else ()

    def protocols(self):
        return tuple((proto,) for proto in self.default_protocols())

    def __eq__(self, other):
        match other:
            case PatternTensorFType(
                _fill_type=fill_type,
                _pattern_value=pattern_value,
                _element_type=element_type,
                _shape_type=shape_type,
                _tensor_type=tensor_type,
                _constructor_kwargs=constructor_kwargs,
            ):
                return (
                    self._fill_type == fill_type
                    and builtins.bool(
                        np.all(ffuncs.same(self._pattern_value, pattern_value))
                    )
                    and self._element_type == element_type
                    and self._shape_type == shape_type
                    and self._tensor_type == tensor_type
                    and self._constructor_kwargs == constructor_kwargs
                )
            case _:
                return False

    def __hash__(self):
        return hash(
            (
                self._fill_type,
                ffuncs.canonical(self._pattern_value),
                self._element_type,
                self._shape_type,
                self._tensor_type,
                self._constructor_kwargs,
            )
        )

    def construct(self, shape: tuple) -> PatternTensor:
        return self._tensor_type(
            shape,
            dtype=self.element_type,
            **dict(self._constructor_kwargs),
        )


class PatternTensor(OverrideTensor):
    _ftype: type[PatternTensorFType] = PatternTensorFType

    def __init__(
        self,
        shape,
        *,
        ndim: int = 2,
        dtype=None,
        default_dtype=np.float64,
        fill_value=0,
        pattern_value=1,
        **constructor_kwargs,
    ):
        if isinstance(shape, int | np.integer):
            shape = (shape,) * ndim
        self._shape = tuple(int(d) for d in shape)
        if len(self._shape) != ndim:
            raise ValueError(f"Expected a {ndim}D shape, got {self._shape}")
        self._element_type = ftype(dtype if dtype is not None else default_dtype)
        fill = as_fill(fill_value)
        coerced = self._element_type(fill.value)
        self._fill_value: AbstractFill = (
            DynamicFill(coerced, self._element_type)
            if is_dynamic(fill)
            else StaticFill(coerced)
        )
        self._pattern_value = self._element_type(pattern_value)
        self._constructor_kwargs = tuple(constructor_kwargs.items())

    def with_fill(self, fill_value: AbstractFill) -> PatternTensor:
        clone = copy(self)
        clone._fill_value = fill_value
        return clone

    def __getitem__(self, idxs):
        if not isinstance(idxs, tuple):
            idxs = (idxs,)
        if len(idxs) != self.ndim:
            raise ValueError(f"{type(self).__name__} requires one index per dimension.")
        val = self._pattern_value if self.contains(*idxs) else self._fill_value.value
        return Scalar(val, fill_value=self._fill_value)

    def contains(self, *idxs) -> bool:
        raise NotImplementedError

    @classmethod
    def _level_format_properties(cls, ndim: int) -> list[FormatProperty]:
        return []

    def item(self):
        raise ValueError("Cannot convert non-scalar tensor to Python scalar.")

    def to_numpy(self):
        contains = np.vectorize(self.contains, otypes=[np.bool_])
        mask = contains(*np.indices(self.shape))
        return np.where(mask, self._pattern_value, self.fill_value)

    def to_scipy(self):
        raise NotImplementedError(f"{type(self).__name__} does not support to_scipy.")

    @property
    def shape(self):
        return self._shape

    @property
    def fill_value(self) -> Any:
        return self._fill_value.value

    @property
    def element_type(self) -> FType:
        return self.ftype.element_type

    @property
    def shape_type(self) -> tuple[FType, ...]:
        return self.ftype.shape_type

    @property
    def ftype(self):
        return self._ftype(
            self._fill_value.ftype,
            self._element_type,
            (ftype(np.intp),) * len(self.shape),
            self._pattern_value,
            type(self),
            self._constructor_kwargs,
        )


class ReshapeMaskTensorFType(PatternTensorFType):
    def unfurl_pattern(
        self, ctx, ext, inside, outside, idxs, shape, *, old_shape, new_shape
    ):
        # The old indices are looked up, and then each new index is known.
        old_ndim = len(old_shape)
        if len(idxs) < old_ndim:
            return inside
        r = len(idxs) - old_ndim
        # An empty mask has empty loops, so its strides only have to be nonzero.
        stride = max(_shape_size(new_shape[r + 1 :]), 1)
        idx = _lower_flat_index(idxs[:old_ndim], old_shape)
        if r > 0:
            idx = _call(
                ffuncs.sub,
                idx,
                _call(
                    ffuncs.mul,
                    _lower_flat_index(idxs[old_ndim:], new_shape[:r]),
                    stride * new_shape[r],
                ),
            )
        if stride > 1:
            idx = _call(ffuncs.floordiv, idx, stride)
        return _interval(inside, outside, idx, _call(ffuncs.add, idx, 1))


class ReshapeMaskTensor(PatternTensor):
    _ftype = ReshapeMaskTensorFType

    def __init__(self, shape, new_shape=None, *, old_shape=None, dtype=None):
        if old_shape is None:
            if new_shape is None:
                raise TypeError("new_shape is required")
            old_shape = shape
            shape = (*tuple(old_shape), *tuple(new_shape))
        elif new_shape is None:
            raise TypeError("new_shape is required")

        self._old_shape = tuple(old_shape)
        self._new_shape = tuple(new_shape)
        if _shape_size(self._old_shape) != _shape_size(self._new_shape):
            raise ValueError(
                f"Cannot reshape array of size {_shape_size(self._old_shape)} "
                f"into shape {self._new_shape}"
            )
        self._old_ndim = len(self._old_shape)
        super().__init__(
            shape,
            ndim=self._old_ndim + len(self._new_shape),
            dtype=dtype,
            default_dtype=np.bool_,
            fill_value=False,
            pattern_value=True,
            old_shape=self._old_shape,
            new_shape=self._new_shape,
        )

    @staticmethod
    def _flat_index(idxs, shape) -> int:
        flat_index = 0
        for idx, dim in zip(idxs, shape, strict=True):
            flat_index = flat_index * dim + idx
        return flat_index

    def contains(self, *idxs) -> bool:
        old_idxs = idxs[: self._old_ndim]
        new_idxs = idxs[self._old_ndim :]
        return self._flat_index(old_idxs, self._old_shape) == self._flat_index(
            new_idxs,
            self._new_shape,
        )


@dataclass(unsafe_hash=True)
class ImplicitLevelFType(LevelFType, ImmutableStructFType):
    """The dimensions of an implicit tensor from `nind` on."""

    tns: ImplicitTensorFType
    nind: int = 0

    @property
    def struct_name(self):
        return "ImplicitLevel"

    @property
    def struct_fields(self):
        return [("tns", self.tns)]

    def from_fields(self, tns):
        raise NotImplementedError("An implicit level is a view of its tensor")

    def construct(self, shape, *, pos):
        raise NotImplementedError("An implicit level is a view of its tensor")

    def level_get_child_type(self, attr):
        if attr != "lvl" or self.ndim == 0:
            raise TypeError(f"{self} does not support child {attr!r}")
        return self.lvl_t

    def level_get_child(self, obj, attr):
        self.level_get_child_type(attr)
        return obj

    @property
    def lvl_t(self):
        return ImplicitLevelFType(self.tns, self.nind + 1)

    @property
    def ndim(self):
        return self.tns.ndim - self.nind

    @property
    def shape_type(self):
        return self.tns.shape_type[self.nind :]

    @property
    def fill_type(self):
        return self.tns.fill_type

    @property
    def element_type(self):
        return self.tns.element_type

    @property
    def position_type(self):
        return ftype(np.intp)

    @property
    def buffer_type(self):
        raise NotImplementedError("An implicit level has no buffer")

    @property
    def buffer_factory(self):
        raise NotImplementedError("An implicit level has no buffer")

    def level_format_properties(self, n):
        raise NotImplementedError

    def level_cost(self, fields, stats, stats_factory, num_pos, lvl):
        raise NotImplementedError

    def level_lower_declare(self, ctx, lvl, init, op, shape, pos):
        raise NotImplementedError("Declare the owning tensor instead")

    def level_lower_freeze(self, ctx, lvl, op, pos):
        return lvl

    def level_lower_thaw(self, ctx, lvl, op, pos):
        return lvl

    def level_lower_dim(self, ctx, lvl, r):
        return ctx(self.tns.dims(lvl)[self.nind + r])

    def level_lower_unwrap(self, ctx, lvl, pos):
        raise NotImplementedError("Unfurl an implicit level before reading it")

    def level_lower_increment(self, ctx, lvl, op, val, pos):
        raise NotImplementedError("Cannot update an implicit level")

    def level_unfurl(self, ctx, lvl, ext, mode, proto, pos):
        return self.tns.unfurl_dim(ctx, lvl, ext)


class EyeTensorFType(PatternTensorFType):
    """
    The selects of a loop nest are eyes, which a kernel declares to give them
    the extents of its loops.
    """

    def bounds(self, idxs, shape, *, k):
        diag = _call(ffuncs.add, idxs[0], k)
        return diag, _call(ffuncs.add, diag, 1)

    def lower_declare(self, ctx, lvl, init, op, shape):
        if is_dynamic(self.fill_type):
            raise NotImplementedError(f"Cannot declare the dynamic fill of a {self}")
        shape = tuple(
            dim
            if dim.result_type == dim_t
            else asm.Call(asm.Literal(ffuncs.astype(dim_t)), (dim,))
            for dim, dim_t in zip(shape, self.shape_type, strict=True)
        )
        ctx.exec(
            asm.SetAttr(
                ctx(lvl.lvl.root),
                asm.Literal("shape"),
                asm.Call(asm.Literal(ffuncs.make_tuple), shape),
            )
        )


class EyeTensor(PatternTensor):
    _ftype = EyeTensorFType

    def __init__(self, shape, *, k: int = 0, dtype=None):
        self._k = k
        super().__init__(shape, dtype=dtype, k=self._k)

    def contains(self, i, j) -> bool:
        return j - i == self._k

    def declare(self, init, op, shape):
        self._shape = tuple(int(dim) for dim in shape)
        return self


class UpperTriangleTensorFType(PatternTensorFType):
    def bounds(self, idxs, shape, *, k):
        return _call(ffuncs.add, idxs[0], k), None


class UpperTriangleTensor(PatternTensor):
    _ftype = UpperTriangleTensorFType

    def __init__(self, shape, *, k: int = 0, dtype=None):
        self._k = k
        super().__init__(shape, dtype=dtype, k=self._k)

    @classmethod
    def _level_format_properties(cls, ndim: int) -> list[FormatProperty]:
        return [Blocked((0,), (1,)), Blocked((1,), (0,))]

    def contains(self, i, j) -> bool:
        return j - i >= self._k


class LowerTriangleTensorFType(PatternTensorFType):
    def bounds(self, idxs, shape, *, k):
        return None, _call(ffuncs.add, idxs[0], k + 1)


class LowerTriangleTensor(PatternTensor):
    _ftype = LowerTriangleTensorFType

    def __init__(self, shape, *, k: int = 0, dtype=None):
        self._k = k
        super().__init__(shape, dtype=dtype, k=self._k)

    @classmethod
    def _level_format_properties(cls, ndim: int) -> list[FormatProperty]:
        return [Blocked((0,), (1,)), Blocked((1,), (0,))]

    def contains(self, i, j) -> bool:
        return j - i <= self._k


class PairSumTensorFType(PatternTensorFType):
    def bounds(self, idxs, shape):
        start = _call(ffuncs.mul, idxs[0], 2)
        return start, _call(ffuncs.add, start, 2)


class PairSumTensor(PatternTensor):
    _ftype = PairSumTensorFType

    def __init__(self, shape, *, dtype=None):
        super().__init__(shape, dtype=dtype)

    @classmethod
    def _level_format_properties(cls, ndim: int) -> list[FormatProperty]:
        return [Blocked((0,), (1,))]

    def contains(self, i, j) -> bool:
        return j == i * 2 or j == i * 2 + 1


class PairCarryTensorFType(PatternTensorFType):
    def bounds(self, idxs, shape):
        pair = _call(ffuncs.floordiv, _call(ffuncs.sub, idxs[0], 1), 2)
        return pair, _call(ffuncs.add, pair, 1)


class PairCarryTensor(PatternTensor):
    _ftype = PairCarryTensorFType

    def __init__(self, shape, *, dtype=None):
        super().__init__(shape, dtype=dtype)

    @classmethod
    def _level_format_properties(cls, ndim: int) -> list[FormatProperty]:
        return [Blocked((1,), (0,))]

    def contains(self, i, j) -> bool:
        return i > 0 and j == (i - 1) // 2


class ReverseTensorFType(PatternTensorFType):
    def bounds(self, idxs, shape):
        stop = _call(ffuncs.sub, shape[1], idxs[0])
        return _call(ffuncs.sub, stop, 1), stop


class ReverseTensor(PatternTensor):
    _ftype = ReverseTensorFType

    def __init__(self, shape, *, dtype=None):
        super().__init__(shape, dtype=dtype)

    def contains(self, i, j) -> bool:
        return j == self.shape[1] - i - 1


class RollTensorFType(PatternTensorFType):
    def bounds(self, idxs, shape, *, k):
        # Clamp the axis size, as an empty axis still evaluates its bounds.
        axis_size = _call(ffuncs.max, shape[1], 1)
        start = _call(ffuncs.mod, _call(ffuncs.sub, idxs[0], k), axis_size)
        return start, _call(ffuncs.add, start, 1)


class RollTensor(PatternTensor):
    _ftype = RollTensorFType

    def __init__(self, shape, *, k: int = 0, dtype=None):
        self._k = k
        super().__init__(shape, dtype=dtype, k=self._k)

    def contains(self, i, j) -> bool:
        axis_size = self.shape[1]
        return axis_size > 0 and j == (i - self._k) % axis_size


class RepeatTensorFType(PatternTensorFType):
    def bounds(self, idxs, shape, *, k):
        k = max(k, 0)
        start = _call(ffuncs.mul, idxs[0], k)
        return start, _call(ffuncs.add, start, k)


class RepeatTensor(PatternTensor):
    """Map each of ``n`` indices to ``k`` repeated indices.

    ``shape`` is ``(n, n * k)``, and row ``i`` holds the repeats ``j`` of ``i``,
    so that the efficient row-major traversal visits each index and then its
    repeats. For ``k <= 0``, all entries are false.
    """

    _ftype = RepeatTensorFType

    def __init__(self, shape, *, k: int = 0, dtype=None):
        self._k = k
        super().__init__(shape, dtype=dtype, k=self._k)

    @classmethod
    def _level_format_properties(cls, ndim: int) -> list[FormatProperty]:
        return [Blocked((0,), (1,)), Repeated((0,), (1,))]

    def contains(self, i, j) -> bool:
        return self._k > 0 and i == j // self._k


class ChunkMaskTensorFType(PatternTensorFType):
    def bounds(self, idxs, shape, *, b):
        start = _call(ffuncs.mul, idxs[0], b)
        return start, _call(ffuncs.add, start, b)


class ChunkMaskTensor(PatternTensor):
    """Map ``n`` indices to chunks of size ``b``.

    ``shape`` is ``(ceil(n / b), n)``, and row ``j`` holds the indices of chunk
    ``j``, so that the efficient row-major traversal visits each chunk and then
    its indices. The last chunk may be shorter.
    """

    _ftype = ChunkMaskTensorFType

    def __init__(self, shape, *, b: int, dtype=None):
        self._b = operator.index(b)
        if self._b <= 0:
            raise ValueError("b must be positive")
        super().__init__(
            shape,
            dtype=dtype,
            default_dtype=np.bool_,
            fill_value=False,
            pattern_value=True,
            b=self._b,
        )
        chunks, n = map(operator.index, self.shape)
        if n < 0:
            raise ValueError("n must be nonnegative")
        if chunks != (n + self._b - 1) // self._b:
            raise ValueError("shape[0] must equal ceil(shape[1] / b)")

    def contains(self, j, i) -> bool:
        return j == i // self._b


class SplitMaskTensorFType(PatternTensorFType):
    def bounds(self, idxs, shape):
        p, n = shape
        return tuple(
            _call(ffuncs.floordiv, _call(ffuncs.mul, n, j), p)
            for j in (idxs[0], _call(ffuncs.add, idxs[0], 1))
        )


class SplitMaskTensor(PatternTensor):
    """Partition ``n`` indices into ``p`` contiguous regions of nearly equal size.

    ``shape`` is ``(p, n)``, and row ``j`` covers ``n*j//p <= i < n*(j+1)//p``,
    so that the efficient row-major traversal visits each region and then its
    indices.
    """

    _ftype = SplitMaskTensorFType

    def __init__(self, shape, *, dtype=None):
        super().__init__(
            shape,
            dtype=dtype,
            default_dtype=np.bool_,
            fill_value=False,
            pattern_value=True,
        )
        p, n = map(operator.index, self.shape)
        if n < 0:
            raise ValueError("n must be nonnegative")
        if p <= 0:
            raise ValueError("shape[0] must be positive")

    def contains(self, j, i) -> bool:
        p, n = self.shape
        return n * j // p <= i < n * (j + 1) // p


def _randommask_mix(x: int) -> int:
    # Match Finch.jl's SplitMix64 arithmetic, including unsigned overflow.
    mask = (1 << 64) - 1
    x = (x + 0x9E3779B97F4A7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return x ^ (x >> 31)


def _randommask_uniform(h: int) -> float:
    return (h >> 11) * 2.0**-53


def _lower_randommask_mix(x: asm.Variable, val: asm.AssemblyExpression) -> asm.Block:
    """Assign `_randommask_mix(val)` to `x`."""
    xor = asm.Literal(ffuncs.xor)
    return parse_assembly(
        """finch
        x = val
        x = x + 11400714819323198485
        x = mul(xor(x, x >> 30), 13787848793156543929)
        x = mul(xor(x, x >> 27), 10723151780598845931)
        x = xor(x, x >> 31)
        """,
        {"x": x, "val": val, "xor": xor},
        position_type=np.uint64,
    )


class RandomMaskTensorFType(PatternTensorFType):
    def unfurl_pattern(self, ctx, ext, inside, outside, idxs, shape, *, p, seed):
        if len(idxs) < len(shape) - 1:
            return inside
        uint64 = ftype(np.uint64)
        row = asm.Variable(ctx.freshen("row_state"), uint64)
        state = asm.Variable(ctx.freshen("state"), uint64)

        def mix(ctx, x, prev, idx):
            coord = ctx.ctx(_call(ffuncs.astype(uint64), _call(ffuncs.add, idx, 1)))
            mixed = asm.Call(asm.Literal(ffuncs.xor), (prev, coord))
            return _lower_randommask_mix(x, mixed).bodies

        def mix_row(ctx, idx):
            init = asm.Assign(row, asm.Literal(np.uint64(_randommask_mix(seed))))
            mixes = (stmt for i in idxs for stmt in mix(ctx, row, row, i))
            return asm.Block((init, *mixes))

        def lookup(ctx, idx):
            for stmt in mix(ctx, state, row, idx):
                ctx.exec(stmt)
            # The uniform value of an integer is below p if the integer is below
            # the scaled p, which is exact.
            bits = asm.Call(
                asm.Literal(ffuncs.rshift), (state, asm.Literal(np.uint64(11)))
            )
            bound = asm.Literal(np.uint64(math.ceil(p * 2.0**53)))
            return lplt.Switch(
                asm.Call(asm.Literal(ffuncs.lt), (bits, bound)), inside, outside
            )

        return lplt.Thunk(preamble=mix_row, body=lambda ctx, ext: lplt.Lookup(lookup))


class RandomMaskTensor(PatternTensor):
    """A reproducible random mask with true probability ``p`` and no stored entries.

    ``shape`` may be an integer for a vector, or a tuple (including ``()``).
    An omitted ``seed`` draws one random 64-bit seed from ``rng`` (a new NumPy
    generator by default). Reads consume no randomness; a fixed seed and
    coordinates give the same value even if the shape changes.

    Like Finch.jl, indexed masks mix the seed, then each one-based coordinate
    from the first axis to the last, which is Finch.jl's order once the axes
    are reversed like other tensors. Scalar masks use the seed directly.
    The high 53 bits give a value in ``[0, 1)`` that is compared with ``p``.
    """

    _ftype = RandomMaskTensorFType

    def __init__(
        self,
        shape,
        p: float,
        *,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        dtype=None,
    ):
        if not 0 <= p <= 1:
            raise ValueError("p must lie in [0, 1]")
        if isinstance(shape, int | np.integer):
            shape = (shape,)
        shape = tuple(operator.index(dim) for dim in shape)
        if any(dim < 0 for dim in shape):
            raise ValueError("shape dimensions must be nonnegative")
        if any(dim > np.iinfo(np.intp).max for dim in shape):
            raise OverflowError("shape dimensions must fit in intp")
        self._p = float(p)
        if seed is None:
            if rng is None:
                rng = np.random.default_rng()
            self._seed = int(rng.integers(0, 1 << 64, dtype=np.uint64))
        else:
            self._seed = operator.index(seed)
        if not 0 <= self._seed < 1 << 64:
            raise ValueError("seed must lie in [0, 2**64 - 1]")
        super().__init__(
            shape,
            ndim=len(shape),
            dtype=dtype,
            default_dtype=np.bool_,
            fill_value=False,
            pattern_value=True,
            p=self._p,
            seed=self._seed,
        )

    def contains(self, *idxs) -> bool:
        if not idxs:
            return _randommask_uniform(self._seed) < self._p
        state = _randommask_mix(self._seed)
        for idx in idxs:
            state = _randommask_mix(state ^ (operator.index(idx) + 1))
        return _randommask_uniform(state) < self._p

    def item(self):
        if self.ndim != 0:
            raise ValueError("Cannot convert non-scalar tensor to Python scalar.")
        return self[()].item()


def _lower_merge_sort_is_left(i, n, p, k) -> ntn.Call:
    """The expression of `_is_left`, which is false for a negative `i`."""
    offset = k % p
    partner = _call(ffuncs.add, i, k)
    phase = _call(ffuncs.mod, _call(ffuncs.sub, i, offset), 2 * k)
    blocks = (_call(ffuncs.floordiv, x, 2 * p) for x in (i, partner))
    return ntn.Call(
        ntn.L(ffuncs.and_),
        (
            _call(ffuncs.lt, partner, n),
            _call(ffuncs.ge, i, offset),
            _call(ffuncs.lt, phase, k),
            _call(ffuncs.eq, *blocks),
        ),
    )


class OddEvenMergeSortPartnerMaskTensorFType(PatternTensorFType):
    def unfurl_pattern(self, ctx, ext, inside, outside, idxs, shape, *, p, k):
        if not idxs:
            return inside
        i, n = idxs[0], shape[1]
        intp = ftype(np.intp)
        partner = asm.Variable(ctx.freshen("partner"), intp)
        left, right = _call(ffuncs.add, i, k), _call(ffuncs.sub, i, k)

        def find_partner(ctx, idx):
            return asm.Block(
                (
                    asm.Assign(partner, ctx.ctx(_call(ffuncs.astype(intp), i))),
                    *(
                        asm.If(
                            ctx.ctx(_lower_merge_sort_is_left(start, n, p, k)),
                            asm.Block((asm.Assign(partner, ctx.ctx(other)),)),
                        )
                        for start, other in ((i, left), (right, right))
                    ),
                )
            )

        start = ntn.Value(partner, partner.result_type)
        interval = _interval(inside, outside, start, _call(ffuncs.add, start, 1))
        return lplt.Thunk(preamble=find_partner, body=lambda ctx, ext: interval)


class OddEvenMergeSortPartnerMaskTensor(PatternTensor):
    _ftype = OddEvenMergeSortPartnerMaskTensorFType

    def __init__(self, shape, *, p: int, k: int, dtype=None):
        self._p = p
        self._k = k
        super().__init__(
            shape,
            ndim=2,
            dtype=dtype,
            default_dtype=np.bool_,
            fill_value=False,
            pattern_value=True,
            p=self._p,
            k=self._k,
        )

    def _is_left(self, i) -> bool:
        axis_size = self.shape[1]
        offset = self._k % self._p
        return (
            i + self._k < axis_size
            and i >= offset
            and (i - offset) % (2 * self._k) < self._k
            and i // (2 * self._p) == (i + self._k) // (2 * self._p)
        )

    def _partner_index(self, i):
        if self._is_left(i):
            return i + self._k
        if i >= self._k and self._is_left(i - self._k):
            return i - self._k
        return i

    def contains(self, i, j) -> bool:
        return j == self._partner_index(i)


class OddEvenMergeSortLowerMaskTensorFType(PatternTensorFType):
    def unfurl_pattern(self, ctx, ext, inside, outside, idxs, shape, *, p, k):
        def lookup(ctx, idx):
            is_left = _lower_merge_sort_is_left(idx, shape[0], p, k)
            return lplt.Switch(ctx.ctx(is_left), inside, outside)

        return lplt.Lookup(lookup)


class OddEvenMergeSortLowerMaskTensor(PatternTensor):
    _ftype = OddEvenMergeSortLowerMaskTensorFType

    def __init__(self, shape, *, p: int, k: int, dtype=None):
        self._p = p
        self._k = k
        super().__init__(
            shape,
            ndim=1,
            dtype=dtype,
            default_dtype=np.bool_,
            fill_value=False,
            pattern_value=True,
            p=self._p,
            k=self._k,
        )

    def _is_left(self, i) -> bool:
        axis_size = self.shape[0]
        offset = self._k % self._p
        return (
            i + self._k < axis_size
            and i >= offset
            and (i - offset) % (2 * self._k) < self._k
            and i // (2 * self._p) == (i + self._k) // (2 * self._p)
        )

    def contains(self, i) -> bool:
        return self._is_left(i)


class OneHotMaskTensorFType(PatternTensorFType):
    def bounds(self, idxs, shape, *, index):
        return ntn.L(np.intp(index)), ntn.L(np.intp(index + 1))


class OneHotMaskTensor(PatternTensor):
    _ftype = OneHotMaskTensorFType

    def __init__(self, shape, *, index: int, dtype=None):
        self._index = operator.index(index)
        super().__init__(
            shape,
            ndim=1,
            dtype=dtype,
            default_dtype=np.bool_,
            fill_value=False,
            pattern_value=True,
            index=self._index,
        )

    def contains(self, i) -> bool:
        return i == self._index


class ParityMaskTensorFType(PatternTensorFType):
    def unfurl_pattern(self, ctx, ext, inside, outside, idxs, shape, *, parity):
        if parity not in (0, 1):
            return outside
        i = asm.Variable(ctx.freshen("i_parity"), ftype(np.intp))
        i_next = ntn.Value(i, i.result_type)

        def seek(ctx, ext):
            start = ext.get_start()
            offset = _call(ffuncs.mod, _call(ffuncs.sub, parity, start), 2)
            return asm.Assign(i, ctx.ctx(_call(ffuncs.add, start, offset)))

        return lplt.Stepper(
            seek=seek,
            preamble=lambda ctx: asm.Block(()),
            stop=lambda ctx: i_next,
            chunk=_interval(inside, outside, i_next),
            next=lambda ctx: asm.Assign(i, ctx.ctx(_call(ffuncs.add, i_next, 2))),
        )


class ParityMaskTensor(PatternTensor):
    _ftype = ParityMaskTensorFType

    def __init__(self, shape, *, parity: int = 0, dtype=None):
        self._parity = parity
        super().__init__(
            shape,
            ndim=1,
            dtype=dtype,
            default_dtype=np.bool_,
            fill_value=False,
            pattern_value=True,
            parity=self._parity,
        )

    def contains(self, i) -> bool:
        return i % 2 == self._parity
