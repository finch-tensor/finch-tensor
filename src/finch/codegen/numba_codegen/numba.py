from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from textwrap import dedent
from typing import Any

import numpy as np

import numba
import numba.core.types
from numba.experimental.jitclass.base import JitClassType

from finch import algebra
from finch import finch_assembly as asm
from finch.algebra import (
    DynamicFillError,
    FType,
    ImmutableStructFType,
    MutableStructFType,
    StructFType,
    TupleFType,
    ffuncs,
    fisinstance,
    is_dynamic,
    is_static,
    np_dtype,
)
from finch.algebra.ftypes import FDType
from finch.finch_assembly import BufferFType, nodes
from finch.symbolic import CompilerMode, Context, Namespace, ScopedDict, UnvalidatedForm
from finch.util.logging import LOG_BACKEND_NUMBA

from .stages import NumbaCode, NumbaLowerer

logger = logging.LoggerAdapter(logging.getLogger(__name__), extra=LOG_BACKEND_NUMBA)


# Cache for Numba structs
numba_structs: dict[Any, Any] = {}


@numba.njit
def resize_records(arr, new_length):
    # numpy.resize isn't supported on record arrays; new entries are left
    # uninitialized.
    out = np.empty(new_length, arr.dtype)
    for i in range(min(new_length, len(arr))):
        out[i] = arr[i]
    return out


numba_globals: dict[str, Any] = {
    "resize_if_smaller": numba.njit(ffuncs.resize_if_smaller._func),
    "resize_records": resize_records,
}


class NumbaOperator(ABC):
    @abstractmethod
    def numba_name(self) -> str: ...

    @abstractmethod
    def numba_function_call(self, val: Any, ctx: Any, *args: Any) -> Any: ...


class NumbaNAryOperator(NumbaOperator):
    def numba_function_call(self, val: Any, ctx: Any, *args: Any) -> Any:
        return numba_nary_function_call(self.numba_name(), ctx, *args)


class NumbaBinaryOperator(NumbaOperator):
    def numba_function_call(self, val: Any, ctx: Any, *args: Any) -> Any:
        return numba_binary_function_call(self.numba_name(), ctx, *args)


class NumbaUnaryOperator(NumbaOperator):
    def numba_function_call(self, val: Any, ctx: Any, *args: Any) -> Any:
        return numba_unary_function_call(self.numba_name(), ctx, *args)


def numba_function_name(op, ctx, *args: Any) -> str:
    match op:
        case ffuncs._AddFType():
            return "+"
        case ffuncs._MulFType():
            return "*"
        case ffuncs._SubFType():
            return "-"
        case ffuncs._TrueDivFType():
            return "/"
        case ffuncs._FloorDivFType():
            return "//"
        case ffuncs._ModFType():
            return "%"
        case ffuncs._PowFType():
            return "**"
        case ffuncs._LShiftFType():
            return "<<"
        case ffuncs._RShiftFType():
            return ">>"
        case ffuncs._AndFType():
            return "&"
        case ffuncs._XorFType():
            return "^"
        case ffuncs._OrFType():
            return "|"
        case ffuncs._NotFType():
            return "not "
        case ffuncs._InvertFType():
            return "~"
        case ffuncs._EqFType():
            return "=="
        case ffuncs._NeFType():
            return "!="
        case ffuncs._GtFType():
            return ">"
        case ffuncs._LtFType():
            return "<"
        case ffuncs._GeFType():
            return ">="
        case ffuncs._LeFType():
            return "<="
        case ffuncs._MinFType():
            return "min"
        case ffuncs._MaxFType():
            return "max"
        case ffuncs._ResizeIfSmallerFType():
            return "resize_if_smaller"
        case NumbaOperator():
            return op.numba_name()
        case _:
            raise TypeError(f"{op} has no Numba representation.")


def numba_nary_function_call(numba_name: str, ctx: Any, *args: Any) -> str:
    assert len(args) > 0
    if len(args) == 1:
        return f"({ctx(args[0])})"
    return f"({f' {numba_name} '.join(map(ctx, args))})"


def numba_binary_function_call(numba_name: str, ctx: Any, *args: Any) -> str:
    a, b = args
    return f"({ctx(a)} {numba_name} {ctx(b)})"


def numba_unary_function_call(numba_name: str, ctx: Any, *args: Any) -> str:
    return f"({numba_name}{ctx(args[0])})"


def numba_call_function_call(numba_name: str, ctx: Any, *args: Any) -> str:
    return f"{numba_name}({', '.join(map(ctx, args))})"


def numba_same(ctx, x, y):
    x, y = ctx.cache("same_x", x), ctx.cache("same_y", y)
    match x.result_type, y.result_type:
        case TupleFType() as x_type, TupleFType() as y_type:
            if x_type.struct_fieldnames != y_type.struct_fieldnames:
                return "False"
            comparisons = [
                numba_same(
                    ctx,
                    asm.GetAttr(x, asm.Literal(field)),
                    asm.GetAttr(y, asm.Literal(field)),
                )
                for field in x_type.struct_fieldnames
            ]
            return f"({' and '.join(comparisons)})" if comparisons else "True"
        case FDType(), FDType():
            a, b = ctx(x), ctx(y)
            return f"(({a} == {b}) or (({a} != {a}) and ({b} != {b})))"
        case _:
            raise NotImplementedError(
                f"Cannot compare {x.result_type} and {y.result_type}"
            )


def numba_function_call(op, ctx, *args: Any) -> str:
    op_type = op.result_type
    match op_type:
        case ffuncs._CastFType(dtype=dtype):
            return f"{ctx.full_name(np_dtype(dtype).type)}({ctx(args[0])})"
        case asm.AssemblyKernelFType():
            op_type.return_type(*(arg.result_type for arg in args))
            return f"{ctx(op)}({', '.join(ctx(arg) for arg in args)})"
        case ffuncs._IdentityFType() | ffuncs._FirstArgFType():
            return ctx(args[0])
        case ffuncs._OverwriteFType():
            return ctx(args[1])
        case ffuncs._InitWriteFType(fill_type=fill):
            if is_dynamic(fill) and isinstance(op, asm.Literal):
                raise DynamicFillError(
                    "Pass a dynamic init_write as a runtime operator"
                )
            return ctx(args[1])
        case ffuncs._SameFType():
            return numba_same(ctx, *args)
        case ffuncs._ChooseFType(fill_type=fill):
            if is_dynamic(fill) and isinstance(op, asm.Literal):
                raise DynamicFillError("Pass a dynamic choose as a runtime operator")
            value = ctx.cache(
                "fill",
                asm.Literal(fill.value)
                if is_static(fill)
                else asm.GetAttr(op, asm.Literal("fill_value")),
            )
            args = tuple(ctx.cache("choice", arg) for arg in args)
            result = ctx(value)
            for arg in reversed(args):
                result = f"({result} if {numba_same(ctx, arg, value)} else {ctx(arg)})"
            return result
        case ffuncs._WhereFType():
            condition, x1, x2 = args
            return f"({ctx(x1)} if {ctx(condition)} else {ctx(x2)})"
        case ffuncs._MakeTupleFType():
            return f"({','.join([ctx(arg) for arg in args])},)" if args else "()"
        case ffuncs._LastFType():
            (arg,) = args
            if not isinstance(arg.result_type, TupleFType):
                raise TypeError(f"Expected tuple type, got: {arg.result_type}")
            return f"{ctx(arg)}[{len(arg.result_type.struct_fieldtypes) - 1}]"
        case ffuncs._MinByFType() | ffuncs._MaxByFType():
            a, b = (ctx.cache("by_a", args[0]), ctx.cache("by_b", args[1]))
            if not isinstance(a.result_type, TupleFType):
                raise TypeError(f"Expected tuple type, got: {a.result_type}")
            a_code, b_code = ctx(a), ctx(b)
            comparator = "<" if op_type == ffuncs.minby.ftype else ">"
            tie_comparator = "<=" if op_type == ffuncs.minby.ftype else ">="
            last_index = len(a.result_type.struct_fieldtypes) - 1
            return (
                f"({a_code} if "
                f"(({a_code}[0] {comparator} {b_code}[0]) or "
                f"(({a_code}[0] == {b_code}[0]) and "
                f"({a_code}[{last_index}] {tie_comparator} "
                f"{b_code}[{last_index}]))) "
                f"else {b_code})"
            )
        case NumbaOperator():
            return op_type.numba_function_call(op, ctx, *args)

    numba_name = numba_function_name(op_type, ctx, *args)
    match op_type:
        case (
            ffuncs._AddFType()
            | ffuncs._MulFType()
            | ffuncs._AndFType()
            | ffuncs._XorFType()
            | ffuncs._OrFType()
        ):
            return numba_nary_function_call(numba_name, ctx, *args)
        case (
            ffuncs._SubFType()
            | ffuncs._TrueDivFType()
            | ffuncs._FloorDivFType()
            | ffuncs._ModFType()
            | ffuncs._PowFType()
            | ffuncs._LShiftFType()
            | ffuncs._RShiftFType()
            | ffuncs._EqFType()
            | ffuncs._NeFType()
            | ffuncs._GtFType()
            | ffuncs._LtFType()
            | ffuncs._GeFType()
            | ffuncs._LeFType()
        ):
            return numba_binary_function_call(numba_name, ctx, *args)
        case ffuncs._NotFType() | ffuncs._InvertFType():
            return numba_unary_function_call(numba_name, ctx, *args)
        case ffuncs._MinFType() | ffuncs._MaxFType() | ffuncs._ResizeIfSmallerFType():
            return numba_call_function_call(numba_name, ctx, *args)
        case _:
            raise TypeError(f"{op} has no Numba representation.")


class NumbaArgumentFType(FType, ABC):
    @abstractmethod
    def numba_type(self) -> Any:
        """
        Return a Numba-compatible type for this ftype.
        """
        ...

    @abstractmethod
    def serialize_to_numba(self, obj):
        """
        Return a Numba-compatible object to be used in place of this argument
        for the Numba backend.
        """
        ...

    @abstractmethod
    def deserialize_from_numba(self, obj, numba_buffer):
        """
        Return an object from Numba returned value.
        """
        ...

    @abstractmethod
    def construct_from_numba(self, numba_buffer):
        """
        Construct and return an object from Numba returned value.
        """
        ...


def numba_type(t: FType) -> Any:
    """
    Returns the Numba type/ftype after serialization.

    Args:
        t: The Python type/ftype.

    Returns:
        The corresponding Numba type.
    """
    match t:
        case asm.AssemblyKernelFType():
            return object
        case NumbaArgumentFType():
            return t.numba_type()
        case algebra.ftypes.FDTypeNumpy():
            return numba.from_dtype(t.dtype)
        case algebra.ftypes.FDTypeBuiltin():
            return t.type
        case TupleFType() | ImmutableStructFType():
            return tuple
        case StructFType():
            return assembly_struct_numba_type(t)
        case _:
            return t


def numba_jitclass_type(t: FType) -> Any:
    """
    Returns the Numba jitclass spec type/ftype after serialization.

    Args:
        t: The Python type/ftype.

    Returns:
        The corresponding Numba jitclass spec type.
    """
    match t:
        case asm.AssemblyKernelFType():
            ret = (
                numba.void
                if t.result_type == algebra.none_
                else numba_jitclass_type(t.result_type)
            )
            return numba.types.FunctionType(
                ret(*(numba_jitclass_type(arg) for arg in t.arg_types))
            )
        case _ if hasattr(t, "numba_jitclass_type"):
            return t.numba_jitclass_type()  # ty: ignore[not-callable]
        case algebra.ftypes.FDTypeNumpy():
            return numba.from_dtype(t.dtype)
        case algebra.int_:
            return numba.int32
        case algebra.bool_:
            return numba.boolean
        case algebra.float_:
            return numba.float64
        case TupleFType() | ImmutableStructFType():
            return immutable_struct_jitclass_type(t)
        case StructFType():
            return assembly_struct_numba_jitclass_type(t)
        case _:
            raise NotImplementedError(f"No Numba jitclass type mapping for {t}")


def immutable_struct_jitclass_type(fmt: ImmutableStructFType):
    return numba.types.Tuple(
        tuple([numba_jitclass_type(t) for t in fmt.struct_fieldtypes])
    )


def assembly_struct_numba_type(ftype_: StructFType) -> type:
    """
    Method for registering and caching Numba jitclass.
    """
    if ftype_ in numba_structs:
        return numba_structs[ftype_]

    spec = [
        (name, numba_jitclass_type(field_type))
        for (name, field_type) in ftype_.struct_fields
    ]
    # Generated code names the class itself, see NumbaContext.struct_name.
    class_name = f"Numba_{ftype_.struct_name}"
    # Dynamically define __init__ based on spec, unrolling the arguments
    field_names = [name for name, _ in spec]
    # Build the argument list for __init__
    arg_list = ", ".join(field_names)
    # Build the body of __init__ to assign each argument to ftype_
    body = "; ".join([f"self.{name} = {name}" for name in field_names])
    # Compose the full class source
    class_src = dedent(
        f"""\
        class {class_name}:
            def __init__(self, {arg_list}):
                {body if body else "pass"}
        """
    )
    ns: dict[str, type] = {}
    exec(class_src, ns)
    new_struct = numba.experimental.jitclass(ns[class_name], spec)
    numba_structs[ftype_] = new_struct
    # logger.debug(f"Numba class:\njitclass({spec})\n{class_src}")
    return new_struct


def assembly_struct_numba_jitclass_type(ftype_: StructFType) -> numba.types.Type:
    return numba_type(ftype_).class_type.instance_type


def serialize_to_numba(fmt: FType, obj: Any) -> Any:
    """
    Serialize an object to a Numba-compatible ftype.

    Args:
        fmt: FType of obj
        obj: The object to serialize.

    Returns:
        A Numba-compatible object.
    """
    match fmt:
        case asm.AssemblyKernelFType():
            return obj.numba_func
        case NumbaArgumentFType():
            return fmt.serialize_to_numba(obj)
        case algebra.none_:
            return None
        case (
            algebra.ftypes.FDTypeNumpy() | algebra.int_ | algebra.bool_ | algebra.float_
        ):
            return obj
        case TupleFType() | ImmutableStructFType():
            return serialize_immutable_to_numba(fmt, obj)
        case StructFType():
            return _serialize_asm_struct_to_numba(fmt, obj)
        case _:
            raise NotImplementedError(f"No Numba serialization mapping for {fmt}")


def serialize_immutable_to_numba(fmt: ImmutableStructFType, obj):
    return tuple(
        serialize_to_numba(childfmt, fmt.struct_getattr(obj, attr))
        for attr, childfmt in fmt.struct_fields
    )


def immutable_construct_from_numba(fmt: ImmutableStructFType, numba_tuple):
    return fmt.from_fields(
        *[
            construct_from_numba(field_type, field_value)
            for field_value, (name, field_type) in zip(
                numba_tuple, fmt.struct_fields, strict=False
            )
        ]
    )


def deserialize_from_numba(fmt: FType, obj: Any, numba_obj: Any) -> None:
    """
    Deserialize a Numba-compatible object back to the original ftype.

    Args:
        fmt: FType of obj
        obj: The original object to update.
        numba_obj: The Numba-compatible object to deserialize from.

    Returns:
        None
    """
    match fmt:
        case NumbaArgumentFType():
            fmt.deserialize_from_numba(obj, numba_obj)
        case algebra.none_ | algebra.ftypes.FDTypeNumpy():
            return
        case StructFType():
            _deserialize_asm_struct_from_numba(fmt, obj, numba_obj)
        case _:
            return


def construct_from_numba(fmt: FType, numba_obj: Any) -> Any:
    """
    Construct an object from a Numba-compatible ftype.

    Args:
        fmt: The ftype of the object.
        numba_obj: The Numba-compatible object to construct from.

    Returns:
        An instance of the original object type.
    """
    match fmt:
        case asm.AssemblyKernelFType():
            return NumbaKernel(numba_obj, fmt)
        case NumbaArgumentFType():
            return fmt.construct_from_numba(numba_obj)
        case algebra.none_:
            return None
        case algebra.ftypes.FDTypeNumpy():
            return fmt(numba_obj)
        case algebra.int_ | algebra.bool_ | algebra.float_:
            return numba_obj
        case TupleFType() | ImmutableStructFType():
            return immutable_construct_from_numba(fmt, numba_obj)
        case StructFType():
            return struct_construct_from_numba(fmt, numba_obj)
        case _:
            return fmt(numba_obj)


def _serialize_asm_struct_to_numba(fmt: StructFType, obj) -> Any:
    args = [
        serialize_to_numba(field, fmt.struct_getattr(obj, name))
        for (name, field) in fmt.struct_fields
    ]
    return numba_type(fmt)(*args)


def _deserialize_asm_struct_from_numba(
    fmt: StructFType, obj, numba_struct: Any
) -> None:
    for i, (name, field) in enumerate(fmt.struct_fields):
        value = getattr(numba_struct, name) if fmt.is_mutable else numba_struct[i]
        match field:
            case NumbaArgumentFType() | MutableStructFType():
                # Buffers and mutable structs are updated in place.
                deserialize_from_numba(field, fmt.struct_getattr(obj, name), value)
            case _ if fmt.is_mutable:
                # Immutable fields of a mutable struct are replaced.
                fmt.struct_setattr(obj, name, construct_from_numba(field, value))
            case _:
                deserialize_from_numba(field, fmt.struct_getattr(obj, name), value)


def struct_construct_from_numba(fmt: StructFType, numba_struct):
    args = [
        construct_from_numba(field_type, getattr(numba_struct, name))
        for (name, field_type) in fmt.struct_fields
    ]
    return fmt.from_fields(*args)


class NumbaBufferFType(BufferFType, NumbaArgumentFType, ABC):
    @abstractmethod
    def numba_length(self, ctx: NumbaContext, buf):
        """
        Return a Numba-compatible expression to get the length of the buffer.
        """
        ...

    @abstractmethod
    def numba_resize(self, ctx: NumbaContext, buf, new_len):
        """
        Return a Numba-compatible expression to resize the buffer to the given size.
        """
        ...

    @abstractmethod
    def numba_load(self, ctx: NumbaContext, buf, idx):
        """
        Return a Numba-compatible expression to load an element from the buffer
        at the given index.
        """
        ...

    @abstractmethod
    def numba_store(self, ctx: NumbaContext, buf, idx, value=None):
        """
        Return a Numba-compatible expression to store an element in the buffer
        at the given index. If value is None, it should store the length of the
        buffer.
        """
        ...

    @staticmethod
    def numba_name():
        return "list[numpy.ndarray]"


class NumbaLibrary(asm.AssemblyLibrary):
    """
    A class to represent a Numba module.
    """

    def __init__(self, kernels):
        self.kernels = kernels

    def __getattr__(self, name):
        # Allow attribute access to kernels by name
        if name in self.kernels:
            return self.kernels[name]
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )


class NumbaKernel(asm.AssemblyKernel):
    def __init__(self, numba_func, type_):
        super().__init__(type_)
        self.numba_func = numba_func
        self.ret_type = type_.result_type
        self.arg_types = type_.arg_types

    def __call__(self, *args):
        for arg_type, arg in zip(self.arg_types, args, strict=False):
            if not fisinstance(arg, arg_type):
                raise TypeError(
                    f"Expected argument of type {arg_type}, got {type(arg)}"
                )
        serial_args = list(map(serialize_to_numba, self.arg_types, args))
        res = self.numba_func(*serial_args)
        for arg_type, arg, serial_arg in zip(
            self.arg_types, args, serial_args, strict=False
        ):
            deserialize_from_numba(arg_type, arg, serial_arg)
        if self.ret_type is type(None):
            return None
        return construct_from_numba(self.ret_type, res)


class NumbaCompiler(UnvalidatedForm, asm.AssemblyLoader):
    def __init__(self, ctx: NumbaLowerer | None = None):
        if ctx is None:
            ctx = NumbaGenerator()
        self.ctx: NumbaLowerer = ctx

    def lower(
        self, prgm: asm.Module, *, mode: CompilerMode | None = None
    ) -> NumbaLibrary:
        code = self.ctx(prgm, mode=mode)
        numba_code = code.code
        logger.debug(f"Executing Numba code:\n{numba_code}")
        _globals = {**globals(), **numba_globals, **code.structs}
        try:
            exec(numba_code, _globals, None)
        except Exception as e:
            logger.error(
                f"Numba compilation failed on the following code:\n"
                f"{numba_code}\n"
                f"Error message: {e}"
            )
            raise e

        kernels = {}
        for func in prgm.funcs:
            match func:
                case asm.Function(asm.Variable(func_name, func_type), _, _):
                    kern = _globals[func_name]
                    kernels[func_name] = NumbaKernel(kern, func_type)
                case _:
                    raise NotImplementedError(
                        f"Unrecognized function type: {type(func)}"
                    )

        return NumbaLibrary(kernels)


class NumbaGenerator(UnvalidatedForm, NumbaLowerer):
    def lower(
        self, prgm: asm.AssemblyNode, *, mode: CompilerMode | None = None
    ) -> NumbaCode:
        ctx = NumbaContext(mode=mode)
        if ctx.mode.debug:
            ctx.namespace = Namespace(prgm)
        ctx(prgm)
        structs = {name: cls for cls, name in ctx.structs.items()}
        return NumbaCode(ctx.emit_global(), structs)


class NumbaContext(Context):
    def __init__(self, tab="    ", indent=0, types=None, slots=None, *, mode=None):
        if types is None:
            types = ScopedDict()
        if slots is None:
            slots = ScopedDict()

        super().__init__(mode=mode)

        self.tab = tab
        self.indent = indent
        self.types = types
        self.slots = slots
        self.structs: dict[Any, str] = {}

        self.imports = [
            "import _operator, builtins",
            "from numba import njit, prange",
            "import numpy",
            "from numpy import int64, float64",
            "\n",
        ]

    @property
    def feed(self) -> str:
        return self.tab * self.indent

    def emit_global(self):
        """
        Emit the headers for the C code.
        """
        return "\n".join([*self.imports, self.emit()])

    def emit(self):
        return "\n".join([*self.preamble, *self.epilogue])

    def block(self) -> NumbaContext:
        blk = super().block()
        blk.indent = self.indent
        blk.tab = self.tab
        blk.types = self.types
        blk.slots = self.slots
        blk.structs = self.structs
        return blk

    def subblock(self):
        blk = self.block()
        blk.indent = self.indent + 1
        blk.types = self.types.scope()
        blk.slots = self.slots.scope()
        return blk

    def cache(self, name, val):
        if isinstance(val, asm.Literal | asm.Variable):
            return val
        var_n = self.freshen(name)
        var_t = val.result_type
        self.exec(f"{self.feed}{var_n} = {self(val)}")
        return asm.Variable(var_n, var_t)

    def resolve(self, node):
        match node:
            case asm.Slot(var_n, _):
                if var_n in self.slots:
                    return self.slots[var_n]
                raise KeyError(f"Slot {var_n} not found in context")
            case _:
                raise ValueError(f"Expected Slot, got: {type(node)}")

    def struct_name(self, cls: JitClassType) -> str:
        # Structs are numbered per module, so the code doesn't depend on which
        # jitclasses were made before.
        name = self.structs.get(cls)
        if name is None:
            name = self.freshen(cls.__name__)
            self.structs[cls] = name
        return name

    def full_name(self, val: Any) -> str:
        if isinstance(val, algebra.ftypes.FType):
            val = numba_type(val)
        if isinstance(val, JitClassType):
            return self.struct_name(val)
        if hasattr(val, "numba_name"):
            return val.numba_name()
        if hasattr(val, "name"):
            return val.name
        if not hasattr(val, "__module__") or not hasattr(val, "__name__"):
            return str(val)
        return f"{val.__module__}.{val.__name__}"

    def __call__(self, prgm: asm.AssemblyNode):
        feed = self.feed
        match prgm:
            case asm.Assert(exp):
                condition = self(exp)
                message = f"Finch assertion failed: {exp}"
                self.exec(
                    f"{feed}if not ({condition}):\n"
                    f"{feed}{self.tab}raise AssertionError({message!r})"
                )
                return None
            case asm.Literal(value):
                if is_dynamic(value):
                    # str() would silently emit broken source.
                    raise DynamicFillError(
                        "cannot emit a dynamic fill as a numba literal"
                    )
                match value:
                    case tuple():
                        return numba_function_call(
                            asm.Literal(ffuncs.make_tuple),
                            self,
                            *(asm.Literal(v) for v in value),
                        )
                    case float() | np.floating() if not np.isfinite(value):
                        if np.isnan(value):
                            return "numpy.nan"
                        return "numpy.inf" if value > 0 else "-numpy.inf"
                    case _:
                        return str(value)
            case asm.Variable(name, _) | asm.Slot(name, _):
                return name.replace("#", "_")
            case asm.Assign(asm.Variable(var_n, var_t) as var, val):
                val_code = self(val)
                var_code = self(var)
                if val.result_type != var_t:
                    raise TypeError(f"Type mismatch: {val.result_type} != {var_t}")
                if var_n in self.types:
                    assert var_t == self.types[var_n]
                    self.exec(f"{feed}{var_code} = {val_code}")
                else:
                    self.types[var_n] = var_t
                    self.exec(
                        f"{feed}{var_code}: "
                        f"{self.full_name(numba_type(var_t))} = {val_code}"
                    )
                return None
            case asm.GetAttr(obj, attr):
                obj_code = self(obj)
                obj_t = obj.result_type
                if not isinstance(obj_t, StructFType):
                    raise TypeError(f"Expected struct type, got: {obj_t}")
                if not obj_t.struct_hasattr(attr.val):
                    raise ValueError(f"trying to get missing attr: {attr}")
                return numba_getattr(obj_t, self, obj_code, attr.val)
            case asm.SetAttr(obj, attr, val):
                obj_code = self(obj)
                obj_t = obj.result_type
                if not isinstance(obj_t, StructFType):
                    raise TypeError(f"Expected struct type, got: {obj_t}")
                if val.result_type != obj_t.struct_attrtype(attr.val):
                    raise TypeError(
                        f"Type mismatch: {val.result_type} != "
                        f"{obj_t.struct_attrtype(attr.val)}"
                    )
                val_code = self(val)
                numba_setattr(obj_t, self, obj_code, attr.val, val_code)
                return None
            case asm.Call(op, args):
                return numba_function_call(op, self, *args)

            case asm.Unpack(asm.Slot(var_n, var_t) as slot, val):
                if val.result_type != var_t:
                    raise TypeError(f"Type mismatch: {val.result_type} != {var_t}")
                if var_n in self.slots:
                    raise KeyError(
                        f"Slot {var_n} already exists in context, cannot unpack"
                    )
                if var_n in self.types:
                    raise KeyError(
                        f"Variable '{var_n}' is already defined in the current"
                        f" context, cannot overwrite with slot."
                    )
                var_code = self(slot)
                self.exec(f"{feed}{var_code} = {self(val)}")
                self.types[var_n] = var_t
                self.slots[var_n] = var_t.numba_unpack(
                    self, var_code, asm.Variable(var_n, var_t)
                )
                return None
            case asm.Repack(asm.Slot(var_n, var_t) as slot):
                if var_n not in self.slots or var_n not in self.types:
                    raise KeyError(f"Slot {var_n} not found in context, cannot repack")
                if var_t != self.types[var_n]:
                    raise TypeError(f"Type mismatch: {var_t} != {self.types[var_n]}")
                obj = self.slots[var_n]
                var_code = self(slot)
                var_t.numba_repack(self, var_code, obj)
                return None
            case asm.Load(buf, idx):
                buf_t = buf.result_type
                if not isinstance(buf_t, NumbaBufferFType):
                    raise TypeError(f"Expected numba buffer type, got: {buf_t}")
                if self.mode.debug:
                    idx = self.cache("index", idx)
                    self(
                        asm.Assert(
                            asm.Call(
                                asm.Literal(ffuncs.and_),
                                (
                                    asm.Call(
                                        asm.Literal(ffuncs.ge),
                                        (idx, asm.Literal(idx.result_type(0))),
                                    ),
                                    asm.Call(
                                        asm.Literal(ffuncs.lt),
                                        (idx, asm.Length(buf)),
                                    ),
                                ),
                            )
                        )
                    )
                return buf_t.numba_load(self, self.resolve(buf), idx)
            case asm.Store(buf, idx, val):
                buf_t = buf.result_type
                if not isinstance(buf_t, NumbaBufferFType):
                    raise TypeError(f"Expected numba buffer type, got: {buf_t}")
                if self.mode.debug:
                    idx = self.cache("index", idx)
                    self(
                        asm.Assert(
                            asm.Call(
                                asm.Literal(ffuncs.and_),
                                (
                                    asm.Call(
                                        asm.Literal(ffuncs.ge),
                                        (idx, asm.Literal(idx.result_type(0))),
                                    ),
                                    asm.Call(
                                        asm.Literal(ffuncs.lt),
                                        (idx, asm.Length(buf)),
                                    ),
                                ),
                            )
                        )
                    )
                buf_t.numba_store(self, self.resolve(buf), idx, val)
                return None
            case asm.Resize(buf, size):
                buf_t = buf.result_type
                if not isinstance(buf_t, NumbaBufferFType):
                    raise TypeError(f"Expected numba buffer type, got: {buf_t}")
                buf_t.numba_resize(self, self.resolve(buf), size)
                return None
            case asm.Length(buf):
                buf_t = buf.result_type
                if not isinstance(buf_t, NumbaBufferFType):
                    raise TypeError(f"Expected numba buffer type, got: {buf_t}")
                return buf_t.numba_length(self, self.resolve(buf))
            case asm.Block(bodies):
                ctx_2 = self.block()
                if bodies == ():
                    self.exec(f"{feed}pass")
                else:
                    for body in bodies:
                        ctx_2(body)
                    self.exec(ctx_2.emit())
                return None
            case asm.ForLoop(asm.Variable(_, _) as var, start, end, body):
                var_2 = self(var)
                start = self(start)
                end = self(end)
                ctx_2 = self.subblock()
                ctx_2(body)
                ctx_2.types[var.name] = var.result_type
                body_code = ctx_2.emit()
                self.exec(f"{feed}for {var_2} in range({start}, {end}):\n{body_code}")
                return None
            case asm.ParallelForLoop(asm.Variable(_, _) as var, start, end, body):
                var_2 = self(var)
                start = self(start)
                end = self(end)
                ctx_2 = self.subblock()
                ctx_2(body)
                ctx_2.types[var.name] = var.result_type
                body_code = ctx_2.emit()
                self.exec(f"{feed}for {var_2} in prange({start}, {end}):\n{body_code}")
                return None
            case asm.BufferLoop(buf, var, body):
                raise NotImplementedError
            case asm.WhileLoop(cond, body):
                ctx_2 = self.subblock()
                cond_code = ctx_2(cond)
                if ctx_2.preamble or ctx_2.epilogue:
                    # Checks and cached indices in the condition must run on
                    # every iteration, including the final condition evaluation.
                    ctx_2.exec(f"{ctx_2.feed}if not ({cond_code}):")
                    ctx_2.exec(f"{ctx_2.feed}{self.tab}break")
                    cond_code = "True"
                ctx_2(body)
                body_code = ctx_2.emit()
                self.exec(f"{feed}while {cond_code}:\n{body_code}")
                return None
            case asm.If(cond, body):
                cond_code = self(cond)
                ctx_2 = self.subblock()
                ctx_2(body)
                body_code = ctx_2.emit()
                self.exec(f"{feed}if {cond_code}:\n{body_code}")
                return None
            case asm.IfElse(cond, body, else_body):
                cond_code = self(cond)
                ctx_2 = self.subblock()
                ctx_2(body)
                body_code = ctx_2.emit()
                ctx_3 = self.subblock()
                ctx_3(else_body)
                else_body_code = ctx_3.emit()
                self.exec(
                    f"{feed}if {cond_code}:\n{body_code}\n{feed}else:\n{else_body_code}"
                )
                return None
            case asm.Function(
                asm.Variable(func_name, asm.AssemblyKernelFType(result_type=return_t)),
                args,
                body,
            ):
                ctx_2 = self.subblock()
                arg_decls = []
                for arg in args:
                    match arg:
                        case asm.Variable(name, t) as var:
                            name_code = self(var)
                            arg_decls.append(
                                f"{name_code}: {self.full_name(numba_type(t))}"
                            )
                            ctx_2.types[name] = t
                        case _:
                            raise NotImplementedError(
                                f"Unrecognized argument type: {arg}"
                            )
                ctx_2(body)
                body_code = ctx_2.emit()
                feed = self.feed
                decorator = "@njit"
                pending = [body]
                while pending:
                    match pending.pop():
                        case asm.ParallelForLoop():
                            decorator = "@njit(parallel=True)"
                            break
                        case nodes.AssemblyTree() as node:
                            pending.extend(node.children)
                self.exec(
                    f"{feed}{decorator}\n"
                    f"{feed}def {func_name}({', '.join(arg_decls)}) -> "
                    f"{self.full_name(numba_type(return_t))}:\n"
                    f"{body_code}\n"
                )
                return None
            case asm.Return(value):
                value = self(value)
                self.exec(f"{feed}return {value}")
                return None
            case asm.Break():
                self.exec(f"{feed}break")
                return None
            case asm.Module(funcs):
                for func in funcs:
                    if not isinstance(func, asm.Function):
                        raise NotImplementedError(
                            f"Unrecognized function type: {type(func)}"
                        )
                    self(func)
                return None
            case node:
                raise NotImplementedError(f"Unrecognized node: {node}")


class NumbaUnpackableFType(ABC):
    """
    Abstract base class for unpackable formats in Numba. Unpackable formats must also
    support other functions with unpacked inputs in addition to variable ones.
    """

    @abstractmethod
    def numba_unpack(self, ctx, lhs, rhs):
        """
        Convert a value to an unpacked representation in Numba. Returns a NamedTuple
        of unpacked variable names, etc. The `lhs` is the variable namespace to
        assign to.
        """
        ...

    @abstractmethod
    def numba_repack(self, ctx, lhs, rhs):
        """
        Update an object based on an unpacked representation. The `rhs` is the
        unpacked representation to update from, and `lhs` is a variable name referring
        to the original object to update.
        """
        ...


def struct_numba_getattr(fmt: StructFType, ctx, obj, attr):
    return f"{obj}.{attr}"


def numba_getattr(fmt: StructFType, ctx, obj, attr):
    match fmt:
        case _ if hasattr(fmt, "numba_getattr"):
            return fmt.numba_getattr(ctx, obj, attr)  # ty: ignore[not-callable]
        case TupleFType() | ImmutableStructFType():
            return immutable_struct_numba_getattr(fmt, ctx, obj, attr)
        case StructFType():
            return struct_numba_getattr(fmt, ctx, obj, attr)
        case _:
            raise NotImplementedError(f"No Numba getattr mapping for {fmt}")


def immutable_struct_numba_getattr(fmt: StructFType, ctx, obj, attr):
    index = list(fmt.struct_fieldnames).index(attr)
    return f"{obj}[{index}]"


def struct_numba_setattr(fmt: StructFType, ctx, obj, attr, val):
    ctx.exec(f"{ctx.feed}{obj}.{attr} = {val}")
    return


def numba_setattr(fmt: StructFType, ctx, obj, attr, val):
    match fmt:
        case _ if hasattr(fmt, "numba_setattr"):
            return fmt.numba_setattr(ctx, obj, attr, val)  # ty: ignore[not-callable]
        case MutableStructFType():
            return struct_numba_setattr(fmt, ctx, obj, attr, val)
        case _:
            raise NotImplementedError(f"No Numba setattr mapping for {fmt}")
