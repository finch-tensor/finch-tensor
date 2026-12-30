import ctypes
import json
import logging
import re
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections import namedtuple
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from textwrap import dedent
from typing import Any

import numpy as np

from finch import algebra
from finch import finch_assembly as asm
from finch.algebra import (
    DynamicFillError,
    FType,
    ImmutableStructFType,
    MutableStructFType,
    NamedTupleFType,
    StructFType,
    TupleFType,
    ffuncs,
    fisinstance,
    ftype,
    is_dynamic,
    is_static,
    np_dtype,
)
from finch.algebra.ftypes import FDType
from finch.finch_assembly import BufferFType
from finch.symbolic import (
    CompilerMode,
    Context,
    Namespace,
    PostWalk,
    Rewrite,
    ScopedDict,
    UnvalidatedForm,
)
from finch.util import config, file_cache
from finch.util.logging import LOG_BACKEND_C

from .stages import CCode, CLowerer

logger = logging.LoggerAdapter(logging.getLogger(__name__), extra=LOG_BACKEND_C)

PROLOGUE = """
#ifdef _WIN32
    #define FINCH_EXPORT __declspec( dllexport )
#else
    #define FINCH_EXPORT
#endif
"""


class COperator(ABC):
    """Abstract base class for C language operators."""

    @property
    @abstractmethod
    def c_symbol(self) -> str:
        """Returns the C symbol for this operator (e.g., '+', '-', '*')."""

    @abstractmethod
    def c_function_call(self, op: asm.AssemblyExpression, ctx: Any, *args: Any) -> Any:
        """Generates the C function call for this operator."""


class CNAryOperator(COperator):
    """Base class for n-ary C operators (operators that take multiple arguments)."""

    def c_function_call(self, op: asm.AssemblyExpression, ctx: Any, *args: Any) -> Any:
        return c_nary_function_call(self.c_symbol, ctx, *args)


class CBinaryOperator(COperator):
    """Base class for binary C operators (operators that take exactly two arguments)."""

    def c_function_call(self, op: asm.AssemblyExpression, ctx: Any, *args: Any) -> Any:
        return c_binary_function_call(self.c_symbol, ctx, *args)


class CUnaryOperator(COperator):
    """Base class for unary C operators (operators that take exactly one argument)."""

    def c_function_call(self, op: asm.AssemblyExpression, ctx: Any, *args: Any) -> Any:
        return c_unary_function_call(self.c_symbol, ctx, *args)


@file_cache(ext=config.get("shared_library_suffix"), domain="c")
def create_shared_lib(filename: str, c_code: str, cc: str, cflags: Iterable[str]):
    """
    Compiles a C function into a shared library and returns the path.

    :param c_code: The C code as a string.
    :return: The result of the function call.
    """
    tmp_dir = Path(config.get("data_path")) / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # Create a temporary directory to store the C file and shared library
    with tempfile.TemporaryDirectory(prefix=str(tmp_dir)) as staging_dir:
        staging_dir = Path(staging_dir)
        c_file_path = staging_dir / "temp.c"
        shared_lib_path = Path(filename)

        # Write the C code to a file
        c_file_path.write_text(c_code)

        if cc is not None and Path(cc).stem == "clang-cl" and "_Complex" in c_code:
            # Inline the arithmetic, since the functions for it aren't linked.
            cflags = (*cflags, "/clang:-fcomplex-arithmetic=improved")

        # Compile the C code into a shared library
        compile_command = [
            str(cc),
            *cflags,
            "-o",
            str(shared_lib_path),
            str(c_file_path),
        ]
        if cc is None or not Path(cc).exists():
            raise FileNotFoundError(
                f"Compiler '{cc}' not found. Ensure it is installed and in your PATH."
            )
        try:
            subprocess.run(compile_command, check=True)
        except subprocess.CalledProcessError as e:
            logger.error(
                "Compilation failed with command:\n"
                f"    {compile_command}\n"
                f"on the following code:\n{c_code}"
            )
            raise RuntimeError("C Compilation failed") from e
        assert shared_lib_path.exists(), f"Compilation failed: {compile_command}"


@lru_cache(maxsize=10_000)
def load_shared_lib(c_code, cc=None, cflags=None):
    """
    :param function_name: The name of the function to call.
    :param c_code: The code to compile
    """
    if cc is None:
        cc = config.get("cc")
    if cflags is None:
        cflags = (
            *config.get("shared_cflags").split(),
            *config.get("cflags").split(),
        )

    shared_lib_path = create_shared_lib(
        c_code,
        cc,
        cflags,
    )

    # Load the shared library using ctypes
    return ctypes.CDLL(str(shared_lib_path))


class CKernel(asm.AssemblyKernel):
    """
    A class to represent a C kernel.
    """

    def __init__(self, c_function, type_):
        super().__init__(type_)
        self.c_function = c_function
        ret_type, argtypes = type_.result_type, type_.arg_types
        self.ret_type = ret_type
        self.argtypes = argtypes
        self.c_args = tuple(
            (i, argtype)
            for i, argtype in enumerate(argtypes)
            if c_type(argtype) is not None
        )
        self.c_function.restype = c_type(ret_type)
        self.c_function.argtypes = tuple(c_type(t) for _, t in self.c_args)

    def __call__(self, *args):
        """
        Calls the C function with the given arguments.
        """
        if len(args) != len(self.argtypes):
            raise ValueError(
                f"Expected {len(self.argtypes)} arguments, got {len(args)}"
            )
        for argtype, arg in zip(self.argtypes, args, strict=False):
            if not fisinstance(arg, argtype):
                raise TypeError(f"Expected argument of type {argtype}, got {type(arg)}")
        serial_args = [serialize_to_c(t, args[i]) for i, t in self.c_args]
        res = self.c_function(*serial_args)
        for (i, type_), serial_arg in zip(self.c_args, serial_args, strict=True):
            deserialize_from_c(type_, args[i], serial_arg)
        if self.ret_type is algebra.none_:
            return None
        return construct_from_c(self.ret_type, res)


class CLibrary(asm.AssemblyLibrary):
    """
    A class to represent a C module.
    """

    def __init__(self, c_module, kernels):
        self.c_module = c_module
        self.kernels = kernels

    def __getattr__(self, name):
        # Allow attribute access to kernels by name
        if name in self.kernels:
            return self.kernels[name]
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )


class CCompiler(UnvalidatedForm, asm.AssemblyLoader):
    """
    A class to compile and run FinchAssembly.
    """

    def __init__(
        self, ctx: CLowerer | None = None, cc=None, cflags=None, shared_cflags=None
    ):
        if cc is None:
            cc = config.get("cc")
        if cflags is None:
            cflags = config.get("cflags").split()
        if shared_cflags is None:
            shared_cflags = config.get("shared_cflags").split()
        self.cc = cc
        self.cflags = cflags
        self.shared_cflags = shared_cflags
        self.ctx: CLowerer = CGenerator() if ctx is None else ctx

    def lower(self, prgm: asm.Module, *, mode: CompilerMode | None = None) -> CLibrary:
        c_code = self.ctx(prgm, mode=mode).code
        logger.debug(f"Compiling C code:\n{c_code}")
        lib = load_shared_lib(
            c_code=c_code,
            cc=self.cc,
            cflags=(*self.cflags, *self.shared_cflags),
        )
        kernels = {}
        if prgm.head() != asm.Module:
            raise ValueError(
                "CCompiler expects a Module as the head of the program, "
                f"got {type(prgm.head())}"
            )
        for func in prgm.funcs:
            match func:
                case asm.Function(asm.Variable(func_name, func_type), _, _):
                    kern = CKernel(getattr(lib, c_identifier(func_name)), func_type)
                    kernels[func_name] = kern
                case _:
                    raise NotImplementedError(
                        f"Unrecognized function type: {type(func)}"
                    )
        return CLibrary(lib, kernels)


def c_function_name(op: FType, ctx: Any, *args: Any) -> str:
    """Returns the C function name corresponding to the given Python function
    and argument types.

    Args:
        op: The Python function or operator.
        ctx: The context in which the function will be called.
        *args: The argument types.

    Returns:
        The C function name as a string.

    Raises:
        TypeError: If the C function name is not implemented for the given function.
    """
    match op:
        case ffuncs._AddFType():
            return "+"
        case ffuncs._MulFType():
            return "*"
        case ffuncs._SubFType():
            return "-"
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
            return "!"
        case ffuncs._InvertFType():
            return "~"
        case ffuncs._EqFType() | ffuncs._EqualFType():
            return "=="
        case ffuncs._NeFType() | ffuncs._NotEqualFType():
            return "!="
        case ffuncs._GtFType() | ffuncs._GreaterFType():
            return ">"
        case ffuncs._LtFType() | ffuncs._LessFType():
            return "<"
        case ffuncs._GeFType() | ffuncs._GreaterEqualFType():
            return ">="
        case ffuncs._LeFType() | ffuncs._LessEqualFType():
            return "<="
        case COperator():
            return op.c_symbol
        case _:
            raise TypeError(f"{op} has no C representation.")


def c_operand(ctx: Any, arg: Any) -> str:
    """Parenthesize compound operands, since C's precedence isn't Finch's."""
    code = ctx(arg)
    return f"({code})" if isinstance(arg, asm.Call) else code


def c_nary_function_call(c_symbol: str, ctx: Any, *args: Any) -> str:
    """Generate C code for n-ary operators."""
    assert len(args) > 0
    if len(args) == 1:
        return f"{c_symbol}{c_operand(ctx, args[0])}"
    return f" {c_symbol} ".join(c_operand(ctx, arg) for arg in args)


def c_binary_function_call(c_symbol: str, ctx: Any, *args: Any) -> str:
    """Generate C code for binary operators."""
    a, b = args
    return f"{c_operand(ctx, a)} {c_symbol} {c_operand(ctx, b)}"


def c_unary_function_call(c_symbol: str, ctx: Any, *args: Any) -> str:
    """Generate C code for unary operators."""
    return f"{c_symbol}{c_operand(ctx, args[0])}"


def c_same(ctx, x, y):
    x, y = ctx.cache("same_x", x), ctx.cache("same_y", y)
    match x.result_type, y.result_type:
        case TupleFType() as x_type, TupleFType() as y_type:
            if x_type.struct_fieldnames != y_type.struct_fieldnames:
                return "0"
            comparisons = [
                c_same(
                    ctx,
                    asm.GetAttr(x, asm.Literal(field)),
                    asm.GetAttr(y, asm.Literal(field)),
                )
                for field in x_type.struct_fieldnames
            ]
            return f"({' && '.join(comparisons)})" if comparisons else "1"
        case FDType(), FDType():
            a, b = ctx(x), ctx(y)
            return f"(({a} == {b}) || (({a} != {a}) && ({b} != {b})))"
        case _:
            raise NotImplementedError(
                f"Cannot compare {x.result_type} and {y.result_type}"
            )


def c_function_call(op: asm.AssemblyExpression, ctx: Any, *args: Any) -> str:
    """Returns a call to the C function corresponding to the given Python
    function and argument types.

    Args:
        op: The Python function or operator.
        ctx: The context in which the function will be called.
        *args: The argument types.

    Returns:
        The C function call as a string.
    """
    op_type = op.result_type
    match op_type:
        case ffuncs._MakeTupleFType():
            values = []
            for i, arg in enumerate(args):
                value = ctx.cache("tuple_element", arg)
                if c_type(arg.result_type) is not None:
                    values.append(f".element_{i} = {ctx(value)}")
            if not values:
                return "((void)0)"
            type_ = c_type(op_type.return_type(*(arg.result_type for arg in args)))
            return f"({ctx.ctype_name(type_)}){{{', '.join(values)}}}"
        case ffuncs._CastFType(dtype=dtype):
            return f"(({ctx.ctype_name(c_type(dtype))})({ctx(args[0])}))"
        case asm.AssemblyKernelFType():
            op_type.return_type(*(arg.result_type for arg in args))
            callee = ctx.cache("callee", op)
            values = []
            for arg in args:
                if c_type(arg.result_type) is None:
                    ctx.exec(f"{ctx.feed}(void)({ctx(arg)});")
                else:
                    values.append(ctx(arg))
            return f"{ctx(callee)}({', '.join(values)})"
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
            return c_same(ctx, *args)
        case ffuncs._NotSameFType():
            return f"(!{c_same(ctx, *args)})"
        case ffuncs._LastFType():
            (arg,) = args
            last = arg.result_type.struct_fieldnames[-1]
            return f"{c_operand(ctx, arg)}.{last}"
        case ffuncs._MinByFType() | ffuncs._MaxByFType():
            return c_extremum_by(ctx, op_type, *args)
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
                result = f"({c_same(ctx, arg, value)} ? {result} : {ctx(arg)})"
            return result
        case ffuncs._WhereFType():
            cond, x, y = args
            return f"({ctx(cond)} ? {ctx(x)} : {ctx(y)})"
        case (
            ffuncs._TrueDivFType()
            | ffuncs._DivideFType()
            | ffuncs._FloorDivFType()
            | ffuncs._ModFType()
            | ffuncs._RemainderFType()
        ):
            return c_division(ctx, op_type, *args)
        case _ if type(op_type) in C_MATH:
            return c_math(ctx, op_type, *args)
        case (
            ffuncs._AbsFType()
            | ffuncs._PosFType()
            | ffuncs._NegFType()
            | ffuncs._SquareFType()
            | ffuncs._ReciprocalFType()
            | ffuncs._SignFType()
            | ffuncs._SignbitFType()
            | ffuncs._IsFiniteFType()
            | ffuncs._IsInfFType()
            | ffuncs._IsNanFType()
            | ffuncs._IsComplexObjFType()
            | ffuncs._RealFType()
            | ffuncs._ImagFType()
            | ffuncs._ConjFType()
            | ffuncs._ConjugateFType()
            | ffuncs._TruthFType()
            | ffuncs._LogicalNotFType()
            | ffuncs._LogicalAndFType()
            | ffuncs._LogicalOrFType()
            | ffuncs._LogicalXorFType()
            | ffuncs._LogAddExpFType()
            | ffuncs._ClipFType()
        ):
            return c_scalar(ctx, op_type, *args)
        case (
            ffuncs._ScaledSquareFType()
            | ffuncs._ScaledPowerFType()
            | ffuncs._ScaledNegativePowerFType()
            | ffuncs._AddScaledSquareFType()
            | ffuncs._AddScaledPowerFType()
            | ffuncs._AddScaledNegativePowerFType()
            | ffuncs._RootScaledSquareFType()
            | ffuncs._RootScaledPowerFType()
            | ffuncs._RootScaledNegativePowerFType()
        ):
            return c_scaled_power(op, ctx, *args)
        case ffuncs._MinFType() | ffuncs._MaxFType():
            # Like np.minimum and np.maximum, a NaN argument wins. Only a NaN
            # on the left needs a check, since comparisons with NaN are false.
            cmp = "<" if op_type == ffuncs.min.ftype else ">"
            result_type = op_type.return_type(*(arg.result_type for arg in args))
            type_code = ctx.ctype_name(c_type(result_type))
            result = ctx(ctx.cache("extremum", args[0]))
            left_type = args[0].result_type
            for arg in args[1:]:
                x = ctx(ctx.cache("extremum", arg))
                cond = f"{result} {cmp} {x}"
                if np.issubdtype(np_dtype(left_type), np.floating):
                    cond = f"({result} != {result}) || ({cond})"
                var = ctx.freshen("extremum")
                ctx.exec(f"{ctx.feed}{type_code} {var} = ({cond}) ? {result} : {x};")
                result, left_type = var, result_type
            return result
    c_symbol = c_function_name(op_type, ctx, *args)
    match op_type:
        case (
            ffuncs._AddFType()
            | ffuncs._MulFType()
            | ffuncs._AndFType()
            | ffuncs._XorFType()
            | ffuncs._OrFType()
        ):
            return c_nary_function_call(c_symbol, ctx, *args)
        case (
            ffuncs._SubFType()
            | ffuncs._LShiftFType()
            | ffuncs._RShiftFType()
            | ffuncs._EqFType()
            | ffuncs._EqualFType()
            | ffuncs._NeFType()
            | ffuncs._NotEqualFType()
            | ffuncs._GtFType()
            | ffuncs._GreaterFType()
            | ffuncs._LtFType()
            | ffuncs._LessFType()
            | ffuncs._GeFType()
            | ffuncs._GreaterEqualFType()
            | ffuncs._LeFType()
            | ffuncs._LessEqualFType()
        ):
            return c_binary_function_call(c_symbol, ctx, *args)
        case ffuncs._InvertFType() if args[0].result_type == algebra.bool:
            return c_unary_function_call("!", ctx, *args)
        case ffuncs._NotFType() | ffuncs._InvertFType():
            return c_unary_function_call(c_symbol, ctx, *args)
        case COperator():
            return op_type.c_function_call(op, ctx, *args)
        case _:
            raise TypeError(f"{op} has no C representation.")


def c_division(
    ctx: Any, op_type: ffuncs.BinaryFinchOperatorFType, a: Any, b: Any
) -> str:
    """
    truediv, floordiv and mod like numpy: c's `/` and `%` truncate ints toward
    zero, `/` on two ints isn't a true division and `%` doesn't take floats.
    """
    result_type = op_type.return_type(a.result_type, b.result_type)
    type_code = ctx.ctype_name(c_type(result_type))
    x, y = (f"(({type_code}){ctx(ctx.cache('div', arg))})" for arg in (a, b))
    if algebra.isdtype(result_type, "complex floating"):
        return f"({x} / {y})"
    if algebra.isdtype(result_type, "real floating"):
        ctx.add_header("#include <math.h>")
        match op_type:
            case ffuncs._TrueDivFType() | ffuncs._DivideFType():
                return f"({x} / {y})"
            case ffuncs._FloorDivFType():
                return f"(({type_code})floor({x} / {y}))"
        ctx.add_header(c_float_mod(type_code))
        return f"finch_mod_{type_code}({x}, {y})"
    symbol = "/" if op_type == ffuncs.floordiv.ftype else "%"
    # C traps on division by zero, which is 0 in numpy, and on INT_MIN / -1.
    if not algebra.isdtype(result_type, "signed integer"):
        return f"({y} == 0 ? 0 : {x} {symbol} {y})"
    # round toward negative infinity, so the remainder has the sign of the divisor
    rem = ctx.freshen("rem")
    ctx.exec(f"{ctx.feed}{type_code} {rem} = {y} == 0 || {y} == -1 ? 0 : {x} % {y};")
    floored = f"({rem} != 0 && (({rem} < 0) != ({y} < 0)))"
    if symbol == "/":
        ctx.add_header("#include <stdint.h>")
        negated = f"({type_code})(0 - (uint64_t){x})"
        quotient = f"{x} / {y} - {floored}"
        return f"({y} == 0 ? 0 : {y} == -1 ? {negated} : {quotient})"
    return f"({rem} + ({floored} ? {y} : 0))"


# Operators which are functions of math.h, and mostly of complex.h too.
C_MATH = {
    ffuncs._SinFType: "sin",
    ffuncs._CosFType: "cos",
    ffuncs._TanFType: "tan",
    ffuncs._SinhFType: "sinh",
    ffuncs._CoshFType: "cosh",
    ffuncs._TanhFType: "tanh",
    ffuncs._AsinFType: "asin",
    ffuncs._AcosFType: "acos",
    ffuncs._AtanFType: "atan",
    ffuncs._AsinhFType: "asinh",
    ffuncs._AcoshFType: "acosh",
    ffuncs._AtanhFType: "atanh",
    ffuncs._ExpFType: "exp",
    ffuncs._Expm1FType: "expm1",
    ffuncs._LogFType: "log",
    ffuncs._Log1pFType: "log1p",
    ffuncs._Log2FType: "log2",
    ffuncs._Log10FType: "log10",
    ffuncs._SqrtFType: "sqrt",
    ffuncs._RoundFType: "rint",
    ffuncs._FloorFType: "floor",
    ffuncs._CeilFType: "ceil",
    ffuncs._TruncFType: "trunc",
    ffuncs._PowFType: "pow",
    ffuncs._HypotFType: "hypot",
    ffuncs._Atan2FType: "atan2",
    ffuncs._CopysignFType: "copysign",
    ffuncs._NextafterFType: "nextafter",
}

C_INT_POW = """#include <stdint.h>
static inline uint64_t finch_int_pow(uint64_t x, int64_t n) {
    uint64_t result = 1;
    for (; n > 0; n >>= 1, x *= x) {
        if (n & 1) result *= x;
    }
    return result;
}"""


def c_result(ctx: Any, op_type: Any, *args: Any) -> tuple[Any, str]:
    """The type of the result of an operator, and its name in C."""
    result_type = op_type.return_type(*(arg.result_type for arg in args))
    return result_type, ctx.ctype_name(c_type(result_type))


def c_math(ctx: Any, op_type: Any, *args: Any) -> str:
    """Call a function of `C_MATH` at the precision of its result."""
    result_type, type_code = c_result(ctx, op_type, *args)
    dtype = np_dtype(result_type)
    name = C_MATH[type(op_type)]
    ctx.add_header("#include <math.h>")
    if dtype.kind in "iub":
        if name != "pow":
            return ctx(args[0])  # an integer is already rounded
        ctx.add_header(C_INT_POW)
        return f"(({type_code})finch_int_pow({', '.join(map(ctx, args))}))"
    values = ", ".join(f"({type_code})({ctx(arg)})" for arg in args)
    f = "f" if dtype in (np.float32, np.complex64) else ""
    if dtype.kind != "c":
        return f"{name}{f}({values})"
    match name:
        case "expm1":
            return f"(__builtin_cexp{f}({values}) - 1)"
        case "log1p":
            return f"__builtin_clog{f}(1 + {values})"
        case "log2" | "log10":
            return f"(({type_code})(__builtin_clog{f}({values}) / log({name[3:]})))"
        case "pow":
            y = ctx(ctx.cache("y", args[1]))
            return f"({y} == 0 ? 1 : __builtin_cpow{f}({values}))"
        case "rint":
            z = ctx(ctx.cache("z", args[0]))
            parts = f"rint(__real__ {z}), rint(__imag__ {z})"
            return f"(({type_code})__builtin_complex({parts}))"
    return f"__builtin_c{name}{f}({values})"


def c_scalar(ctx: Any, op_type: Any, *args: Any) -> str:
    """Operators which are a short C expression."""
    ctx.add_header("#include <math.h>")
    ctx.add_header("#include <stdint.h>")
    result_type, type_code = c_result(ctx, op_type, *args)
    dtype = np_dtype(result_type)
    kind = np_dtype(args[0].result_type).kind
    x, *ys = (ctx(ctx.cache("arg", arg)) for arg in args)
    y = ys[0] if ys else ""
    re, im = (
        (f"__real__ {x}", f"__imag__ {x}") if kind == "c" else (f"(double){x}", "0.0")
    )
    match op_type:
        case ffuncs._AbsFType():
            code = {
                "c": f"__builtin_cabs({x})",
                "f": f"fabs({x})",
                "i": f"({x} < 0 ? -{x} : {x})",
            }.get(kind, x)
        case ffuncs._NegFType():
            code = f"-{x}"
        case ffuncs._SquareFType():
            code = f"{x} * {x}"
        case ffuncs._ReciprocalFType():
            # numpy casts 1 / 0 to an int, which is the least one from 32 bits up.
            least = f"INT{8 * dtype.itemsize}_MIN"
            zero = least if kind == "i" and dtype.itemsize >= 4 else "0"
            code = f"{x} == 0 ? {zero} : 1 / {x}" if kind in "iub" else f"1 / {x}"
        case ffuncs._SignFType() if kind == "c":
            code = f"{x} == 0 ? 0 : {x} / __builtin_cabs({x})"
        case ffuncs._SignFType():
            code = f"{x} != {x} ? {x} : ({x} > 0) - ({x} < 0)"
        case ffuncs._SignbitFType():
            code = f"signbit({re})"
        case ffuncs._IsFiniteFType():
            code = f"isfinite({re}) && isfinite({im})"
        case ffuncs._IsInfFType():
            code = f"isinf({re}) || isinf({im})"
        case ffuncs._IsNanFType():
            code = f"isnan({re}) || isnan({im})"
        case ffuncs._IsComplexObjFType():
            code = "true" if kind == "c" else "false"
        case ffuncs._RealFType():
            code = re
        case ffuncs._ImagFType():
            code = im
        case ffuncs._ConjFType() | ffuncs._ConjugateFType() if kind == "c":
            code = f"~{x}"
        case ffuncs._TruthFType():
            code = f"{x} != 0"
        case ffuncs._LogicalNotFType():
            code = f"{x} == 0"
        case ffuncs._LogicalAndFType():
            code = f"{x} != 0 && {y} != 0"
        case ffuncs._LogicalOrFType():
            code = f"{x} != 0 || {y} != 0"
        case ffuncs._LogicalXorFType():
            code = f"({x} != 0) != ({y} != 0)"
        case ffuncs._LogAddExpFType():
            # Equal arguments may be infinite, and their difference NaN.
            larger = f"({x} > {y} ? {x} : {y})"
            code = (
                f"{x} == {y} ? {x} + log(2) : "
                f"{larger} + log1p(exp(-fabs((double){x} - {y})))"
            )
        case ffuncs._ClipFType():
            low = f"({x} < {y} ? {y} : {x})"
            code = f"{low} > {ys[1]} ? {ys[1]} : {low}"
        case _:
            code = x
    return f"(({type_code})({code}))"


def c_extremum_by(ctx: Any, op_type: Any, a: Any, b: Any) -> str:
    """Compare tuples by their first elements, and then by their last ones."""
    x, y = ctx(ctx.cache("by_a", a)), ctx(ctx.cache("by_b", b))
    cmp = "<" if op_type == ffuncs.minby.ftype else ">"
    names = a.result_type.struct_fieldnames
    key, last = names[0], names[-1]
    return (
        f"(({x}.{key} {cmp} {y}.{key} || "
        f"(!({y}.{key} {cmp} {x}.{key}) && {x}.{last} {cmp}= {y}.{last})) ? {x} : {y})"
    )


def c_scaled_power(op: asm.AssemblyExpression, ctx: Any, *args: Any) -> str:
    """The steps of a norm, which reduces to tuples `(arg, scale)`."""
    op_type = op.result_type
    ctx.add_header("#include <math.h>")
    match op:
        case asm.Literal(val):
            exponent = repr(float(getattr(val, "exponent", 2.0)))
        case _:
            exponent = ctx(asm.GetAttr(op, asm.Literal("exponent")))
    x, *ys = (ctx(ctx.cache("arg", arg)) for arg in args)
    result_type, type_code = c_result(ctx, op_type, *args)
    match op_type:
        case ffuncs._ScaledSquareFType() | ffuncs._ScaledPowerFType():
            return f"({type_code}){{{x} == 0 ? 0 : 1, {x}}}"
        case ffuncs._ScaledNegativePowerFType():
            return f"({type_code}){{{x} == 0 ? INFINITY : 1, {x}}}"
        case ffuncs._RootScaledSquareFType() | ffuncs._RootScaledPowerFType():
            root = f"pow({x}.element_0, 1.0 / {exponent}) * {x}.element_1"
            return f"(({type_code})({root}))"
        case ffuncs._RootScaledNegativePowerFType():
            arg, scale = f"{x}.element_0", f"{x}.element_1"
            root = f"pow({arg}, 1.0 / {exponent}) * {scale}"
            trivial = f"{scale} == 0 || ({arg} == 0 && isinf({scale}))"
            return f"(({type_code})({trivial} ? {scale} : {root}))"
    y = ys[0]
    scale_code = ctx.ctype_name(c_type(result_type.struct_fieldtypes[1]))
    ratio, sign, cmp, zero = "b / a", "", ">", ""
    match op_type:
        case ffuncs._AddScaledNegativePowerFType():
            ratio, sign, cmp = "a / b", "-", "<"
            zero = f"if (a == 0) return ({type_code}){{INFINITY, 0}};\n    "
    name = ctx.freshen("add_scaled")
    # NaN wins over any scale, and equal scales may be zero or infinite.
    ctx.add_header(
        f"""static inline {type_code} {name}({type_code} x, {type_code} y, double p) {{
    if (isnan(x.element_0) || isnan(x.element_1)) return x;
    if (isnan(y.element_0) || isnan(y.element_1)) return y;
    if (y.element_1 {cmp} x.element_1) {{ {type_code} t = x; x = y; y = t; }}
    {scale_code} a = x.element_1, b = y.element_1;
    {zero}x.element_0 += a == b ? y.element_0 : y.element_0 * pow({ratio}, {sign}p);
    return x;
}}"""
    )
    return f"{name}({x}, {y}, {exponent})"


def c_float_mod(type_code: str) -> str:
    """The remainder half of numpy's `npy_divmod`, for one C float type."""
    t = type_code
    f = {"float": "f", "double": ""}[t]
    return dedent(
        f"""
        static inline {t} finch_mod_{t}({t} a, {t} b) {{
            {t} mod = fmod{f}(a, b);
            if (mod) {{
                if (isless(b, ({t})0) != isless(mod, ({t})0)) {{
                    mod += b;
                }}
            }} else {{
                mod = copysign{f}(0, b);
            }}
            return mod;
        }}
        """
    )


def c_literal(ctx: Any, val: Any) -> str:
    """
    Returns the C literal corresponding to the given Python value.

    Args:
        ctx: The context in which the value is used.
        val: The Python value.

    Returns:
        The C literal as a string.
    """
    fmt = ftype(val)
    if c_type(fmt) is None:
        return "((void)0)"
    match fmt:
        case algebra.int_:
            return str(val)
        case algebra.float_:
            return c_float(ctx, val)
        case algebra.complex_:
            return numpy_c_literal(fmt, np.complex128(val), ctx)
        case algebra.bool_:
            return numpy_c_literal(fmt, np.bool_(val), ctx)
        case algebra.str_:
            return f'"{val}"'
        case algebra.ftypes.FDTypeNumpy():
            return numpy_c_literal(fmt, val, ctx)
        case TupleFType():
            return c_function_call(
                asm.Literal(ffuncs.make_tuple), ctx, *(asm.Literal(v) for v in val)
            )
        case _:
            if hasattr(val, "c_literal"):
                return val.c_literal(ctx)
            raise NotImplementedError(f"No C literal mapping for {fmt}")


def c_float(ctx: Any, x: Any) -> str:
    if not np.isfinite(x):
        ctx.add_header("#include <math.h>")
    return str(float(x)).replace("nan", "NAN").replace("inf", "INFINITY")


def numpy_c_literal(fmt: FType, x, ctx):
    type_code = ctx.ctype_name(c_type(fmt))
    match x:
        case np.bool_():
            value = "true" if x else "false"
        case np.complexfloating():
            re, im = c_float(ctx, x.real), c_float(ctx, x.imag)
            value = f"__builtin_complex((double){re}, (double){im})"
        case np.floating():
            value = c_float(ctx, x)
        # A long has 32 bits in MSVC, which reads a longer literal as unsigned.
        case np.unsignedinteger():
            value = f"{x}ULL"
        case np.integer():
            value = f"{x}LL"
        case _:
            value = str(x.item())
    return f"({type_code}){value}"


class CComplex64(ctypes.Structure):
    """The layout of a `float _Complex`."""

    _fields_ = (("real", ctypes.c_float), ("imag", ctypes.c_float))


class CComplex128(ctypes.Structure):
    """The layout of a `double _Complex`."""

    _fields_ = (("real", ctypes.c_double), ("imag", ctypes.c_double))


def c_type(t: FType) -> Any:
    """
    Returns the C type corresponding to the given Finch type.

    Args:
        t: The Finch type.

    Returns:
        The corresponding ctypes type, or None for values with no runtime data.
    """
    match t:
        case asm.AssemblyKernelFType():
            return ctypes.CFUNCTYPE(
                c_type(t.result_type),
                *(c_type(arg) for arg in t.arg_types if c_type(arg) is not None),
            )
        case CArgumentFType():
            return t.c_type()
        case algebra.int_:
            return ctypes.c_int
        case algebra.float_:
            return ctypes.c_double
        case algebra.bool_:
            return ctypes.c_bool
        case algebra.str_:
            return ctypes.c_wchar_p
        case algebra.none_:
            return None
        case algebra.complex64:
            return CComplex64
        case algebra.complex_ | algebra.complex128:
            return CComplex128
        case algebra.ftypes.FDTypeNumpy():
            return np.ctypeslib.as_ctypes_type(t.dtype)
        case TupleFType():
            return c_type(NamedTupleFType("CTuple", t.struct_fields))
        case MutableStructFType():
            return ctypes.POINTER(struct_c_type(t))
        case ImmutableStructFType():
            if all(c_type(field) is None for _, field in t.struct_fields):
                return None
            return struct_c_type(t)
        case _:
            raise NotImplementedError(f"No C type mapping for {t}")


c_structs: dict[Any, Any] = {}


def struct_c_type(fmt: StructFType):
    res = c_structs.get(fmt)
    if res:
        return res
    fields = [
        (name, type_)
        for name, field in fmt.struct_fields
        if (type_ := c_type(field)) is not None
    ]
    # Empty mutable structs still need storage for their pointer representation.
    if not fields:
        fields = [("_padding", ctypes.c_ubyte)]
    # Generated code names the struct itself, see CContext.ctype_name.
    new_struct = type(
        f"C_{fmt.struct_name}",
        (ctypes.Structure,),
        {"_fields_": fields},
    )
    c_structs[fmt] = new_struct
    return new_struct


"""
Note: When serializing any struct to C, it will get serialized to a struct with
no indirection.

When you pass a struct into a kernel that expects a struct pointer, ctypes can
intelligently infer whether we are working with a pointer arg type (pass by
reference) or a non-pointer type (in which case it will immediately apply
indirection)
"""

ctype_to_c_name: dict[Any, tuple[str, list[str]]] = {
    ctypes.c_bool: ("bool", ["stdbool.h"]),
    ctypes.c_char: ("char", []),
    ctypes.c_wchar: ("wchar_t", ["wchar.h"]),
    ctypes.c_byte: ("char", []),
    ctypes.c_ubyte: ("unsigned char", []),
    ctypes.c_int8: ("int8_t", ["stdint.h"]),
    ctypes.c_int16: ("int16_t", ["stdint.h"]),
    ctypes.c_int32: ("int32_t", ["stdint.h"]),
    ctypes.c_int64: ("int64_t", ["stdint.h"]),
    ctypes.c_uint8: ("uint8_t", ["stdint.h"]),
    ctypes.c_uint16: ("uint16_t", ["stdint.h"]),
    ctypes.c_uint32: ("uint32_t", ["stdint.h"]),
    ctypes.c_uint64: ("uint64_t", ["stdint.h"]),
    ctypes.c_float: ("float", []),
    ctypes.c_double: ("double", []),
    CComplex64: ("float _Complex", []),
    CComplex128: ("double _Complex", []),
    ctypes.c_char_p: ("char*", []),
    ctypes.c_wchar_p: ("wchar_t*", ["wchar.h"]),
    ctypes.c_void_p: ("void*", []),
    ctypes.py_object: ("void*", []),
    None: ("void", []),
}


C_RESERVED = frozenset(
    {
        "auto", "break", "case", "char", "const", "continue", "default", "do",
        "double", "else", "enum", "extern", "float", "for", "goto", "if",
        "inline", "int", "long", "main", "register", "restrict", "return",
        "short", "signed", "sizeof", "static", "struct", "switch", "typedef",
        "union", "unsigned", "void", "volatile", "while", "bool", "true",
        "false",
    }
)  # fmt: skip


def c_identifier(name: str) -> str:
    """A C identifier for a name, such as the generated `#A#0`, which isn't one.
    Names which C reserves, like `main`, get a trailing underscore."""
    name = re.sub(r"\W", "_", name)
    return f"{name}_" if name in C_RESERVED else name


def c_identifiers(prgm: asm.AssemblyNode) -> asm.AssemblyNode:
    """Rename the variables and slots of a program to C identifiers."""

    def rename(node):
        match node:
            case asm.Variable(name, type_) if c_identifier(name) != name:
                return asm.Variable(c_identifier(name), type_)
            case asm.Slot(name, type_) if c_identifier(name) != name:
                return asm.Slot(c_identifier(name), type_)
        return None

    return Rewrite(PostWalk(rename))(prgm)


class CGenerator(UnvalidatedForm, CLowerer):
    def lower(
        self, prgm: asm.AssemblyNode, *, mode: CompilerMode | None = None
    ) -> CCode:
        prgm = c_identifiers(prgm)
        ctx = CContext(mode=mode)
        if ctx.mode.debug:
            ctx.namespace = Namespace(prgm)
        ctx(prgm)
        return CCode(ctx.emit_global())


class CContext(Context):
    """
    A class to represent a C environment.

    The context has functionality to track which datastructure definitions need
    to get declared via the stc library.
    """

    def __init__(
        self,
        tab="    ",
        indent=0,
        headers=None,
        types=None,
        slots=None,
        fptr=None,
        **kwargs,
    ):
        if headers is None:
            headers = []
        if types is None:
            types = ScopedDict()
        if slots is None:
            slots = ScopedDict()
        super().__init__(**kwargs)
        self.tab = tab
        self.indent = indent
        self.headers = headers
        self._headerset = set(headers)
        if fptr is None:
            fptr = {}
        self.fptr = fptr
        self.structs: dict[Any, str] = {}
        self.types = types
        self.slots = slots
        self.buffer_methods: dict[Any, Any] = {}

    def add_header(self, header):
        if header not in self._headerset:
            self.headers.append(header)
            self._headerset.add(header)

    def emit_global(self):
        """
        Emit the headers for the C code.
        """
        return "\n".join([PROLOGUE, *self.headers, self.emit()])

    def ctype_name(self, t: type) -> str:
        # Mapping from ctypes types to their C type names
        # mypy: ignore-errors for ctypes internals
        if t in ctype_to_c_name:
            (name, libs) = ctype_to_c_name[t]
            for lib in libs:
                self.add_header(f"#include <{lib}>")
            return name
        # The following use of ctypes internals is not type safe, so we ignore mypy
        if (
            hasattr(ctypes, "Structure")
            and isinstance(t, type)
            and issubclass(t, ctypes.Structure)
        ):  # type: ignore[attr-defined]
            # Structs are numbered per module, so the code doesn't depend on
            # which ctypes structs were made before.
            name = self.structs.get(t)
            if name is None:
                name = self.freshen(t.__name__)
                self.structs[t] = name
                args = [
                    f"{self.ctype_name(f_type)} {f_name}"
                    for (f_name, f_type, *_) in t._fields_
                ]
                header = (
                    f"struct {name} {{\n"
                    + "\n".join(f"{self.tab}{arg};" for arg in args)
                    + "\n};"
                )
                self.add_header(header)
            return f"struct {name}"
        if (
            hasattr(ctypes, "_Pointer")
            and isinstance(t, type)
            and issubclass(t, ctypes._Pointer)
        ):  # type: ignore[attr-defined]
            return f"{self.ctype_name(t._type_)}*"  # type: ignore[attr-defined]
        if (
            hasattr(ctypes, "_CFuncPtr")
            and isinstance(t, type)
            and issubclass(t, ctypes._CFuncPtr)
        ):  # type: ignore[attr-defined]
            arg_types = ", ".join(
                self.ctype_name(arg_type)
                for arg_type in getattr(t, "_argtypes_", [])  # type: ignore[attr-defined]
            )
            # type: ignore[arg-type]
            res_t = self.ctype_name(getattr(t, "_restype_", object))
            key = f"{res_t} (*)( {arg_types} );"
            name = self.fptr.get(key)
            if name is None:
                name = self.freshen("fptr")
                self.add_header(f"typedef {res_t} (*{name})( {arg_types} );")
                self.fptr[key] = name
            return name
        raise NotImplementedError(f"No C type mapping for {t}")

    @property
    def feed(self) -> str:
        return self.tab * self.indent

    def block(self) -> "CContext":
        blk = super().block()
        blk.indent = self.indent
        blk.tab = self.tab
        blk.headers = self.headers
        blk._headerset = self._headerset
        blk.types = self.types
        blk.slots = self.slots
        blk.fptr = self.fptr
        blk.structs = self.structs
        return blk

    def subblock(self):
        blk = self.block()
        blk.indent = self.indent + 1
        blk.types = self.types.scope()
        blk.slots = self.slots.scope()
        return blk

    def resolve(self, node):
        match node:
            case asm.Slot(var_n, _):
                if var_n in self.slots:
                    return self.slots[var_n]
                raise KeyError(f"Slot {var_n} not found in context")
            case _:
                raise ValueError(f"Expected Slot, got: {type(node)}")

    def emit(self):
        return "\n".join([*self.preamble, *self.epilogue])

    def cache(self, name, val):
        if isinstance(val, asm.Literal | asm.Variable):
            return val
        var_n = self.freshen(name)
        var_t = val.result_type
        if c_type(var_t) is None:
            self.exec(f"{self.feed}(void)({self(val)});")
            return asm.Variable(var_n, var_t)
        var_t_code = self.ctype_name(c_type(var_t))
        self.exec(f"{self.feed}{var_t_code} {var_n} = {self(val)};")
        return asm.Variable(var_n, var_t)

    def __call__(self, prgm: asm.AssemblyNode):
        feed = self.feed
        """
        lower the program to C code.
        """
        match prgm:
            case asm.Assert(exp):
                condition = self(exp)
                message = json.dumps(f"Finch assertion failed: {exp}\n")
                self.add_header("#include <stdio.h>")
                self.add_header("#include <stdlib.h>")
                self.exec(
                    f"{feed}if (!({condition})) {{\n"
                    f"{feed}{self.tab}fputs({message}, stderr);\n"
                    f"{feed}{self.tab}exit(1);\n"
                    f"{feed}}}"
                )
                return None
            case asm.Literal(value):
                # in the future, would be nice to be able to pass in constants that
                # are more complex than C literals, maybe as globals.
                return c_literal(self, value)
            case asm.Variable(name, t):
                return name if c_type(t) is not None else "((void)0)"
            case asm.Assign(asm.Variable(var_n, var_t), val):
                val_code = self(val)
                if val.result_type != var_t:
                    raise TypeError(f"Type mismatch: {val.result_type} != {var_t}")
                if c_type(var_t) is None:
                    self.types[var_n] = var_t
                    self.exec(f"{feed}(void)({val_code});")
                    return None
                if var_n in self.types:
                    assert var_t == self.types[var_n]
                    self.exec(f"{feed}{var_n} = {val_code};")
                else:
                    self.types[var_n] = var_t
                    var_t_code = self.ctype_name(c_type(var_t))
                    self.exec(f"{feed}{var_t_code} {var_n} = {val_code};")
                return None
            case asm.GetAttr(obj, attr):
                obj_t = obj.result_type
                if not isinstance(obj_t, StructFType):
                    raise TypeError(f"Expected struct type, got: {obj_t}")
                if not obj_t.struct_hasattr(attr.val):
                    raise ValueError("trying to get missing attr")
                if c_type(obj_t.struct_attrtype(attr.val)) is None:
                    return f"((void)({self(obj)}))"
                return c_getattr(obj_t, self, self(obj), attr.val)
            case asm.SetAttr(obj, attr, val):
                obj = self.cache("obj", obj)
                obj_t = obj.result_type
                if not isinstance(obj_t, StructFType):
                    raise TypeError(f"Expected struct type, got: {obj_t}")
                if val.result_type != obj_t.struct_attrtype(attr.val):
                    raise TypeError(
                        f"Type mismatch: {val.result_type} != "
                        f"{obj_t.struct_attrtype(attr.val)}"
                    )
                val_code = self(val)
                if c_type(val.result_type) is None:
                    self.exec(f"{feed}(void)({val_code});")
                    return None
                c_setattr(obj_t, self, self(obj), attr.val, val_code)
                return None
            case asm.Call(asm.Literal() | asm.Variable(), _):
                return c_function_call(prgm.op, self, *prgm.args)
            case asm.Call(op, args):
                if c_type(op.result_type) is None:
                    op_code = self(op)
                    call_code = c_function_call(op, self, *args)
                    return f"({op_code}, {call_code})"
                return c_function_call(op, self, *args)
            case asm.Unpack(asm.Slot(var_n, var_t), val):
                val_code = self(val)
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
                var_t_code = self.ctype_name(c_type(var_t))
                self.exec(f"{feed}{var_t_code} {var_n} = {val_code};")
                self.types[var_n] = var_t
                self.slots[var_n] = var_t.c_unpack(
                    self, var_n, asm.Variable(var_n, var_t)
                )
                return None
            case asm.Repack(asm.Slot(var_n, var_t)):
                if var_n not in self.slots or var_n not in self.types:
                    raise KeyError(f"Slot {var_n} not found in context, cannot repack")
                if var_t != self.types[var_n]:
                    raise TypeError(f"Type mismatch: {var_t} != {self.types[var_n]}")
                obj = self.slots[var_n]
                var_t.c_repack(self, var_n, obj)
                return None
            case asm.Load(buf, idx):
                buf_t = buf.result_type
                if not isinstance(buf_t, CBufferFType):
                    raise TypeError(f"Expected C buffer type, got: {buf_t}")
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
                return buf_t.c_load(self, self.resolve(buf), idx)
            case asm.Store(buf, idx, val):
                buf_t = buf.result_type
                if not isinstance(buf_t, CBufferFType):
                    raise TypeError(f"Expected C buffer type, got: {buf_t}")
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
                return buf_t.c_store(self, self.resolve(buf), idx, val)
            case asm.Resize(buf, size):
                buf_t = buf.result_type
                if not isinstance(buf_t, CBufferFType):
                    raise TypeError(f"Expected C buffer type, got: {buf_t}")
                return buf_t.c_resize(self, self.resolve(buf), size)
            case asm.Length(buf):
                buf_t = buf.result_type
                if not isinstance(buf_t, CBufferFType):
                    raise TypeError(f"Expected C buffer type, got: {buf_t}")
                return buf_t.c_length(self, self.resolve(buf))
            case asm.Block(bodies):
                ctx_2 = self.block()
                for body in bodies:
                    ctx_2(body)
                self.exec(ctx_2.emit())
                return None
            case asm.ForLoop(asm.Variable(_, _) as var, start, end, body):
                var_t = self.ctype_name(c_type(var.result_type))
                var_2 = self(var)
                start = self(start)
                end = self(end)
                ctx_2 = self.subblock()
                ctx_2(body)
                ctx_2.types[var.name] = var.result_type
                body_code = ctx_2.emit()
                self.exec(
                    f"{feed}for ({var_t} {var_2} = {start}; "
                    f"{var_2} < {end}; {var_2}++) {{\n"
                    f"{body_code}"
                    f"\n{feed}}}"
                )
                return None
            case asm.BufferLoop(buf, asm.Variable(_, t) as var, body):
                if not isinstance(buf.result_type, BufferFType):
                    raise TypeError(f"Expected buffer type, got: {buf.result_type}")
                idx = asm.Variable(
                    self.freshen(var.name + "_i"), buf.result_type.length_type
                )
                start = asm.Literal(t(0))
                stop = asm.Call(
                    asm.Literal(ffuncs.sub), (asm.Length(buf), asm.Literal(t(1)))
                )
                body_2 = asm.Block((asm.Assign(var, asm.Load(buf, idx)), body))
                return self(asm.ForLoop(idx, start, stop, body_2))
            case asm.WhileLoop(cond, body):
                if not isinstance(cond, asm.Literal | asm.Variable):
                    cond_var = asm.Variable(self.freshen("cond"), cond.result_type)
                    new_prgm = asm.Block(
                        (
                            asm.Assign(cond_var, cond),
                            asm.WhileLoop(
                                cond_var,
                                asm.Block(
                                    (
                                        body,
                                        asm.Assign(cond_var, cond),
                                    )
                                ),
                            ),
                        )
                    )
                    return self(new_prgm)
                cond_code = self(cond)
                ctx_2 = self.subblock()
                ctx_2(body)
                body_code = ctx_2.emit()
                self.exec(f"{feed}while ({cond_code}) {{\n{body_code}\n{feed}}}")
                return None
            case asm.If(cond, body):
                cond_code = self(cond)
                ctx_2 = self.subblock()
                ctx_2(body)
                body_code = ctx_2.emit()
                self.exec(f"{feed}if ({cond_code}) {{\n{body_code}\n{feed}}}")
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
                    f"{feed}if ({cond_code}) {{\n{body_code}\n{feed}}} "
                    f"else {{\n{else_body_code}\n{feed}}}"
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
                        case asm.Variable(name, t):
                            if (type_ := c_type(t)) is not None:
                                t_name = self.ctype_name(type_)
                                arg_decls.append(f"{t_name} {name}")
                            ctx_2.types[name] = t
                        case _:
                            raise NotImplementedError(
                                f"Unrecognized argument type: {arg}"
                            )
                ctx_2(body)
                body_code = ctx_2.emit()
                return_t_name = self.ctype_name(c_type(return_t))
                feed = self.feed
                self.exec(
                    f"{feed}FINCH_EXPORT {return_t_name} "
                    f"{func_name}({', '.join(arg_decls)}) {{\n"
                    f"{body_code}\n"
                    f"{feed}}}\n"
                )
                return None
            case asm.Return(value):
                value_code = self(value)
                if c_type(value.result_type) is None:
                    self.exec(f"{feed}(void)({value_code});")
                    self.exec(f"{feed}return;")
                else:
                    self.exec(f"{feed}return {value_code};")
                return None
            case asm.Break():
                self.exec(f"{feed}break;")
                return None
            case asm.Module(funcs):
                if len(funcs) > 1:
                    for func in funcs:
                        type_ = func.name.result_type
                        assert isinstance(type_, asm.AssemblyKernelFType)
                        ret = self.ctype_name(c_type(type_.result_type))
                        args = (
                            ", ".join(
                                self.ctype_name(c_type(t))
                                for t in type_.arg_types
                                if c_type(t) is not None
                            )
                            or "void"
                        )
                        self.add_header(f"FINCH_EXPORT {ret} {func.name.name}({args});")
                for func in funcs:
                    if not isinstance(func, asm.Function):
                        raise NotImplementedError(
                            f"Unrecognized function type: {type(func)}"
                        )
                    self(func)
                return None
            case _:
                raise NotImplementedError(
                    f"Unrecognized assembly node type: {type(prgm)}"
                )


class CUnpackableFType(ABC):
    """
    Abstract base class for unpackable formats in C. Unpackable formats must also
    support other functions with unpacked inputs in addition to variable ones.
    """

    @abstractmethod
    def c_unpack(self, ctx, lhs, rhs):
        """
        Convert a value to an unpacked representation in C. Returns a NamedTuple
        of unpacked variable names, etc. The `lhs` is the variable namespace to
        assign to.
        """
        ...

    @abstractmethod
    def c_repack(self, ctx, lhs, rhs):
        """
        Update an object based on an unpacked representation. The `rhs` is the
        unpacked representation to update from, and `lhs` is a variable name referring
        to the original object to update.
        """
        ...


def c_getattr(fmt: FType, ctx, obj, attr):
    match fmt:
        case _ if hasattr(fmt, "c_getattr"):
            return fmt.c_getattr(ctx, obj, attr)  # ty: ignore[not-callable]
        case MutableStructFType():
            return f"{obj}->{attr}"
        case ImmutableStructFType() | TupleFType():
            return f"{obj}.{attr}"
        case _:
            raise NotImplementedError(f"No C getattr mapping for {fmt}")


def c_setattr(fmt: FType, ctx, obj, attr, val):
    match fmt:
        case _ if hasattr(fmt, "c_setattr"):
            return fmt.c_setattr(ctx, obj, attr, val)  # ty: ignore[not-callable]
        case MutableStructFType():
            return struct_mutable_setattr(fmt, ctx, obj, attr, val)
        case _:
            raise NotImplementedError(f"No C setattr mapping for {fmt}")


def struct_mutable_setattr(fmt: StructFType, ctx, obj, attr, val):
    ctx.exec(f"{ctx.feed}{obj}->{attr} = {val};")


# the equivalent for immutable is f"{ctx.feed}{obj}.{attr} = {val};"
# but we will not include that because it's bad.


class CArgumentFType(ABC):
    @abstractmethod
    def c_type(self):
        """
        Return a ctypes type for this ftype.
        """
        ...

    @abstractmethod
    def serialize_to_c(self, obj):
        """
        Return a ctypes-compatible struct to be used in place of `obj`
        for the c backend.
        """
        ...

    @abstractmethod
    def deserialize_from_c(self, obj, c_buffer):
        """
        Update this `obj` based on how the c call modified `c_buffer`, the result
        of `serialize_to_c`.
        """
        ...

    @abstractmethod
    def construct_from_c(self, c_buffer):
        """
        Construct a new object based on the return value from c
        """


def serialize_to_c(fmt: FType, obj: Any) -> Any:
    """
    Serialize an object to a C-compatible ftype.

    Args:
        fmt: FType of obj
        obj: The object to serialize.

    Returns:
        A ctypes-compatible struct.
    """
    if c_type(fmt) is None:
        return None
    match fmt:
        case asm.AssemblyKernelFType():
            return ctypes.cast(obj.c_function, c_type(fmt))
        case CArgumentFType():
            return fmt.serialize_to_c(obj)
        case algebra.complex_ | algebra.complex64 | algebra.complex128:
            return c_type(fmt)(obj.real, obj.imag)
        case algebra.ftypes.FDTypeNumpy():
            return np.ctypeslib.as_ctypes(np.array(obj, dtype=fmt.dtype))
        case algebra.int_ | algebra.float_ | algebra.bool_:
            return c_type(fmt)(obj)
        case algebra.none_:
            return None
        case TupleFType():
            return serialize_tuple_to_c(fmt, obj)
        case StructFType():
            return serialize_struct_to_c(fmt, obj)
        case _:
            raise NotImplementedError(f"No C serialization mapping for {fmt}")


def serialize_struct_to_c(fmt: StructFType, obj) -> Any:
    args = [
        serialize_to_c(field, fmt.struct_getattr(obj, name))
        for name, field in fmt.struct_fields
        if c_type(field) is not None
    ]
    value = struct_c_type(fmt)(*args)
    return ctypes.pointer(value) if fmt.is_mutable else value


def serialize_tuple_to_c(fmt: TupleFType, obj):
    x = namedtuple("CTuple", fmt.struct_fieldnames)(*obj)  # noqa: PYI024
    # Values like the Python ints of a shape must take the declared field types,
    # or the struct would not match the one which the kernel was compiled for.
    return serialize_to_c(NamedTupleFType("CTuple", fmt.struct_fields), x)


def deserialize_from_c(fmt: FType, obj: Any, c_obj: Any) -> None:
    """
    Deserialize a C-compatible object back to the original ftype.

    Args:
        fmt: FType of obj
        obj: The original object to update.
        c_obj: The C-compatible object to deserialize from.

    Returns:
        None
    """
    match fmt:
        case CArgumentFType():
            fmt.deserialize_from_c(obj, c_obj)
        case algebra.ftypes.FDTypeNumpy() | TupleFType():
            return
        case StructFType():
            deserialize_struct_from_c(fmt, obj, c_obj)
        case _:
            return


def deserialize_struct_from_c(fmt: StructFType, obj, c_struct: Any) -> None:
    if fmt.is_mutable:
        c_struct = c_struct.contents
    for name, field in fmt.struct_fields:
        value = getattr(c_struct, name) if c_type(field) is not None else None
        match field:
            case CArgumentFType() | MutableStructFType():
                # Buffers and mutable structs are updated in place.
                deserialize_from_c(field, fmt.struct_getattr(obj, name), value)
            case _ if fmt.is_mutable:
                # Immutable fields of a mutable struct are replaced.
                fmt.struct_setattr(obj, name, construct_from_c(field, value))
            case _:
                deserialize_from_c(field, fmt.struct_getattr(obj, name), value)


def construct_from_c(fmt: FType, c_obj: Any) -> Any:
    """
    Construct an object from a C-compatible ftype.

    Args:
        fmt: The ftype of the object.
        c_obj: The C-compatible object to construct from.

    Returns:
        An instance of the original object type.
    """
    match fmt:
        case asm.AssemblyKernelFType():
            return CKernel(c_obj, fmt)
        case CArgumentFType():
            return fmt.construct_from_c(c_obj)
        case algebra.complex_ | algebra.complex64 | algebra.complex128:
            return fmt(complex(c_obj.real, c_obj.imag))
        case algebra.ftypes.FDTypeNumpy():
            return fmt(c_obj.value if hasattr(c_obj, "value") else c_obj)
        case algebra.int_:
            return int(c_obj.value if hasattr(c_obj, "value") else c_obj)
        case algebra.float_:
            return float(c_obj.value if hasattr(c_obj, "value") else c_obj)
        case algebra.bool_:
            return bool(c_obj.value if hasattr(c_obj, "value") else c_obj)
        case algebra.none_:
            return None
        case TupleFType():
            return tuple_construct_from_c(fmt, c_obj)
        case StructFType():
            return struct_construct_from_c(fmt, c_obj)
        case _:
            return fmt(c_obj)


def struct_construct_from_c(fmt: StructFType, c_struct):
    if fmt.is_mutable:
        c_struct = c_struct.contents
    args = [
        construct_from_c(
            field, getattr(c_struct, name) if c_type(field) is not None else None
        )
        for name, field in fmt.struct_fields
    ]
    return fmt.from_fields(*args)


def tuple_construct_from_c(fmt: TupleFType, c_struct):
    return struct_construct_from_c(fmt, c_struct)


class CBufferFType(BufferFType, CArgumentFType, ABC):
    """
    Abstract base class for the ftype of buffers. The ftype defines how the
    data in a Buffer is organized and accessed.
    """

    @abstractmethod
    def c_length(self, ctx, buf):
        """
        Return C code which gets the length of a named buffer.
        """
        ...

    @abstractmethod
    def c_load(self, ctx, buf, idx):
        """
        Return C code which loads a named buffer at the given index.
        """
        ...

    @abstractmethod
    def c_store(self, ctx, buf, idx, val):
        """
        Return C code which stores a named buffer to the given index.
        """
        ...

    @abstractmethod
    def c_resize(self, ctx, buf, new_len):
        """
        Return C code which resizes a named buffer to the given length.
        """
        ...
