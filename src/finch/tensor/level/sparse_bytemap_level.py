from dataclasses import dataclass
from typing import Any

import numpy as np

from finch import finch_assembly as asm
from finch import finch_notation as ntn
from finch.algebra import FType, MutableStructFType, ffuncs, ftype, ftypes, is_dynamic
from finch.compile import looplets as lplt
from finch.finch_assembly import parse_assembly

from .level import (
    Level,
    LevelFType,
    SingleDimensionLevel,
    SingleDimensionLevelFType,
    exec_block,
    lower_heapsort,
)

# Julia leaves an unoccupied parent's pointer at 0, which interop shifts to -1.
_UNSET = -1


@dataclass(unsafe_hash=True)
class SparseByteMapLevelFType(SingleDimensionLevelFType, MutableStructFType):
    _lvl_t: LevelFType
    dimension_type: ftypes.FDTypeInteger = ftypes.intp
    # None only as constructor input, __post_init__ defaults these to buffers
    # of the child level's buffer factory.
    ptr_type: Any = None
    tbl_type: Any = None
    srt_type: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self._lvl_t, LevelFType):
            raise TypeError("SparseByteMapLevelFType lvl_t must be a level type")
        self.dimension_type = ftype(self.dimension_type)
        if self.ptr_type is None:
            self.ptr_type = self.buffer_factory(self.position_type)
        if self.tbl_type is None:
            self.tbl_type = self.buffer_factory(ftypes.bool_)
        if self.srt_type is None:
            self.srt_type = self.buffer_factory(self.position_type)

    @property
    def struct_name(self) -> str:
        return "SparseByteMapLevelFType"

    @property
    def struct_fields(self) -> list[tuple[str, FType]]:
        return [
            ("lvl", self.lvl_t),
            ("dimension", self.dimension_type),
            ("ptr", self.ptr_type),
            ("tbl", self.tbl_type),
            ("srt", self.srt_type),
            ("qos_fill", self.position_type),
            ("qos_stop", self.position_type),
        ]

    def __str__(self) -> str:
        return f"SparseByteMapLevelFType({self.lvl_t})"

    @property
    def ndim(self) -> int:
        return 1 + self.lvl_t.ndim

    @property
    def fill_type(self):
        return self.lvl_t.fill_type

    @property
    def element_type(self) -> FType:
        return self.lvl_t.element_type

    @property
    def shape_type(self) -> tuple[FType, ...]:
        return (self.dimension_type, *self.lvl_t.shape_type)

    @property
    def position_type(self) -> FType:
        return self.lvl_t.position_type

    @property
    def buffer_type(self) -> FType:
        return self.lvl_t.buffer_type

    @property
    def buffer_factory(self) -> Any:
        return self.lvl_t.buffer_factory

    @property
    def lvl_t(self) -> LevelFType:
        return self._lvl_t

    def level_cost(self, fields, stats, stats_factory, num_pos, lvl): ...

    def level_format_properties(self, n):
        return self.lvl_t.level_format_properties(n + 1)

    def level_default_protocols(self):
        return (ntn.Walk(), *self.lvl_t.level_default_protocols())

    def level_protocols(self):
        return (
            (ntn.Walk(), ntn.Gallop(), ntn.Follow(), ntn.Extrude(), ntn.Laminate()),
            *self.lvl_t.level_protocols(),
        )

    def construct(self, shape: tuple[Any, ...], *, pos: int) -> "SparseByteMapLevel":
        dimension = self.dimension_type(shape[0])
        child_pos = int(pos) * int(dimension)
        lvl = self.lvl_t.construct(shape=shape[1:], pos=child_pos)
        ptr = self.ptr_type(int(pos) + 1)
        for p in range(1, int(pos) + 1):
            ptr.store(p, _UNSET)
        return SparseByteMapLevel(
            lvl, dimension, ptr, self.tbl_type(child_pos), self.srt_type(0)
        )

    def __call__(self, val: Any) -> "SparseByteMapLevel":
        raise NotImplementedError(
            f"Level conversion not yet implemented for {type(self).__name__}"
        )

    def _bindings(self, lvl) -> dict[str, Any]:
        p_t = self.position_type
        l_t = self.ptr_type.length_type
        return {
            "ptr": asm.GetAttr(lvl, asm.Literal("ptr")),
            "tbl": asm.GetAttr(lvl, asm.Literal("tbl")),
            "srt": asm.GetAttr(lvl, asm.Literal("srt")),
            "n_ptr": asm.Length(asm.GetAttr(lvl, asm.Literal("ptr"))),
            "n_tbl": asm.Length(asm.GetAttr(lvl, asm.Literal("tbl"))),
            "to_len": asm.Literal(ffuncs.astype(l_t)),
            "to_pos": asm.Literal(ffuncs.astype(p_t)),
            "fld": asm.Literal(ffuncs.floordiv),
            "zero": asm.Literal(p_t(0)),
            "unset": asm.Literal(p_t(_UNSET)),
            "absent": asm.Literal(np.bool_(False)),
            "present": asm.Literal(np.bool_(True)),
        }

    def _var(self, ctx, name, type_=None):
        return asm.Variable(ctx.freshen(name), type_ or self.ptr_type.length_type)

    def level_lower_dim(self, ctx, lvl, r):
        if r == 0:
            return asm.GetAttr(lvl, asm.Literal("dimension"))
        return self.lvl_t.level_lower_dim(
            ctx, asm.GetAttr(lvl, asm.Literal("lvl")), r - 1
        )

    def level_lower_declare(self, ctx, lvl, init, op, shape, pos):
        l_t = self.ptr_type.length_type
        dimension = shape[0]
        if dimension.result_type != self.dimension_type:
            dimension = asm.Call(
                asm.Literal(ffuncs.astype(self.dimension_type)), (dimension,)
            )
        pos_stop, dim, q_stop, n_dirty, p, q, r, ptr_len, tbl_len = (
            self._var(ctx, name)
            for name in (
                "pos_stop",
                "dim",
                "q_stop",
                "n_dirty",
                "p",
                "q",
                "r",
                "ptr_len",
                "tbl_len",
            )
        )
        # Dirty positions are sorted, so visiting them streams through memory;
        # past about 1/16 of the positions, clearing them all is cheaper. Dirty
        # positions are found with the old dimension, before it is resized.
        expr = """finch
        pos_stop = to_len(pos)
        dim = to_len(lvl.dimension)
        n_dirty = to_len(lvl.qos_fill)
        if (mul(n_dirty, 16) > n_tbl)
            for (p in 0:n_ptr)
                ptr[p] = unset
            end
            for (q in 0:n_tbl)
                tbl[q] = absent
            end
        else
            for (r in 0:n_dirty)
                q = to_len(srt[r])
                p = fld(q, dim)
                ptr[p] = unset
                ptr[add(p, 1)] = unset
                tbl[q] = absent
            end
        end
        """
        exec_block(
            ctx, parse_assembly(expr, locals() | self._bindings(lvl), position_type=l_t)
        )
        child = asm.GetAttr(lvl, asm.Literal("lvl"))
        if self.lvl_t.supports_reassembly:
            # The child holds the fill wherever this level wasn't written, so
            # only the cleared positions are reset, instead of declaring it.
            bindings = self._bindings(lvl)
            n_tbl = bindings["n_tbl"]
            one = ctx.block()
            one.exec(
                asm.Assign(
                    q, asm.Call(bindings["to_len"], (asm.Load(bindings["srt"], r),))
                )
            )
            self.lvl_t.level_lower_assemble(
                one,
                child,
                q,
                asm.Call(asm.Literal(ffuncs.add), (q, asm.Literal(l_t(1)))),
            )
            every = ctx.block()
            self.lvl_t.level_lower_assemble(every, child, asm.Literal(l_t(0)), n_tbl)
            many = asm.Call(
                asm.Literal(ffuncs.gt),
                (
                    asm.Call(asm.Literal(ffuncs.mul), (n_dirty, asm.Literal(l_t(16)))),
                    n_tbl,
                ),
            )
            ctx.exec(
                asm.IfElse(
                    many,
                    asm.Block(tuple(every.emit())),
                    asm.ForLoop(
                        r, asm.Literal(l_t(0)), n_dirty, asm.Block(tuple(one.emit()))
                    ),
                )
            )
        expr = """finch
        lvl.qos_fill = zero
        lvl.dimension = dimension
        dim = to_len(lvl.dimension)
        q_stop = mul(pos_stop, dim)
        ptr_len = n_ptr
        if (ptr_len < add(pos_stop, 1))
            resize(ptr, add(pos_stop, 1))
            for (p in ptr_len:pos_stop + 1)
                ptr[p] = unset
            end
        end
        tbl_len = n_tbl
        if (tbl_len < q_stop)
            resize(tbl, q_stop)
            for (q in tbl_len:q_stop)
                tbl[q] = absent
            end
        end
        ptr[0] = zero
        """
        exec_block(
            ctx, parse_assembly(expr, locals() | self._bindings(lvl), position_type=l_t)
        )
        if not self.lvl_t.supports_reassembly:
            child_pos = asm.Call(asm.Literal(ffuncs.mul), (pos, dim))
            self.lvl_t.level_lower_declare(ctx, child, init, op, shape[1:], child_pos)
        self.lvl_t.level_lower_assemble(ctx, child, tbl_len, q_stop)

    def level_lower_assemble(self, ctx, lvl, start, stop):
        l_t = self.ptr_type.length_type
        p_start, p_stop, dim, q_start, q_stop, p, q, ptr_len, tbl_len, old = (
            self._var(ctx, name)
            for name in (
                "p_start",
                "p_stop",
                "dim",
                "q_start",
                "q_stop",
                "p",
                "q",
                "ptr_len",
                "tbl_len",
                "old",
            )
        )
        # Existing storage is already clean; only initialize what this call grows.
        expr = """finch
        p_start = to_len(start)
        p_stop = to_len(stop)
        dim = to_len(lvl.dimension)
        q_start = mul(p_start, dim)
        q_stop = mul(p_stop, dim)
        ptr_len = n_ptr
        if (ptr_len < add(p_stop, 1))
            resize(ptr, add(p_stop, 1))
        end
        old = max(add(p_start, 1), ptr_len)
        for (p in old:p_stop + 1)
            ptr[p] = unset
        end
        tbl_len = n_tbl
        old = max(q_start, tbl_len)
        if (tbl_len < q_stop)
            resize(tbl, q_stop)
        end
        for (q in old:q_stop)
            tbl[q] = absent
        end
        """
        exec_block(
            ctx, parse_assembly(expr, locals() | self._bindings(lvl), position_type=l_t)
        )
        self.lvl_t.level_lower_assemble(
            ctx, asm.GetAttr(lvl, asm.Literal("lvl")), old, q_stop
        )

    def level_lower_thaw(self, ctx, lvl, op, pos):
        return self.lvl_t.level_lower_thaw(
            ctx,
            asm.GetAttr(lvl, asm.Literal("lvl")),
            op,
            asm.Call(
                asm.Literal(ffuncs.mul),
                (pos, asm.GetAttr(lvl, asm.Literal("dimension"))),
            ),
        )

    def level_lower_freeze(self, ctx, lvl, op, pos):
        l_t = self.ptr_type.length_type
        pos_stop, dim, n, r, p, p_prev = (
            self._var(ctx, name)
            for name in ("pos_stop", "dim", "n", "r", "p", "p_prev")
        )
        bindings = locals() | self._bindings(lvl) | {"unset_len": asm.Literal(l_t(-1))}
        exec_block(
            ctx,
            parse_assembly(
                """finch
                pos_stop = to_len(pos)
                dim = to_len(lvl.dimension)
                if (add(pos_stop, 1) < n_ptr)
                    resize(ptr, add(pos_stop, 1))
                end
                if (mul(pos_stop, dim) < n_tbl)
                    resize(tbl, mul(pos_stop, dim))
                end
                n = to_len(lvl.qos_fill)
                resize(srt, n)
                """,
                bindings,
                position_type=l_t,
            ),
        )
        lower_heapsort(
            ctx,
            bindings["srt"],
            n,
            lambda a, b: asm.Call(asm.Literal(ffuncs.lt), (a, b)),
        )
        # Bounds are only written around occupied parents, so ptr[p] stays
        # unset for the others.
        exec_block(
            ctx,
            parse_assembly(
                """finch
                p_prev = unset_len
                for (r in 0:n)
                    p = fld(to_len(srt[r]), dim)
                    if (p != p_prev)
                        ptr[add(p_prev, 1)] = to_pos(r)
                        ptr[p] = to_pos(r)
                    end
                    p_prev = p
                end
                ptr[add(p_prev, 1)] = lvl.qos_fill
                lvl.qos_stop = lvl.qos_fill
                """,
                bindings,
                position_type=l_t,
            ),
        )
        return self.lvl_t.level_lower_freeze(
            ctx,
            asm.GetAttr(lvl, asm.Literal("lvl")),
            op,
            asm.Call(asm.Literal(ffuncs.mul), (pos, dim)),
        )

    def level_lower_increment(self, ctx, lvl, op, val, pos):
        raise NotImplementedError(
            "SparseByteMapLevelFType does not support level_lower_increment."
        )

    def level_lower_unwrap(self, ctx, lvl, pos):
        raise NotImplementedError(
            "SparseByteMapLevelFType does not support level_lower_unwrap."
        )

    def level_unfurl(self, ctx, lvl: ntn.Fiber, ext, mode: ntn.AccessMode, proto, pos):
        match mode:
            case ntn.Update():
                return self.level_unfurl_update(ctx, lvl, ext, mode, proto, pos)
        level = lvl.lvl
        lvl_o = ctx(level)
        p_t = self.position_type
        r, r_stop, q_offset, i_stop, i_last = (
            asm.Variable(ctx.freshen(name), p_t)
            for name in ("r", "r_stop", "q_offset", "i_stop", "i_last")
        )
        seeking = asm.Variable(ctx.freshen("seeking"), ftypes.bool_)
        fill = (
            ntn.Value(self.lower_fill(lvl_o), self.element_type)
            if is_dynamic(self.fill_type)
            else ntn.Literal(self.fill_type.value)
        )
        full = ntn.Full(
            fill,
            tuple(
                ntn.Value(self.level_lower_dim(ctx, lvl_o, r), self.shape_type[r])
                for r in range(1, self.ndim)
            ),
        )
        match proto:
            case ntn.DefaultProtocol() | ntn.Walk():
                step = lplt.Stepper
            case ntn.Gallop():
                step = lplt.Jumper
            case ntn.Follow():
                return self._level_unfurl_follow(ctx, lvl, pos, full)
            case _:
                raise NotImplementedError(
                    f"SparseByteMapLevelFType does not support the {proto} protocol."
                )
        bindings = locals() | self._bindings(lvl_o)
        bindings |= {
            "one": asm.Literal(p_t(1)),
            "dimension": asm.Call(
                asm.Literal(ffuncs.astype(p_t)),
                (asm.GetAttr(lvl_o, asm.Literal("dimension")),),
            ),
        }

        def parse(expr, **kwargs):
            return parse_assembly(
                expr, bindings | kwargs, position_type=self.ptr_type.length_type
            )

        def stepper_preamble(ctx):
            return parse("""finch
            if (r < r_stop)
                i_stop = sub(srt[to_len(r)], q_offset)
            else
                i_stop = dimension
            end
            """)

        def thunk_preamble(ctx, idx):
            # An unoccupied parent's ptr is unset, though the next one's isn't.
            return parse("""finch
            q_offset = mul(to_pos(pos), dimension)
            r = ptr[to_len(pos)]
            r_stop = ptr[to_len(add(pos, 1))]
            if (r < zero)
                r = zero
                r_stop = zero
            end
            i_stop = dimension
            i_last = unset
            if (r < r_stop)
                i_stop = sub(srt[to_len(r)], q_offset)
                i_last = sub(srt[to_len(sub(r_stop, one))], q_offset)
            end
            """)

        def seek_fn(ctx, ext):
            seek = parse(
                """finch
                seeking = true
                while (seeking)
                    seeking = false
                    if (add(r, one) < r_stop)
                        if (srt[to_len(r)] < add(q_offset, to_pos(start)))
                            r = add(r, one)
                            seeking = true
                        end
                    end
                end
                """,
                start=ctx.ctx(ext.get_start()),
            )
            return asm.Block((*seek.bodies, *stepper_preamble(ctx).bodies))

        def chunk_tail_fn(ctx, idx):
            pos_2 = asm.Variable(ctx.freshen(idx, f"_pos_{self.ndim - 1}"), p_t)
            exec_block(ctx, parse("finch\npos_2 = srt[to_len(r)]", pos_2=pos_2))
            return lplt.Run(
                ntn.Fiber(ntn.Child(level), ntn.Value(pos_2, p_t), (*lvl.idxs, idx))
            )

        return lplt.Thunk(
            preamble=thunk_preamble,
            body=lambda ctx, ext: lplt.Sequence(
                head=lambda ctx, idx: step(
                    preamble=stepper_preamble,
                    stop=lambda ctx: ntn.Variable(i_stop.name, p_t),
                    chunk=lplt.Sequence(
                        head=lambda ctx, idx: lplt.Run(full),
                        split=lambda ctx, ext: ntn.Variable(i_stop.name, p_t),
                        tail=chunk_tail_fn,
                    ),
                    next=lambda ctx: asm.Assign(
                        r, asm.Call(asm.Literal(ffuncs.add), (r, asm.Literal(p_t(1))))
                    ),
                    seek=seek_fn,
                ),
                split=lambda ctx, idx: ntn.Call(
                    ntn.L(ffuncs.add),
                    (ntn.Variable(i_last.name, p_t), ext.get_unit()),
                ),
                tail=lambda ctx, idx: lplt.Run(full),
            ),
        )

    def _level_unfurl_follow(self, ctx, fiber, pos, full):
        lvl = ctx(fiber.lvl)
        p_t = self.position_type

        def lookup(ctx, idx):
            q = asm.Variable(ctx.freshen("q"), p_t)
            found = asm.Variable(ctx.freshen("found"), ftypes.bool_)
            exec_block(
                ctx,
                parse_assembly(
                    """finch
                    q = add(mul(to_pos(pos), dimension), to_pos(i))
                    found = false
                    if (to_len(q) < n_tbl)
                        if (tbl[to_len(q)] == present)
                            found = true
                        end
                    end
                    """,
                    self._bindings(lvl)
                    | {
                        "q": q,
                        "found": found,
                        "pos": pos,
                        "i": ctx.ctx(idx),
                        "dimension": asm.Call(
                            asm.Literal(ffuncs.astype(p_t)),
                            (asm.GetAttr(lvl, asm.Literal("dimension")),),
                        ),
                    },
                    position_type=self.ptr_type.length_type,
                ),
            )
            return lplt.Switch(
                found,
                lplt.Run(
                    ntn.Fiber(
                        ntn.Child(fiber.lvl),
                        ntn.Value(q, p_t),
                        (*fiber.idxs, idx),
                    )
                ),
                lplt.Run(full),
            )

        return lplt.Lookup(lookup)

    def level_unfurl_update(self, ctx, fiber, ext, mode, proto, pos):
        match proto:
            case ntn.DefaultProtocol() | ntn.Extrude() | ntn.Laminate():
                pass
            case _:
                raise NotImplementedError(
                    f"SparseByteMapLevelFType does not support the {proto} protocol."
                )
        lvl = ctx(fiber.lvl)
        p_t = self.position_type
        bindings = self._bindings(lvl) | {
            "lvl": lvl,
            "one": asm.Literal(p_t(1)),
        }

        def lookup(ctx, idx):
            q = asm.Variable(ctx.freshen("q"), p_t)
            dirty = ntn.Variable(ctx.freshen("dirty"), ftypes.bool_)
            dirty_asm = ctx.ctx(dirty)
            local = bindings | {"q": q, "dirty": dirty_asm, "pos": pos}

            def prepare(ctx, _):
                return parse_assembly(
                    """finch
                    q = add(mul(to_pos(pos), to_pos(lvl.dimension)), to_pos(idx))
                    dirty = false
                    """,
                    local | {"idx": ctx.ctx(idx)},
                )

            def finish(ctx, _):
                written = parse_assembly(
                    """finch
                    if (tbl[to_len(q)] == absent)
                        tbl[to_len(q)] = present
                        if (lvl.qos_fill == lvl.qos_stop)
                            if (lvl.qos_stop == zero)
                                lvl.qos_stop = one
                            else
                                lvl.qos_stop = mul(lvl.qos_stop, 2)
                            end
                            if (length_srt < to_len(lvl.qos_stop))
                                resize(srt, to_len(lvl.qos_stop))
                            end
                        end
                        srt[to_len(lvl.qos_fill)] = q
                        lvl.qos_fill = add(lvl.qos_fill, one)
                    end
                    """,
                    local | {"length_srt": asm.Length(bindings["srt"])},
                    position_type=p_t,
                )
                match fiber:
                    case ntn.HollowFiber(dirty=parent_dirty):
                        written = asm.Block(
                            (
                                asm.Assign(ctx.ctx(parent_dirty), asm.Literal(True)),
                                *written.bodies,
                            )
                        )
                return asm.If(dirty_asm, written)

            return lplt.Thunk(
                preamble=prepare,
                body=lambda ctx, ext: lplt.Run(
                    ntn.HollowFiber(
                        ntn.Child(fiber.lvl),
                        ntn.Value(q, p_t),
                        (*fiber.idxs, idx),
                        dirty=dirty,
                    )
                ),
                epilogue=finish,
            )

        return lplt.Lookup(lookup)

    def from_fields(
        self, lvl, dimension, ptr, tbl, srt, qos_fill=None, qos_stop=None
    ) -> "SparseByteMapLevel":
        return SparseByteMapLevel(lvl, dimension, ptr, tbl, srt, qos_fill, qos_stop)


def sparse_bytemap(lvl_t, dimension_type=None):
    """Create a level that marks its stored slices in a table with one entry per index.

    Alongside the table, the level keeps a list of the stored indices, so it can
    both look up an index directly and visit only the stored slices.

    Args:
        lvl_t: The format of the level below this one.
        dimension_type: The index type. Defaults to `finch.intp`.

    Returns:
        A `SparseByteMapLevelFType`.

    Examples:
        Build a format whose rows are byte maps and an empty 4 x 3 tensor in it:

        >>> import finch
        >>> fmt = finch.fiber_tensor(
        ...     finch.dense(finch.sparse_bytemap(finch.element(0.0), finch.intp))
        ... )
        >>> fmt.ndim
        2
        >>> A = fmt.construct((4, 3))
        >>> tuple(int(n) for n in A.shape)
        (4, 3)
    """
    return SparseByteMapLevelFType(lvl_t, dimension_type or ftypes.intp)


@dataclass
class SparseByteMapLevel(SingleDimensionLevel):
    """Byte map with sorted, zero-based packed child positions in ``srt``.

    Each child position is ``parent * dimension + index``; ``ptr`` groups
    these positions by parent, and ``tbl`` marks the stored children. An
    occupied parent ``p`` owns ``srt[ptr[p]:ptr[p + 1]]``, while an unoccupied
    parent's ``ptr[p]`` is -1. While assembling, ``srt[:qos_fill]`` lists the
    stored children in insertion order, and ``qos_stop`` is its capacity.
    """

    lvl: Level
    dimension: np.integer
    ptr: Any | None = None
    tbl: Any | None = None
    srt: Any | None = None
    qos_fill: Any = None
    qos_stop: Any = None

    def __post_init__(self) -> None:
        if self.ptr is None:
            self.ptr = self.lvl.buffer_factory(self.lvl.position_type)(1)
        if self.tbl is None:
            self.tbl = self.lvl.buffer_factory(ftypes.bool_)(0)
        if self.srt is None:
            self.srt = self.lvl.buffer_factory(self.lvl.position_type)(0)
        p_t = self.lvl.position_type
        self.qos_fill = p_t(
            self.srt.length() if self.qos_fill is None else self.qos_fill
        )
        self.qos_stop = p_t(
            self.srt.length() if self.qos_stop is None else self.qos_stop
        )

    @property
    def shape(self) -> tuple:
        return (self.dimension, *self.lvl.shape)

    @property
    def ftype(self) -> SparseByteMapLevelFType:
        return SparseByteMapLevelFType(  # type: ignore[abstract]
            self.lvl.ftype,
            ftype(self.dimension),
            ftype(self.ptr),
            ftype(self.tbl),
            ftype(self.srt),
        )

    @property
    def val(self) -> Any:
        return self.lvl.val

    def __str__(self) -> str:
        return f"SparseByteMapLevel(lvl={self.lvl}, dim={self.dimension})"
