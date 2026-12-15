import pytest

import numpy as np

import finch
from finch.algebra import TensorFType, ffuncs
from finch.algebra.ftypes import ftype
from finch.autoschedule import (
    DefaultLogicFactorizer,
    DefaultLoopOrderer,
    LogicCapture,
    normalize_names,
)
from finch.autoschedule.default_schedulers import COMPILE_NUMBA, INTERPRET_NOTATION
from finch.autoschedule.factorizer.optimize import (
    isolate_aggregates,
    lift_fields,
    optimize,
    propagate_copy_queries,
    propagate_map_queries,
    propagate_map_queries_backward,
    propagate_transpose_queries,
)
from finch.autoschedule.formatter.formatter import DefaultLogicFormatter
from finch.autoschedule.loop_orderer.loop_ordering import (
    concordize,
    heuristic_loop_order,
)
from finch.autoschedule.stages import ScopedForm
from finch.autoschedule.tensor_stats import DenseStatsFactory
from finch.autoschedule.util import flatten_plans, fuse_loop_order, push_fields
from finch.finch_logic import (
    Aggregate,
    Alias,
    Field,
    Fuse,
    HardAlias,
    Literal,
    MapJoin,
    Plan,
    Produces,
    Query,
    Relabel,
    Reorder,
    Table,
)
from finch.interface.constructor import to_numpy
from finch.symbolic.gensym import _sg

from .conftest import reset_name_counts


def test_propagate_map_queries():
    plan = Plan(
        (
            Query(
                Table(HardAlias("A10"), ()),
                MapJoin(Literal("+"), (Literal(0), Literal("[1,2,3]"))),
            ),
            Query(Table(HardAlias("A11"), ()), Table(HardAlias("A10"), ())),
            Produces((HardAlias("A11"),)),
        )
    )
    expected = Plan(
        (
            Query(
                Table(HardAlias("A11"), ()),
                Relabel(MapJoin(Literal("+"), (Literal(0), Literal("[1,2,3]"))), ()),
            ),
            Produces((HardAlias("A11"),)),
        )
    )

    result = propagate_map_queries(plan)
    assert result == expected


def test_propagate_map_queries_backward():
    plan = Plan(
        (
            Query(
                Table(HardAlias("A0"), (Field("i0"), Field("i1"))),
                Table(HardAlias("A1"), (Field("i0"), Field("i1"))),
            ),
            Query(
                Table(HardAlias("table-1"), (Field("i0"), Field("i1"))),
                Table(HardAlias("A0"), (Field("i0"), Field("i1"))),
            ),
            Query(
                Table(HardAlias("map-join-1"), (Field("i2"), Field("i4"))),
                MapJoin(
                    Literal(ffuncs.mul),
                    (
                        Table(Literal(10), (Field("i2"),)),
                        Aggregate(
                            Literal(ffuncs.add),
                            Literal(0),
                            Table(Literal(10), (Field("i2"), Field("i3"), Field("i4"))),
                            (Field("i3"),),
                        ),
                    ),
                ),
            ),
            Query(
                Table(HardAlias("aggregate-1"), ()),
                Aggregate(
                    Literal(ffuncs.add),
                    Literal(10),
                    Aggregate(
                        Literal(ffuncs.add),
                        Literal(0),
                        Table(HardAlias("A2"), ()),
                        (Field("i5"),),
                    ),
                    (Field("i6"),),
                ),
            ),
            Query(
                Table(HardAlias("aggregate-2"), (Field("i10"),)),
                Aggregate(
                    Literal(ffuncs.add),
                    Literal(0),
                    Reorder(
                        Aggregate(
                            Literal(ffuncs.add),
                            Literal(0),
                            Table(
                                HardAlias("A3"),
                                (Field("i10"), Field("i7"), Field("i9"), Field("i8")),
                            ),
                            (Field("i7"), Field("i8")),
                        ),
                        (Field("i9"), Field("i10")),
                    ),
                    (Field("i9"),),
                ),
            ),
            Produces(()),
        )
    )

    expected = Plan(
        (
            Plan(()),
            Query(
                Table(HardAlias("table-1"), (Field("i0"), Field("i1"))),
                Table(HardAlias("A1"), (Field("i0"), Field("i1"))),
            ),
            Query(
                Table(HardAlias("map-join-1"), (Field("i2"), Field("i4"))),
                Aggregate(
                    Literal(ffuncs.add),
                    Literal(0),
                    MapJoin(
                        Literal(ffuncs.mul),
                        (
                            Table(Literal(10), (Field("i2"),)),
                            Table(Literal(10), (Field("i2"), Field("i3"), Field("i4"))),
                        ),
                    ),
                    (Field("i3"),),
                ),
            ),
            Query(
                Table(HardAlias("aggregate-1"), ()),
                Aggregate(
                    Literal(ffuncs.add),
                    Literal(10),
                    Table(HardAlias("A2"), ()),
                    (Field("i5"), Field("i6")),
                ),
            ),
            Query(
                Table(HardAlias("aggregate-2"), (Field("i10"),)),
                Aggregate(
                    Literal(ffuncs.add),
                    Literal(0),
                    Reorder(
                        Table(
                            HardAlias("A3"),
                            (Field("i10"), Field("i7"), Field("i9"), Field("i8")),
                        ),
                        (Field("i9"), Field("i7"), Field("i10"), Field("i8")),
                    ),
                    (Field("i7"), Field("i8"), Field("i9")),
                ),
            ),
            Produces(()),
        )
    )

    result = propagate_map_queries_backward(plan)
    assert result == expected


def test_isolate_aggregates():
    plan = Plan(
        (
            Query(
                Table(HardAlias("A0"), (Field("i3"),)),
                Aggregate(
                    Literal(ffuncs.add),
                    Literal(0),
                    Aggregate(
                        Literal(ffuncs.mul),
                        Literal(1),
                        Table(Literal(10), (Field("i1"), Field("i2"), Field("i3"))),
                        (Field("i2"),),
                    ),
                    (Field("i1"),),
                ),
            ),
        )
    )

    expected = Plan(
        (
            Plan(
                (
                    Query(
                        Table(
                            HardAlias(f"#A#{_sg.counter}"), (Field("i1"), Field("i3"))
                        ),
                        Aggregate(
                            Literal(ffuncs.mul),
                            Literal(1),
                            Table(Literal(10), (Field("i1"), Field("i2"), Field("i3"))),
                            (Field("i2"),),
                        ),
                    ),
                    Query(
                        Table(HardAlias("A0"), (Field("i3"),)),
                        Aggregate(
                            Literal(ffuncs.add),
                            Literal(0),
                            Table(
                                HardAlias(f"#A#{_sg.counter}"),
                                (Field("i1"), Field("i3")),
                            ),
                            (Field("i1"),),
                        ),
                    ),
                )
            ),
        )
    )

    result = isolate_aggregates(plan)
    assert result == expected


def test_push_fields():
    plan = Plan(
        (
            (
                Query(
                    Table(HardAlias("relabel-1"), (Field("B1"), Field("B2"))),
                    Relabel(
                        MapJoin(
                            Literal("+"),
                            (
                                Table(Literal("tbl1"), (Field("A1"), Field("A2"))),
                                Table(Literal("tbl2"), (Field("A2"), Field("A1"))),
                            ),
                        ),
                        (Field("B1"), Field("B2")),
                    ),
                )
            ),
            Query(
                Table(HardAlias("relabel-2"), (Field("B1"), Field("B3"))),
                Relabel(
                    Aggregate(
                        Literal("+"),
                        Literal(0),
                        Table(Literal(""), (Field("A1"), Field("A2"), Field("A3"))),
                        (Field("A2"),),
                    ),
                    (Field("B1"), Field("B3")),
                ),
            ),
            Query(
                Table(HardAlias("reorder-1"), (Field("A3"), Field("A1"))),
                Aggregate(
                    Literal("+"),
                    Literal(0),
                    Table(Literal(""), (Field("A1"), Field("A2"), Field("A3"))),
                    (Field("A2"),),
                ),
            ),
        )
    )

    expected = Plan(
        (
            Query(
                Table(HardAlias("relabel-1"), (Field(name="B1"), Field(name="B2"))),
                MapJoin(
                    op=Literal(val="+"),
                    args=(
                        Table(
                            tns=Literal(val="tbl1"),
                            idxs=(Field(name="B1"), Field(name="B2")),
                        ),
                        Table(
                            tns=Literal(val="tbl2"),
                            idxs=(Field(name="B2"), Field(name="B1")),
                        ),
                    ),
                ),
            ),
            Query(
                Table(HardAlias("relabel-2"), (Field(name="B1"), Field(name="B3"))),
                Aggregate(
                    op=Literal(val="+"),
                    init=Literal(val=0),
                    arg=Table(
                        tns=Literal(val=""),
                        idxs=(Field(name="B1"), Field(name="A2"), Field(name="B3")),
                    ),
                    idxs=(Field(name="A2"),),
                ),
            ),
            Query(
                Table(HardAlias("reorder-1"), (Field("A3"), Field("A1"))),
                Aggregate(
                    Literal("+"),
                    Literal(0),
                    Reorder(
                        Table(Literal(""), (Field("A1"), Field("A2"), Field("A3"))),
                        (Field("A3"), Field("A2"), Field("A1")),
                    ),
                    (Field("A2"),),
                ),
            ),
        )
    )

    result = push_fields(plan)
    assert result == expected


def test_propagate_copy_queries():
    plan = Plan(
        (
            Query(
                Table(HardAlias("A0"), (Field("i0"),)),
                Table(HardAlias("A0"), (Field("i0"),)),
            ),
            Query(
                Table(HardAlias("A1"), (Field("i1"),)),
                Table(HardAlias("A2"), (Field("i1"),)),
            ),
            Query(
                Table(HardAlias("A1"), (Field("i1"),)),
                Table(Literal(0), (Field("i1"),)),
            ),
            Produces((HardAlias("A1"),)),
        )
    )

    expected = Plan(
        (
            Plan(),
            Plan(),
            Query(
                Table(HardAlias("A2"), (Field("i1"),)),
                Table(Literal(0), (Field("i1"),)),
            ),
            Produces((HardAlias("A2"),)),
        )
    )

    result = propagate_copy_queries(plan, {})
    assert result == expected


def test_propagate_transpose_queries():
    plan = Plan(
        (
            Query(
                Table(HardAlias("A1"), (Field("j1"), Field("j2"))),
                Relabel(
                    Table(
                        HardAlias("XD"),
                        (Field("i1"), Field("i2")),
                    ),
                    (Field("j1"), Field("j2")),
                ),
            ),
            Query(
                Table(HardAlias("A2"), (Field("j2"), Field("j1"))),
                Table(HardAlias("A1"), (Field("j1"), Field("j2"))),
            ),
            Produces((HardAlias("A2"),)),
        )
    )

    expected = Plan(
        (
            Query(
                Table(HardAlias("A2"), (Field("j2"), Field("j1"))),
                Table(HardAlias("XD"), (Field("j1"), Field("j2"))),
            ),
            Produces((HardAlias("A2"),)),
        )
    )

    result = propagate_transpose_queries(plan)
    assert result == expected


def test_lift_fields():
    plan = Plan(
        (
            Query(
                Table(HardAlias("A_#"), (Field("i1"),)),
                Aggregate(
                    Literal("*"),
                    Literal(1),
                    Table(Literal(2), (Field("i1"), Field("i2"))),
                    (Field("i2"),),
                ),
            ),
            Query(
                Table(HardAlias("A0"), (Field("i1"), Field("i2"))),
                MapJoin(
                    Literal("*"),
                    (
                        Table(Literal(2), (Field("i1"), Field("i2"))),
                        Table(Literal(4), (Field("i1"), Field("i2"))),
                    ),
                ),
            ),
            Query(
                Table(HardAlias("A0"), (Field("i1"), Field("i2"))),
                MapJoin(
                    Literal("*"),
                    (
                        Table(Literal(2), (Field("i1"), Field("i2"))),
                        Table(Literal(4), (Field("i1"), Field("i2"))),
                    ),
                ),
            ),
        )
    )

    expected = Plan(
        (
            Query(
                Table(HardAlias("A_#"), (Field("i1"),)),
                Aggregate(
                    Literal("*"),
                    Literal(1),
                    Reorder(
                        Table(Literal(2), (Field("i1"), Field("i2"))),
                        (Field("i1"), Field("i2")),
                    ),
                    (Field("i2"),),
                ),
            ),
            Query(
                Table(HardAlias("A0"), (Field("i1"), Field("i2"))),
                Reorder(
                    MapJoin(
                        Literal("*"),
                        (
                            Table(Literal(2), (Field("i1"), Field("i2"))),
                            Table(Literal(4), (Field("i1"), Field("i2"))),
                        ),
                    ),
                    (Field("i1"), Field("i2")),
                ),
            ),
            Query(
                Table(HardAlias("A0"), (Field("i1"), Field("i2"))),
                Reorder(
                    MapJoin(
                        Literal("*"),
                        (
                            Table(Literal(2), (Field("i1"), Field("i2"))),
                            Table(Literal(4), (Field("i1"), Field("i2"))),
                        ),
                    ),
                    (Field("i1"), Field("i2")),
                ),
            ),
        )
    )

    result = lift_fields(plan)
    assert result == expected


def test_normalize_names():
    plan = Plan(
        (
            Query(
                Table(HardAlias("A0"), (Field("##foo#8"),)),
                Table(HardAlias("A0"), (Field("##foo#8"),)),
            ),
            Query(
                Table(HardAlias("A1"), (Field("##foo#1"),)),
                Table(HardAlias("A1"), (Field("##foo#1"),)),
            ),
            Query(
                Table(HardAlias("A2"), (Field("#2#foo"),)),
                Table(HardAlias("A2"), (Field("#2#foo"),)),
            ),
            Query(Table(HardAlias("##foo#9"), ()), Table(HardAlias("##foo#9"), ())),
            Query(
                Table(HardAlias("A4"), (Field("#10#A"),)),
                Table(HardAlias("A4"), (Field("#10#A"),)),
            ),
            Query(Table(HardAlias("bar"), ()), Table(HardAlias("bar"), ())),
            Query(
                Table(HardAlias("A5"), (Field("j"),)),
                Table(HardAlias("A5"), (Field("j"),)),
            ),
            Query(Table(HardAlias("##test#0"), ()), Table(HardAlias("##test#0"), ())),
        )
    )

    expected = Plan(
        (
            Query(
                Table(HardAlias("A"), (Field("i"),)),
                Table(HardAlias("A"), (Field("i"),)),
            ),
            Query(
                Table(HardAlias("A_2"), (Field("i_2"),)),
                Table(HardAlias("A_2"), (Field("i_2"),)),
            ),
            Query(
                Table(HardAlias("A_3"), (Field("i_3"),)),
                Table(HardAlias("A_3"), (Field("i_3"),)),
            ),
            Query(Table(HardAlias("A_4"), ()), Table(HardAlias("A_4"), ())),
            Query(
                Table(HardAlias("A_5"), (Field("i_4"),)),
                Table(HardAlias("A_5"), (Field("i_4"),)),
            ),
            Query(Table(HardAlias("A_6"), ()), Table(HardAlias("A_6"), ())),
            Query(
                Table(HardAlias("A_7"), (Field("i_5"),)),
                Table(HardAlias("A_7"), (Field("i_5"),)),
            ),
            Query(Table(HardAlias("A_8"), ()), Table(HardAlias("A_8"), ())),
        )
    )

    result, bindings = normalize_names(plan, {})
    assert result == expected


def test_normalize_names_renames_reduced_fields_apart():
    j, i, i_2 = Field("j"), Field("i"), Field("i_2")
    A, A_2, B = HardAlias("A"), HardAlias("A_2"), HardAlias("B")
    add, mul, zero = Literal(ffuncs.add), Literal(ffuncs.mul), Literal(0.0)
    prgm = MapJoin(mul, (Aggregate(add, zero, Table(A, (j,)), (j,)), Table(A, (j,))))
    result, _ = normalize_names(prgm, {})
    assert result == MapJoin(
        mul, (Aggregate(add, zero, Table(A, (i,)), (i,)), Table(A, (i_2,)))
    )
    # A field which an enclosing Fuse loops over is the same field inside it.
    prgm = Fuse(j, Query(Table(B, ()), Aggregate(add, zero, Table(A, (j,)), (j,))))
    result, _ = normalize_names(prgm, {})
    assert result == Fuse(
        i, Query(Table(A, ()), Aggregate(add, zero, Table(A_2, (i,)), (i,)))
    )


@pytest.mark.parametrize("scheduler", [INTERPRET_NOTATION, COMPILE_NUMBA])
def test_scheduler_scopes_reduced_fields(scheduler):
    j, k = Field("j"), Field("k")
    add, mul, zero = Literal(ffuncs.add), Literal(ffuncs.mul), Literal(0.0)
    t = Table(Literal(finch.asarray(np.ones((4, 4)))), (j, k))
    # The sum of t is 16 wherever it is used, though it reduces j and k.
    total = Aggregate(add, zero, t, (j, k))
    prgm = Aggregate(add, zero, MapJoin(mul, (total, t)), (j, k))
    assert float(to_numpy(scheduler(prgm).tns)) == 256.0


def test_scoped_form_requires_reduced_fields_to_be_unique():
    A, B, C = HardAlias("A"), HardAlias("B"), HardAlias("C")
    i, j, k, m = Field("i"), Field("j"), Field("k"), Field("m")
    add, mul, zero = Literal(ffuncs.add), Literal(ffuncs.mul), Literal(0.0)
    ftypes: dict[Alias, TensorFType] = {A: ftype(finch.asarray(np.ones((2, 2))))}

    def validate(*bodies):
        ScopedForm.validate_inputs(Plan(bodies), ftypes, {}, DenseStatsFactory())

    total = Aggregate(add, zero, Table(A, (i, j)), (i, j))
    with pytest.raises(ValueError, match="used outside it"):
        validate(
            Query(Table(B, (i, j)), MapJoin(mul, (total, Table(A, (i, j))))),
            Produces((B,)),
        )
    # The factorizer may inline one query into another.
    with pytest.raises(ValueError, match="used outside it"):
        validate(
            Query(Table(C, ()), total),
            Query(Table(B, (i, j)), Table(A, (i, j))),
            Produces((B, C)),
        )
    renamed = Aggregate(add, zero, Table(A, (k, m)), (k, m))
    validate(
        Query(Table(B, (i, j)), MapJoin(mul, (renamed, Table(A, (i, j))))),
        Produces((B,)),
    )
    # The Fuse of a reduced field loops over it outside the aggregate.
    query = Query(Table(C, (i,)), Aggregate(add, zero, Table(A, (i, j)), (j,)))
    validate(fuse_loop_order(query, (i, j)), Produces((C,)))


def test_concordize():
    # A0 is read transposed under the loop order of A1, so it needs a
    # swizzled copy. A2 reads A0 in storage order and needs none.
    def overwrite(arg):
        return Aggregate(Literal(ffuncs.overwrite), Literal(0), arg, ())

    i0, i1 = Field("i0"), Field("i1")
    plan = Plan(
        (
            Query(Table(HardAlias("A0"), (i0, i1)), Table(Literal(0), (i0, i1))),
            fuse_loop_order(
                Query(
                    Table(HardAlias("A1"), (i1, i0)),
                    overwrite(Table(HardAlias("A0"), (i0, i1))),
                ),
                (i1, i0),
            ),
            fuse_loop_order(
                Query(
                    Table(HardAlias("A2"), (i0, i1)),
                    overwrite(Table(HardAlias("A0"), (i0, i1))),
                ),
                (i0, i1),
            ),
            Produces((HardAlias("A1"), HardAlias("A2"))),
        )
    )

    expected = Plan(
        (
            Query(Table(HardAlias("A0"), (i0, i1)), Table(Literal(0), (i0, i1))),
            Query(
                Table(HardAlias("A0_4"), (Field("i_1"), Field("i_0"))),
                Table(HardAlias("A0"), (Field("i_0"), Field("i_1"))),
            ),
            fuse_loop_order(
                Query(
                    Table(HardAlias("A1"), (i1, i0)),
                    overwrite(Table(HardAlias("A0_4"), (i1, i0))),
                ),
                (i1, i0),
            ),
            fuse_loop_order(
                Query(
                    Table(HardAlias("A2"), (i0, i1)),
                    overwrite(Table(HardAlias("A0"), (i0, i1))),
                ),
                (i0, i1),
            ),
            Produces((HardAlias("A1"), HardAlias("A2"))),
        )
    )

    result = concordize(plan, bindings={})
    assert result == expected


def test_heuristic_loop_order():
    plan = Plan(
        (
            Query(
                Table(HardAlias("C"), (Field("i0"), Field("i2"))),
                Aggregate(
                    Literal(ffuncs.add),
                    Literal(0),
                    Reorder(
                        MapJoin(
                            Literal(ffuncs.mul),
                            (
                                Reorder(
                                    Table(HardAlias("A"), (Field("i0"), Field("i1"))),
                                    (Field("i0"), Field("i1")),
                                ),
                                Reorder(
                                    Table(HardAlias("B"), (Field("i1"), Field("i2"))),
                                    (Field("i1"), Field("i2")),
                                ),
                            ),
                        ),
                        (Field("i0"), Field("i2"), Field("i1")),
                    ),
                    (Field("i1"),),
                ),
            ),
            Produces((HardAlias("C"),)),
        )
    )

    # The output stores i0 before i2, and A and B read i0 before i1 before i2,
    # so the loops agree with all of them.
    expected = Plan(
        (
            fuse_loop_order(plan.bodies[0], (Field("i0"), Field("i1"), Field("i2"))),
            Produces((HardAlias("C"),)),
        )
    )

    result = heuristic_loop_order(plan)
    assert result == expected


def test_flatten_plans():
    plan = Plan(
        (
            Plan(
                (
                    Query(
                        Table(HardAlias("A0"), (Field("i0"),)),
                        Table(HardAlias("A0"), (Field("i0"),)),
                    ),
                    Query(
                        Table(HardAlias("A1"), (Field("i0"),)),
                        Table(HardAlias("A1"), (Field("i0"),)),
                    ),
                )
            ),
            Query(Table(HardAlias("A2"), ()), Table(HardAlias("A2"), ())),
            Plan(
                (
                    Plan(
                        (
                            Query(
                                Table(HardAlias("A3"), (Field("i3"),)),
                                Table(HardAlias("A3"), (Field("i3"),)),
                            ),
                            Produces((HardAlias("A4"),)),
                        )
                    ),
                )
            ),
            Query(
                Table(HardAlias("A5"), (Field("i4"),)),
                Table(HardAlias("A5"), (Field("i4"),)),
            ),
            Query(
                Table(HardAlias("A6"), (Field("i0"),)),
                Table(HardAlias("A6"), (Field("i0"),)),
            ),
        )
    )

    expected = Plan(
        (
            Query(
                Table(HardAlias("A0"), (Field("i0"),)),
                Table(HardAlias("A0"), (Field("i0"),)),
            ),
            Query(
                Table(HardAlias("A1"), (Field("i0"),)),
                Table(HardAlias("A1"), (Field("i0"),)),
            ),
            Query(Table(HardAlias("A2"), ()), Table(HardAlias("A2"), ())),
            Query(
                Table(HardAlias("A3"), (Field("i3"),)),
                Table(HardAlias("A3"), (Field("i3"),)),
            ),
            Produces((HardAlias("A4"),)),
        )
    )

    result = flatten_plans(plan)
    assert result == expected


def test_scheduler_e2e_matmul(file_regression):
    a = np.array([[1, 2], [3, 4]])
    b = np.array([[5, 6], [7, 8]])
    i, j, k = Field("i"), Field("j"), Field("k")

    plan = Plan(
        (
            Query(
                Table(HardAlias("AB"), (i, k, j)),
                MapJoin(
                    Literal(ffuncs.mul),
                    (Table(HardAlias("A"), (i, k)), Table(HardAlias("B"), (k, j))),
                ),
            ),
            Query(
                Table(HardAlias("C"), (i, j)),
                Aggregate(
                    Literal(ffuncs.add),
                    Literal(0),
                    Table(HardAlias("AB"), (i, k, j)),
                    (k,),
                ),
            ),
            Produces((HardAlias("C"),)),
        )
    )

    plan_opt, bindings = optimize(
        plan,
        {
            HardAlias("A"): ftype(finch.asarray(a)),
            HardAlias("B"): ftype(finch.asarray(b)),
        },
    )

    file_regression.check(
        str(plan_opt), extension=".txt", basename="test_scheduler_e2e_matmul_plan"
    )


def test_scheduler_e2e_sddmm(file_regression):
    s = np.array([[2, 4], [6, 0]])
    a = np.array([[1, 2], [3, 2]])
    b = np.array([[9, 8], [6, 5]])
    i, j, k, m = Field("i"), Field("j"), Field("k"), Field("m")

    # The factorizer requires that the k which the matmul reduces is used
    # nowhere else.
    plan = Plan(
        (
            Query(
                Table(HardAlias("AB"), (i, j, m)),
                MapJoin(
                    Literal(ffuncs.mul),
                    (
                        Reorder(Table(HardAlias("A"), (i, j)), (i, j)),
                        Reorder(Table(HardAlias("B"), (m, j)), (j, m)),
                    ),
                ),
            ),
            # matmul
            Query(
                Table(HardAlias("C"), (i, j)),
                Aggregate(
                    Literal(ffuncs.add),
                    Literal(0),
                    Table(HardAlias("AB"), (i, k, j)),
                    (k,),
                ),
            ),
            # elemwise
            Query(
                Table(HardAlias("RES"), (i, j)),
                MapJoin(
                    Literal(ffuncs.mul),
                    (
                        Reorder(Table(HardAlias("C"), (i, j)), (i, j)),
                        Reorder(Table(HardAlias("S"), (j, i)), (i, j)),
                    ),
                ),
            ),
            Produces((HardAlias("RES"),)),
        )
    )

    capture = LogicCapture()
    scheduler = DefaultLogicFactorizer(
        DefaultLoopOrderer(DefaultLogicFormatter(capture))
    )
    bindings = {
        HardAlias("S"): finch.asarray(s),
        HardAlias("A"): finch.asarray(a),
        HardAlias("B"): finch.asarray(b),
    }
    binding_ftypes = {var: val.ftype for var, val in bindings.items()}
    stats_factory = DenseStatsFactory()
    stats = {}
    scheduler(plan, binding_ftypes, stats, stats_factory)
    plan_opt = capture.last_prgm

    file_regression.check(
        reset_name_counts(str(plan_opt)),
        extension=".txt",
        basename="test_scheduler_e2e_sddmm_plan",
    )


def test_scheduler_inplace(file_regression):
    plan = Plan(
        bodies=(
            Query(
                lhs=Table(HardAlias(name="A2"), (Field(name="i0"), Field(name="i2"))),
                rhs=MapJoin(
                    op=Literal(ffuncs.add),
                    args=(
                        Aggregate(
                            op=Literal(val=ffuncs.add),
                            init=Literal(val=0),
                            arg=Reorder(
                                arg=MapJoin(
                                    op=Literal(val=ffuncs.mul),
                                    args=(
                                        Table(
                                            HardAlias(name="A0"),
                                            (Field(name="i0"), Field(name="i1")),
                                        ),
                                        Table(
                                            HardAlias(name="A1"),
                                            (Field(name="i1"), Field(name="i2")),
                                        ),
                                    ),
                                ),
                                idxs=(
                                    Field(name="i0"),
                                    Field(name="i1"),
                                    Field(name="i2"),
                                ),
                            ),
                            idxs=(Field(name="i1"),),
                        ),
                        MapJoin(
                            op=Literal(ffuncs.add),
                            args=(
                                Table(
                                    HardAlias("A2"),
                                    (Field(name="i0"), Field(name="i2")),
                                ),
                                Table(
                                    HardAlias("A1"),
                                    (Field(name="i0"), Field(name="i2")),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
            Plan(
                bodies=(Produces(args=(HardAlias(name="A2"),)),),
            ),
        ),
    )
    capture = LogicCapture()
    scheduler = DefaultLogicFactorizer(
        DefaultLoopOrderer(DefaultLogicFormatter(capture))
    )

    bindings = {
        HardAlias(name="A0"): finch.asarray(np.array([[1, 2], [3, 4]])),
        HardAlias(name="A1"): finch.asarray(np.array([[5, 6], [7, 8]])),
        HardAlias(name="A2"): finch.asarray(np.array([[1, 1], [1, 1]])),
    }

    binding_ftypes = {var: val.ftype for var, val in bindings.items()}
    stats_factory = DenseStatsFactory()
    stats = {}
    scheduler(plan, binding_ftypes, stats, stats_factory)
    plan_opt = capture.last_prgm

    file_regression.check(
        reset_name_counts(str(plan_opt)),
        extension=".txt",
        basename="test_scheduler_inplace",
    )
