import pytest

import numpy as np

import finch as ft
from finch import finch_assembly as asm
from finch import finch_logic as lgc
from finch import finch_notation as ntn
from finch.algebra import ffuncs
from finch.autoschedule import (
    COMPILE_NUMBA,
    INTERPRET_ASSEMBLY,
    INTERPRET_NOTATION,
    CompilerFormLowerer,
    DefaultLogicFormatter,
    LogicCapture,
    LogicCompiler,
    LogicExecutor,
)
from finch.autoschedule.formatter.galley_formatter import GalleyFormatter
from finch.autoschedule.formatter.smart_formatter import (
    CostFormatter,
    FDFormatter,
)
from finch.autoschedule.loop_orderer import loop_order_bnb, loop_order_greedy
from finch.autoschedule.loop_orderer.loop_order_bnb import (
    BFSLoopOrderer,
    BruteForceLoopOrderer,
    DFSLoopOrderer,
)
from finch.autoschedule.loop_orderer.loop_order_greedy import GreedyLoopOrderer
from finch.autoschedule.tensor_stats import DenseStatsFactory, FDStatsFactory
from finch.autoschedule.util import fuse_loop_order
from finch.codegen import NumbaCompiler
from finch.compile import NotationCompiler
from finch.interface.constructor import to_numpy


@pytest.fixture(params=["notation", "assembly", "numba"])
def executor(request):
    match request.param:
        case "notation":
            loader = ntn.NotationInterpreter()
        case _:
            backend = {
                "assembly": asm.AssemblyInterpreter,
                "numba": NumbaCompiler,
            }[request.param]()
            loader = NotationCompiler(backend)
    return LogicExecutor(DefaultLogicFormatter(LogicCompiler(loader)), cache=True)


@pytest.mark.parametrize("shape", [(5,), (0,), (2, 3), ()])
def test_query_redefines_shape(shape):
    i, j = map(lgc.Field, "ij")
    a, b, scratch, before, after = map(
        lgc.HardAlias, ("a", "b", "scratch", "before", "after")
    )
    fields = (i, j)[: len(shape)]
    data_a = np.arange(3)
    data_b = np.arange(np.prod(shape)).reshape(shape)
    plan = lgc.Plan(
        (
            lgc.Query(lgc.Table(scratch, (i,)), lgc.Table(a, (i,))),
            lgc.Query(lgc.Table(before, (i,)), lgc.Table(scratch, (i,))),
            lgc.Query(lgc.Table(scratch, fields), lgc.Table(b, fields)),
            lgc.Query(lgc.Table(after, fields), lgc.Table(scratch, fields)),
            lgc.Produces((before, after)),
        )
    )
    dims = plan.infer_shape({a: data_a.shape, b: shape})
    assert dims[before] == (3,)
    assert dims[scratch] == dims[after] == shape
    result = lgc.LogicInterpreter()(
        plan, {a: ft.asarray(data_a), b: ft.asarray(data_b)}
    )
    np.testing.assert_array_equal(to_numpy(result[0]), data_a)
    np.testing.assert_array_equal(to_numpy(result[1]), data_b)


def test_query_reads_previous_shape_before_rebinding():
    i, j = map(lgc.Field, "ij")
    a = lgc.HardAlias("a")
    data = np.arange(6).reshape(2, 3)
    original = ft.asarray(data)
    bindings = {a: original}
    plan = lgc.Plan(
        (
            lgc.Query(
                lgc.Table(a, (i,)),
                lgc.Aggregate(
                    lgc.Literal(ffuncs.add), lgc.Literal(0), lgc.Table(a, (i, j)), (j,)
                ),
            ),
            lgc.Produces((a,)),
        )
    )
    assert plan.infer_shape({a: data.shape}) == {a: (2,)}
    result = lgc.LogicInterpreter()(plan, bindings)[0]
    assert bindings[a] is result
    assert result is not original
    np.testing.assert_array_equal(to_numpy(result), data.sum(axis=1))
    np.testing.assert_array_equal(to_numpy(original), data)


@pytest.mark.parametrize("op", [ffuncs.add, ffuncs.overwrite])
@pytest.mark.parametrize("old_size,new_size", [(3, 5), (0, 1), (1, 0)])
def test_queryinto_rejects_shape_change(op, old_size, new_size):
    i = lgc.Field("i")
    a, b = map(lgc.HardAlias, "ab")
    original = ft.asarray(np.arange(old_size))
    bindings = {a: original, b: ft.asarray(np.arange(new_size))}
    query = lgc.QueryInto(lgc.Table(a, (i,)), lgc.Literal(op), lgc.Table(b, (i,)))
    dims: dict[lgc.Alias, tuple[int, ...]] = {a: (old_size,), b: (new_size,)}
    with pytest.raises(ValueError, match="Dimension mismatch"):
        query.infer_shape(dims)
    assert dims[a] == (old_size,)
    with pytest.raises(ValueError):
        lgc.LogicInterpreter()(query, bindings)
    assert bindings[a] is original
    np.testing.assert_array_equal(to_numpy(original), np.arange(old_size))


@pytest.mark.parametrize("op", [ffuncs.add, ffuncs.overwrite])
def test_queryinto_uses_redefined_shape(op):
    i = lgc.Field("i")
    a, b = map(lgc.HardAlias, "ab")
    original = ft.asarray(np.arange(3))
    bindings = {a: original, b: ft.asarray(np.arange(5))}
    dims: dict[lgc.Alias, tuple[int, ...]] = {a: (3,), b: (5,)}
    define = lgc.Query(lgc.Table(a, (i,)), lgc.Table(b, (i,)))
    update = lgc.QueryInto(lgc.Table(a, (i,)), lgc.Literal(op), lgc.Table(b, (i,)))
    define.infer_shape(dims)
    update.infer_shape(dims)
    assert dims[a] == (5,)
    interpreter = lgc.LogicInterpreter()
    interpreter(define, bindings)
    redefined = bindings[a]
    interpreter(update, bindings)
    assert bindings[a] is redefined
    np.testing.assert_array_equal(to_numpy(redefined), op(np.arange(5), np.arange(5)))
    np.testing.assert_array_equal(to_numpy(original), np.arange(3))


@pytest.mark.parametrize(
    "formatter,factory_cls",
    [
        (DefaultLogicFormatter, DenseStatsFactory),
        (FDFormatter, FDStatsFactory),
        (GalleyFormatter, DenseStatsFactory),
    ],
)
def test_formatters_infer_each_definition(monkeypatch, formatter, factory_cls):
    i, j = map(lgc.Field, "ij")
    a, b, scratch, before, after = map(
        lgc.HardAlias, ("a", "b", "scratch", "before", "after")
    )
    a_tensor, b_tensor = ft.asarray(np.ones(3)), ft.asarray(np.ones((2, 4)))
    plan = lgc.Plan(
        (
            fuse_loop_order(
                lgc.Query(lgc.Table(scratch, (i,)), lgc.Table(a, (i,))), (i,)
            ),
            fuse_loop_order(
                lgc.Query(lgc.Table(before, (i,)), lgc.Table(scratch, (i,))), (i,)
            ),
            fuse_loop_order(
                lgc.Query(lgc.Table(scratch, (i, j)), lgc.Table(b, (i, j))), (i, j)
            ),
            fuse_loop_order(
                lgc.Query(lgc.Table(after, (i, j)), lgc.Table(scratch, (i, j))), (i, j)
            ),
            lgc.Produces((before, after)),
        )
    )
    factory = factory_cls()
    capture = LogicCapture()
    monkeypatch.setattr(capture, "ctx", lambda *args: None)
    formatter(capture)(
        plan,
        {a: a_tensor.ftype, b: b_tensor.ftype},
        {a: factory(a_tensor, (i,)), b: factory(b_tensor, (i, j))},
        factory,
    )
    assert capture.last_bindings[scratch].ndim == 1
    assert capture.last_bindings[before].ndim == 1
    assert capture.last_bindings[after].ndim == 2


def test_cost_formatter_rejects_rank_changes():
    # A cost formatter formats an alias for every block, which must share a rank.
    i, j = map(lgc.Field, "ij")
    a, b, scratch = map(lgc.HardAlias, ("a", "b", "scratch"))
    a_tensor, b_tensor = ft.asarray(np.ones(3)), ft.asarray(np.ones((2, 4)))
    plan = lgc.Plan(
        (
            fuse_loop_order(
                lgc.Query(lgc.Table(scratch, (i,)), lgc.Table(a, (i,))), (i,)
            ),
            fuse_loop_order(
                lgc.Query(lgc.Table(scratch, (i, j)), lgc.Table(b, (i, j))), (i, j)
            ),
            lgc.Produces((scratch,)),
        )
    )
    factory = DenseStatsFactory()
    with pytest.raises(ValueError, match="Cannot change the rank"):
        CostFormatter(LogicCapture()).lower(
            plan,
            {a: a_tensor.ftype, b: b_tensor.ftype},
            {a: factory(a_tensor, (i,)), b: factory(b_tensor, (i, j))},
            factory,
        )


@pytest.mark.parametrize(
    "orderer,module,search",
    [
        (GreedyLoopOrderer, loop_order_greedy, "greedy_loop_order"),
        (BFSLoopOrderer, loop_order_bnb, "loop_order_bfs"),
        (DFSLoopOrderer, loop_order_bnb, "loop_order_dfs"),
        (BruteForceLoopOrderer, loop_order_bnb, "loop_order_brute_force"),
    ],
)
def test_loop_orderers_refresh_stats(monkeypatch, orderer, module, search):
    i = lgc.Field("i")
    a, b, scratch, out, result = map(
        lgc.HardAlias, ("a", "b", "scratch", "out", "result")
    )
    copy = lgc.Query(lgc.Table(out, (i,)), lgc.Table(scratch, (i,)))
    plan = lgc.Plan(
        (
            lgc.Query(lgc.Table(scratch, (i,)), lgc.Table(a, (i,))),
            copy,
            lgc.Query(lgc.Table(scratch, (i,)), lgc.Table(b, (i,))),
            copy,
            lgc.Query(
                lgc.Table(result, ()),
                lgc.Aggregate(
                    lgc.Literal(ffuncs.add),
                    lgc.Literal(0.0),
                    lgc.Table(out, (i,)),
                    (i,),
                ),
            ),
            lgc.Produces((result,)),
        )
    )
    seen_sizes = []

    def choose(expr, factory, stats, output_vars, **kwargs):
        seen_sizes.append(stats[out].dim_sizes[i])
        return expr.fields()

    monkeypatch.setattr(module, search, choose)
    factory = DenseStatsFactory()
    orderer().set_loop_orders(
        plan,
        {
            a: factory(ft.asarray(np.ones(2)), (i,)),
            b: factory(ft.asarray(np.ones(5)), (i,)),
        },
        factory,
    )
    assert seen_sizes == [5]


@pytest.mark.parametrize(
    "scheduler", [INTERPRET_NOTATION, INTERPRET_ASSEMBLY, COMPILE_NUMBA]
)
def test_compiled_intermediate_redefinition(scheduler):
    i, j = map(lgc.Field, "ij")
    a, b, scratch, before, after = map(
        lgc.HardAlias, ("a", "b", "scratch", "before", "after")
    )
    data_a, data_b = np.arange(3), np.arange(8).reshape(2, 4)
    plan = lgc.Plan(
        (
            lgc.Query(lgc.Table(scratch, (i,)), lgc.Table(a, (i,))),
            lgc.Query(
                lgc.Table(before, (i,)),
                lgc.MapJoin(
                    lgc.Literal(ffuncs.add), (lgc.Table(scratch, (i,)), lgc.Literal(1))
                ),
            ),
            lgc.Query(lgc.Table(scratch, (i, j)), lgc.Table(b, (i, j))),
            lgc.Query(
                lgc.Table(after, (i, j)),
                lgc.MapJoin(
                    lgc.Literal(ffuncs.add),
                    (lgc.Table(scratch, (i, j)), lgc.Literal(2)),
                ),
            ),
            lgc.Produces((before, after)),
        )
    )
    result = scheduler(plan, {a: ft.asarray(data_a), b: ft.asarray(data_b)})
    np.testing.assert_array_equal(to_numpy(result[0]), data_a + 1)
    np.testing.assert_array_equal(to_numpy(result[1]), data_b + 2)


def test_allocated_buffer_redefinition(executor):
    i = lgc.Field("i")
    a, b, out, before = map(lgc.HardAlias, ("a", "b", "out", "before"))
    plan = lgc.Plan(
        (
            fuse_loop_order(lgc.Query(lgc.Table(out, (i,)), lgc.Table(a, (i,))), (i,)),
            fuse_loop_order(
                lgc.Query(lgc.Table(before, (i,)), lgc.Table(out, (i,))), (i,)
            ),
            fuse_loop_order(lgc.Query(lgc.Table(out, (i,)), lgc.Table(b, (i,))), (i,)),
            fuse_loop_order(
                lgc.QueryInto(
                    lgc.Table(out, (i,)),
                    lgc.Literal(ffuncs.add),
                    lgc.Table(b, (i,)),
                ),
                (i,),
            ),
            lgc.Produces((before, out)),
        )
    )
    original = ft.asarray(np.full(3, -1))
    for old_size, new_size in ((3, 5), (0, 1), (1, 0)):
        data_a, data_b = np.arange(old_size), np.arange(new_size)
        copied, result = executor(
            plan,
            {a: ft.asarray(data_a), b: ft.asarray(data_b), out: original},
        )
        assert original.shape == (new_size,)
        np.testing.assert_array_equal(to_numpy(copied), data_a)
        np.testing.assert_array_equal(to_numpy(result), 2 * data_b)
        np.testing.assert_array_equal(to_numpy(original), 2 * data_b)
    assert len(executor.cached_kernels) == 1


def test_allocated_buffer_rank_change():
    i, j = map(lgc.Field, "ij")
    a, b, out = map(lgc.HardAlias, ("a", "b", "out"))
    plan = lgc.Plan(
        (
            fuse_loop_order(lgc.Query(lgc.Table(out, (i,)), lgc.Table(a, (i,))), (i,)),
            fuse_loop_order(
                lgc.Query(lgc.Table(out, (i, j)), lgc.Table(b, (i, j))), (i, j)
            ),
            lgc.Produces((out,)),
        )
    )
    executor = LogicExecutor(
        DefaultLogicFormatter(CompilerFormLowerer(LogicCompiler()))
    )
    with pytest.raises(ValueError, match="Cannot change the rank of allocated tensor"):
        executor(plan, {a: ft.asarray(np.ones(3)), b: ft.asarray(np.ones((2, 4)))})


def test_redefinition_preserves_query_unit_dimensions(executor):
    i = lgc.Field("i")
    a, b = map(lgc.HardAlias, "ab")
    original = ft.asarray(np.arange(3))
    plan = lgc.Plan(
        (
            fuse_loop_order(lgc.Query(lgc.Table(a, (i,)), lgc.Table(b, ())), (i,)),
            lgc.Produces((a,)),
        )
    )
    assert plan.infer_shape({a: (3,), b: ()})[a] == (None,)
    (result,) = executor(plan, {a: original, b: ft.asarray(np.array(2))})
    assert result.shape == (1,)
    assert original.shape == (1,)
    np.testing.assert_array_equal(to_numpy(result), [2])
    np.testing.assert_array_equal(to_numpy(original), [2])
