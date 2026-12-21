import threading
from contextlib import contextmanager

from finch.autoschedule.tensor_stats.bound_stats import DCStatsFactory, LPStatsFactory
from finch.autoschedule.tensor_stats.fd_stats import FDStatsFactory
from finch.autoschedule.tensor_stats.hybrid_stats import HybridStatsFactory
from finch.autoschedule.tensor_stats.memo_stats import MemoStatsFactory
from finch.autoschedule.tensor_stats.uniform_stats import UniformStatsFactory
from finch.codegen import CCompiler, MLIRCompiler, NumbaCompiler
from finch.compile import CompilerMode, NotationCompiler
from finch.compile_jl.compiler import FinchJLCompiler
from finch.compile_jl.julia import julia_available
from finch.finch_assembly import (
    AssemblyInterpreter,
    AssemblySimplify,
    LowerPackedStructSlots,
)
from finch.finch_logic import (
    LogicInterpreter,
    LogicSimplify,
    MockLogicLoader,
)
from finch.finch_logic.stages import LogicEvaluator
from finch.finch_notation.interpreter import NotationInterpreter

from .compiler import CompilerFormLowerer, LogicCompiler
from .cse_extractor import CSEExtractor
from .drop_fills import LogicFillDropper
from .executor import LogicExecutor
from .factor_cache import FactorCacheEvaluator
from .factorizer.galley_factorizer.galley_optimize import GalleyLogicFactorizer
from .factorizer.optimize import DefaultLogicFactorizer
from .formatter import DefaultLogicFormatter, FDFormatter
from .formatter.smart_formatter import CostFormatter
from .fuse_merger import LogicFuseMerger
from .loop_orderer import BFSLoopOrderer, DefaultLoopOrderer
from .normalize import LogicNormalizer
from .protocolizer import CostProtocolizer
from .workspacer import DefaultLogicWorkspacer, LogicWorkspacer

INTERPRET_LOGIC = LogicInterpreter()
OPTIMIZE_LOGIC = LogicNormalizer(
    LogicExecutor(
        DefaultLogicFactorizer(
            LogicSimplify(
                DefaultLoopOrderer(
                    DefaultLogicWorkspacer(
                        LogicFuseMerger(
                            CSEExtractor(DefaultLogicFormatter(MockLogicLoader()))
                        )
                    )
                )
            )
        )
    )
)
INTERPRET_NOTATION = LogicNormalizer(
    LogicExecutor(
        DefaultLogicFactorizer(
            LogicSimplify(
                DefaultLoopOrderer(
                    DefaultLogicWorkspacer(
                        LogicFuseMerger(
                            CSEExtractor(
                                DefaultLogicFormatter(
                                    CompilerFormLowerer(
                                        LogicCompiler(NotationInterpreter())
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    )
)
INTERPRET_ASSEMBLY = LogicNormalizer(
    LogicExecutor(
        DefaultLogicFactorizer(
            LogicSimplify(
                DefaultLoopOrderer(
                    DefaultLogicWorkspacer(
                        LogicFuseMerger(
                            CSEExtractor(
                                DefaultLogicFormatter(
                                    CompilerFormLowerer(
                                        LogicCompiler(
                                            NotationCompiler(
                                                AssemblyInterpreter(),
                                                mode=CompilerMode(
                                                    safe=True, debug=True
                                                ),
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    )
)
COMPILE_NUMBA = LogicNormalizer(
    LogicExecutor(
        DefaultLogicFactorizer(
            LogicSimplify(
                DefaultLoopOrderer(
                    DefaultLogicWorkspacer(
                        LogicFuseMerger(
                            CSEExtractor(
                                DefaultLogicFormatter(
                                    CompilerFormLowerer(
                                        LogicCompiler(
                                            NotationCompiler(
                                                NumbaCompiler(),
                                                ctx_transforms=(
                                                    LowerPackedStructSlots(),
                                                    AssemblySimplify(),
                                                ),
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        ),
        cache=True,
    )
)

COMPILE_NUMBA_GALLEY = LogicNormalizer(
    LogicExecutor(
        GalleyLogicFactorizer(
            LogicSimplify(
                DefaultLoopOrderer(
                    DefaultLogicWorkspacer(
                        LogicFuseMerger(
                            CSEExtractor(
                                DefaultLogicFormatter(
                                    CompilerFormLowerer(
                                        LogicCompiler(
                                            NotationCompiler(
                                                NumbaCompiler(),
                                                ctx_transforms=(
                                                    LowerPackedStructSlots(),
                                                    AssemblySimplify(),
                                                ),
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    )
)

INTERPRET_NOTATION_GALLEY = LogicNormalizer(
    LogicExecutor(
        GalleyLogicFactorizer(
            LogicSimplify(
                DefaultLoopOrderer(
                    DefaultLogicWorkspacer(
                        LogicFuseMerger(
                            CSEExtractor(
                                DefaultLogicFormatter(
                                    CompilerFormLowerer(
                                        LogicCompiler(NotationInterpreter())
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    )
)

COMPILE_MLIR = LogicNormalizer(
    LogicExecutor(
        DefaultLogicFactorizer(
            LogicSimplify(
                DefaultLoopOrderer(
                    DefaultLogicWorkspacer(
                        LogicFuseMerger(
                            CSEExtractor(
                                DefaultLogicFormatter(
                                    CompilerFormLowerer(
                                        LogicCompiler(
                                            NotationCompiler(
                                                MLIRCompiler(),
                                                ctx_transforms=(
                                                    LowerPackedStructSlots(),
                                                    AssemblySimplify(),
                                                ),
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        ),
        cache=True,
    )
)

COMPILE_C = LogicNormalizer(
    LogicExecutor(
        DefaultLogicFactorizer(
            LogicSimplify(
                DefaultLoopOrderer(
                    DefaultLogicWorkspacer(
                        LogicFuseMerger(
                            DefaultLogicFormatter(
                                CompilerFormLowerer(
                                    LogicCompiler(
                                        NotationCompiler(
                                            CCompiler(),
                                            ctx_transforms=(
                                                LowerPackedStructSlots(),
                                                AssemblySimplify(),
                                            ),
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        ),
        cache=True,
    )
)

COMPILE_JULIA = LogicNormalizer(
    LogicExecutor(
        DefaultLogicFactorizer(
            LogicSimplify(
                DefaultLoopOrderer(
                    LogicFuseMerger(
                        FDFormatter(
                            CompilerFormLowerer(LogicCompiler(FinchJLCompiler()))
                        )
                    )
                )
            )
        ),
        stats_factory=FDStatsFactory(),
        cache=True,
    )
)

COMPILE_JULIA_GALLEY = LogicNormalizer(
    LogicExecutor(
        GalleyLogicFactorizer(
            LogicSimplify(
                BFSLoopOrderer(
                    LogicWorkspacer(
                        LogicFuseMerger(
                            CostFormatter(
                                LogicFillDropper(
                                    CostProtocolizer(
                                        CompilerFormLowerer(
                                            LogicCompiler(FinchJLCompiler())
                                        )
                                    )
                                )
                            )
                        ),
                    )
                )
            )
        ),
        stats_factory=MemoStatsFactory(DCStatsFactory()),
        cache=True,
    )
)

# Crow's Nest: COMPILE_JULIA_GALLEY with LpBound statistics, the
# galley-bfs/bfs/cost/lp+uniform/ws config of FinchLiteBenchmarks' subgraph
# matching. A 5% weight on uniform estimates breaks the ties of LpBound's
# worst-case bounds, which can't tell apart plans of very different real cost.
CROWS_NEST = LogicNormalizer(
    LogicExecutor(
        GalleyLogicFactorizer(
            LogicSimplify(
                BFSLoopOrderer(
                    LogicWorkspacer(
                        LogicFuseMerger(
                            CostFormatter(
                                LogicFillDropper(
                                    CostProtocolizer(
                                        CompilerFormLowerer(
                                            LogicCompiler(FinchJLCompiler())
                                        )
                                    )
                                )
                            )
                        ),
                    )
                )
            )
        ),
        stats_factory=HybridStatsFactory(
            [(MemoStatsFactory(LPStatsFactory()), 0.95), (UniformStatsFactory(), 0.05)]
        ),
        cache=True,
    )
)

# This scheduler is used for computing tensor statistics.
# Crucially, in order to avoid a circular dependency, this scheduler does not
# cannot rely on a stats factory that itself calls the interface.
# Finch.jl reads a tensor which a loop reads several times once, but can't see
# that a temporary read in its place holds its fill where the tensor is empty,
# so it would visit every coordinate of a sparse scan: there is no CSEExtractor
# before the Julia backend.
_NON_RECURSIVE_BACKEND = (
    FDFormatter(CompilerFormLowerer(LogicCompiler(FinchJLCompiler())))
    if julia_available()
    else CSEExtractor(
        DefaultLogicFormatter(CompilerFormLowerer(LogicCompiler(NotationInterpreter())))
    )
)

NON_RECURSIVE_SCHEDULER = LogicNormalizer(
    LogicExecutor(
        DefaultLogicFactorizer(
            LogicSimplify(DefaultLoopOrderer(LogicFuseMerger(_NON_RECURSIVE_BACKEND)))
        ),
        stats_factory=FDStatsFactory(),
        cache=True,
    )
)

# Statistics which evaluate kernels, as exact and sampling statistics do, cache
# the result of each query for as long as the tensors it reads.
CACHING_SCHEDULER = LogicNormalizer(FactorCacheEvaluator(NON_RECURSIVE_SCHEDULER))

# Accept already ordered, concordant statistics plans and use dense outputs.
NON_RECURSIVE_STANDARD_SCHEDULER = LogicNormalizer(
    LogicExecutor(
        LogicSimplify(
            DefaultLogicFormatter(
                CompilerFormLowerer(
                    LogicCompiler(
                        FinchJLCompiler()
                        if julia_available()
                        else NotationInterpreter()
                    )
                )
            )
        ),
        stats_factory=FDStatsFactory(),
        cache=True,
    )
)

_DEFAULT_SCHEDULER = threading.local()


def set_default_scheduler(ctx: LogicEvaluator):
    if ctx is not None:
        _DEFAULT_SCHEDULER.value = ctx


def get_default_scheduler() -> LogicEvaluator:
    try:
        return _DEFAULT_SCHEDULER.value
    except AttributeError:
        return INTERPRET_NOTATION


@contextmanager
def with_default_scheduler(ctx: LogicEvaluator):
    old_value = getattr(_DEFAULT_SCHEDULER, "value", None)
    _DEFAULT_SCHEDULER.value = ctx
    try:
        yield
    finally:
        if old_value is None:
            if hasattr(_DEFAULT_SCHEDULER, "value"):
                delattr(_DEFAULT_SCHEDULER, "value")
        else:
            _DEFAULT_SCHEDULER.value = old_value
