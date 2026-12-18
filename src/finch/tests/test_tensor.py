import pytest

import numpy as np
import scipy.sparse

import finch
from finch import (
    NumpyBuffer,
    NumpyBufferFType,
    asarray,
    dense,
    element,
    fiber_tensor,
    int32,
    sparse_list,
)
from finch.interface.constructor import to_numpy, to_scipy
from finch.tensor import (
    BufferizedNDArray,
    BufferizedNDArrayFType,
    ChunkMaskTensor,
    DenseLevel,
    ElementLevel,
    EyeTensor,
    FiberTensor,
    FillTensor,
    IndexTensor,
    LowerTriangleTensor,
    OddEvenMergeSortLowerMaskTensor,
    OddEvenMergeSortPartnerMaskTensor,
    OneHotMaskTensor,
    PairCarryTensor,
    PairSumTensor,
    ParityMaskTensor,
    PatternTensor,
    RandomMaskTensor,
    RepeatTensor,
    ReshapeMaskTensor,
    ReverseTensor,
    RollTensor,
    SparseCOOLevel,
    SparseListLevel,
    SplitMaskTensor,
    UpperTriangleTensor,
)
from finch.tensor.traits import (
    Blocked as BlockedProperty,
)
from finch.tensor.traits import (
    Dense as DenseProperty,
)
from finch.tensor.traits import (
    Repeated as RepeatedProperty,
)


@pytest.mark.parametrize(
    "shape",
    [
        (),
        (4,),
        (2, 3),
        pytest.param(
            (2, 0, 3),
            marks=pytest.mark.skip(
                reason=(
                    "Lower-level compiler cannot declare "
                    "FiberTensor outputs with a zero-length dimension."
                )
            ),
        ),
    ],
)
@pytest.mark.skip(
    reason=(
        "Lower-level reformat cannot infer a fill change, and the interpreter "
        "cannot index or declare FiberTensor outputs."
    )
)
def test_fiber_tensor_from_numpy(shape):
    arr = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    lvl_t = element(7, finch.int32)
    for _ in shape:
        lvl_t = dense(lvl_t, finch.int32)
    fmt = fiber_tensor(lvl_t)
    tensor = asarray(arr, format=fmt)
    assert tensor.ftype == fmt
    assert tensor.shape == shape
    assert tensor.fill_value == 7
    np.testing.assert_array_equal(to_numpy(tensor), arr)


def test_fiber_tensor_format_constructs_without_conversion_methods():
    tensor = fiber_tensor(element(0, finch.int32)).construct(())

    assert isinstance(tensor, FiberTensor)


@pytest.mark.skip(
    reason=(
        "Lower-level reformat cannot infer a fill change, and the interpreter "
        "cannot index or declare FiberTensor outputs."
    )
)
def test_fiber_tensor_from_numpy_converts_dtype_without_reformat():
    arr = np.arange(6, dtype=np.int32).reshape((2, 3))
    fmt = fiber_tensor(dense(dense(element(7.0, finch.float64))))

    tensor = asarray(arr, format=fmt)

    assert tensor.element_type == finch.float64
    assert tensor.fill_value == 7.0
    np.testing.assert_array_equal(to_numpy(tensor), arr.astype(np.float64))


@pytest.mark.skip(
    reason=(
        "Lower-level reformat cannot infer a fill change, and the interpreter "
        "cannot index or declare FiberTensor outputs."
    )
)
def test_fiber_tensor_reformat_from_bufferized_array_converts_dtype():
    arr = np.arange(6, dtype=np.int32).reshape((2, 3))
    fmt = fiber_tensor(dense(dense(element(7.0, finch.float64))))

    tensor = asarray(BufferizedNDArray.from_numpy(arr), format=fmt)

    assert tensor.element_type == finch.float64
    assert tensor.fill_value == 7.0
    np.testing.assert_array_equal(to_numpy(tensor), arr.astype(np.float64))


@pytest.mark.parametrize("shape", [(), (2, 3)])
def test_fiber_tensor_from_numpy_rank_mismatch(shape):
    fmt = fiber_tensor(dense(element(0, finch.int32)))
    with pytest.raises(ValueError, match="Array rank"):
        fmt.from_numpy(np.zeros(shape, dtype=np.int32))


def test_fiber_tensor_from_numpy_sparse_unsupported():
    fmt = fiber_tensor(sparse_list(element(0, finch.int32), finch.intp))
    with pytest.raises(NotImplementedError, match="SparseListLevelFType"):
        fmt.from_numpy(np.zeros(3, dtype=np.int32))


@pytest.mark.skip(reason="Lower-level interpreter cannot declare FiberTensor outputs.")
def test_fiber_tensor_attributes():
    fmt = fiber_tensor(dense(dense(element(0.0, finch.float64))))
    shape = (3, 4)
    arr = np.ones(shape)
    a = asarray(arr, format=fmt)

    # Check shape attribute
    assert a.shape == shape

    # Check ndim
    assert a.ndim == 2

    # Check shape_type
    assert a.shape_type == (finch.intp, finch.intp)

    # Check element_type
    assert a.element_type == finch.float64

    # Check fill_value
    assert a.fill_value == 0

    # Check position_type
    assert a.position_type == finch.intp

    # Check buffer_format exists
    assert a.buffer_factory == NumpyBufferFType


def test_bufferized_ndarray_fill_value_dtype():
    for dtype in (np.int32, np.float32, np.bool_):
        arr = np.ones((2, 3), dtype=dtype)
        a = BufferizedNDArray.from_numpy(arr, fill_value=0)

        assert a.fill_value.dtype == arr.dtype
        assert a.ftype.fill_type.value.dtype == arr.dtype
        assert finch.defer(a).fill_value.dtype == arr.dtype
        assert asarray(a, copy=True).fill_value.dtype == arr.dtype
        assert a[0:1].fill_value.dtype == arr.dtype
        assert a.reshape((3, 2)).fill_value.dtype == arr.dtype

    full = finch.full((2, 3), 7, dtype=np.int32)
    assert full.fill_value.dtype == np.dtype(np.int32)


def test_bufferized_ndarray_custom_fill_value():
    arr = np.ones((2, 3), dtype=np.float32)
    a = BufferizedNDArray.from_numpy(arr, fill_value=2)

    assert a.fill_value == np.float32(2)
    assert a.ftype.fill_type.value == np.float32(2)
    assert np.all(to_numpy(a.ftype.construct((2, 3))) == np.float32(2))

    x = BufferizedNDArray.from_numpy(arr, fill_value=np.nan)
    y = BufferizedNDArray.from_numpy(arr, fill_value=np.nan)
    assert finch.same(x.fill_value, y.fill_value)
    assert x.ftype == y.ftype
    assert hash(x.ftype) == hash(y.ftype)


def test_bufferized_ndarray_ftype_distinguishes_dimension_types():
    def fmt(dimension_type):
        return BufferizedNDArrayFType(
            buffer_type=NumpyBufferFType(finch.int64),
            ndim=1,
            dimension_type=(dimension_type,),
        )

    # The dimension type sets the layout of the shape field, so kernels
    # compiled for one dimension type can't be reused for another.
    assert fmt(int32) == fmt(int32)
    assert hash(fmt(int32)) == hash(fmt(int32))
    assert fmt(int32) != fmt(finch.int64)
    assert len({fmt(int32), fmt(finch.int64)}) == 2


def test_bufferized_ndarray_to_numpy_returns_view():
    arr = np.arange(6, dtype=np.int64).reshape(2, 3)
    tensor = BufferizedNDArray.from_numpy(arr)

    result = to_numpy(tensor)

    np.testing.assert_array_equal(result, arr)
    assert np.shares_memory(result, tensor.val.arr)


def test_numpy_buffer_tuple_dtype_load_store():
    dtype = np.dtype([("element_0", np.float64), ("element_1", np.int32)])
    buf = NumpyBuffer(np.zeros(2, dtype=dtype))

    assert buf.ftype.element_type == finch.algebra.TupleFType.from_tuple(
        (finch.float64, finch.int32)
    )
    assert buf.load(0) == (np.float64(0.0), np.int32(0))

    buf.store(1, (np.float64(1.5), np.int32(2)))

    assert buf.load(1) == (np.float64(1.5), np.int32(2))


def test_tensor_conversion_helpers_accept_scipy_sparse():
    arr = np.array([[0, 2, 0], [3, 0, 4]], dtype=np.int32)
    scipy_tensor = scipy.sparse.csr_matrix(arr)

    np.testing.assert_array_equal(finch.to_numpy(scipy_tensor), arr)
    assert finch.to_scipy(scipy_tensor) is scipy_tensor


def test_dense_tensor_to_scipy_rejects():
    tensor = BufferizedNDArray.from_numpy(np.arange(3, dtype=np.int32))

    with pytest.raises(NotImplementedError, match="does not support to_scipy"):
        tensor.to_scipy()


def test_empty_like_preserves_fill_value():
    from finch.interface import lazy

    arr = np.ones((2, 3), dtype=np.int32)
    x = BufferizedNDArray.from_numpy(arr, fill_value=5)

    lazy_x = finch.defer(x)
    lazy_out = lazy.empty_like(lazy_x)
    out = finch.empty_like(x)

    assert lazy_out.fill_value == np.int32(5)
    assert lazy_out.element_type == finch.int32
    assert out.fill_value == np.int32(5)
    assert out.element_type == finch.int32
    np.testing.assert_array_equal(to_numpy(out), np.full((2, 3), 5, dtype=np.int32))


def test_index_tensor_returns_linear_indices():
    from finch.interface import lazy

    tns = lazy.IndexTensor((2, 3), np.int64)

    assert tns.shape == (2, 3)
    assert tns.element_type == finch.int64
    assert tns.fill_value == np.int64(0)
    assert tns[0, 0].item() == np.int64(0)
    assert tns[0, 2].item() == np.int64(2)
    assert tns[1, 0].item() == np.int64(3)
    assert tns[1, 2].item() == np.int64(5)

    constructed = tns.ftype.construct((2, 3))

    assert constructed.ftype == tns.ftype
    assert constructed[1, 2].item() == np.int64(5)


def test_masks_are_serial_but_operations_keep_input_device():
    cpu_dev = finch.cpu("mask-test", n=2)
    x = finch.asarray(np.eye(2), device=cpu_dev)

    assert EyeTensor((2, 2)).device == finch.serial()
    assert FillTensor((2, 2), 0).device == finch.serial()
    assert IndexTensor((2, 2)).device == finch.serial()
    assert ParityMaskTensor(2).device == finch.serial()
    assert finch.triu(x).device == cpu_dev
    y = finch.asarray(np.arange(3), device=cpu_dev)
    assert finch.diff(y).device == cpu_dev


@pytest.mark.skip(reason="Lower-level interpreter cannot declare FiberTensor outputs.")
def test_fiber_tensor():
    fmt = fiber_tensor(
        dense(dense(element(np.int64(0), finch.int64, finch.intp, NumpyBufferFType)))
    )
    assert fmt.level_format_properties == [
        DenseProperty((0,)),
        DenseProperty((0, 1)),
    ]
    sparse_fmt = fiber_tensor(
        dense(
            sparse_list(
                dense(
                    element(
                        np.int64(0),
                        finch.int64,
                        finch.intp,
                        NumpyBufferFType,
                    )
                ),
                finch.intp,
            )
        )
    )
    assert sparse_fmt.level_format_properties == [
        DenseProperty((0,)),
        DenseProperty((0, 1, 2)),
    ]

    asarray(np.arange(12).reshape((3, 4)), format=fmt)

    cpu_dev = finch.cpu("fiber-test", n=2)
    tensor = asarray(np.arange(12).reshape((3, 4)), format=fmt, device=cpu_dev)
    assert tensor.device == cpu_dev


def test_sparse_level_construct_initializes_empty_storage():
    elem_t = element(0.0, finch.float64, finch.intp, NumpyBufferFType)

    list_level = sparse_list(elem_t, finch.intp).construct((4,), pos=3)
    np.testing.assert_array_equal(list_level.ptr.arr, np.zeros(4, dtype=np.intp))
    assert list_level.idx.length() == 0
    assert list_level.lvl.val.length() == 0

    hash_level = finch.sparse_hash(elem_t, finch.intp).construct((4,), pos=3)
    np.testing.assert_array_equal(hash_level.ptr.arr, np.zeros(4, dtype=np.intp))
    assert hash_level.tbl_ctrl.length() == 0
    assert hash_level.tbl.length() == 0
    assert hash_level.key.length() == 0
    assert hash_level.perm.length() == 0
    np.testing.assert_array_equal(hash_level.tbl_count.arr, np.zeros(1, dtype=np.intp))
    assert hash_level.pos_multiplier.dtype == np.dtype(np.uintp)
    assert int(hash_level.pos_multiplier) & 1
    assert hash_level.lvl.val.length() == 0

    coo_level = finch.sparse_coo(elem_t, 2, finch.intp).construct((4, 5), pos=3)
    np.testing.assert_array_equal(coo_level.ptr.arr, np.zeros(4, dtype=np.intp))
    assert len(coo_level.tbl) == 2
    assert all(idx.length() == 0 for idx in coo_level.tbl)
    assert coo_level.lvl.val.length() == 0

    bytemap_level = finch.sparse_bytemap(elem_t, finch.intp).construct((4,), pos=3)
    # Unoccupied parents' pointers are unset, as Finch.jl's 0 shifted to -1.
    np.testing.assert_array_equal(bytemap_level.ptr.arr, [0, -1, -1, -1])
    np.testing.assert_array_equal(bytemap_level.tbl.arr, np.zeros(12, dtype=np.bool_))
    assert bytemap_level.srt.length() == 0
    assert bytemap_level.lvl.val.length() == 12


def test_sparse_hash_fields_preserve_table_metadata():
    child = element(0.0).construct((), pos=0)
    level = finch.SparseHashLevel(
        child, np.int32(4), subtables=4, pos_multiplier=np.uintp(17)
    )
    assert (
        level.tbl_count is not None and level.tbl is not None and level.key is not None
    )
    np.testing.assert_array_equal(level.tbl_count.arr, np.zeros(4, dtype=np.intp))
    assert level.tbl.element_type == finch.intp
    assert level.key.element_type.struct_fieldtypes == [
        finch.intp,
        finch.int32,
        finch.uint8,
    ]
    fields = [getattr(level, name) for name, _ in level.ftype.struct_fields]
    rebuilt = level.ftype.from_fields(*fields)
    assert rebuilt.ftype == level.ftype
    assert rebuilt.subtables == 4
    assert rebuilt.pos_multiplier == 17
    for name in ("ptr", "tbl_ctrl", "tbl", "key", "perm", "tbl_count"):
        assert getattr(rebuilt, name) is getattr(level, name)


@pytest.mark.parametrize("subtables", [0, -1, 3, 1.5])
def test_sparse_hash_rejects_invalid_subtables(subtables):
    child = element(0.0).construct((), pos=0)
    with pytest.raises(ValueError, match="positive power of two"):
        finch.SparseHashLevel(child, np.intp(4), subtables=subtables)


@pytest.mark.parametrize("pos_multiplier", [0, 2, 1.5])
def test_sparse_hash_rejects_invalid_position_multiplier(pos_multiplier):
    child = element(0.0).construct((), pos=0)
    with pytest.raises(ValueError, match="odd integer"):
        finch.SparseHashLevel(child, np.intp(4), pos_multiplier=pos_multiplier)


def test_bufferized_ndarray_level_format_properties():
    tensor = BufferizedNDArray.from_numpy(np.zeros((2, 3), dtype=np.int32))

    assert tensor.ftype.level_format_properties == [
        DenseProperty((0,)),
        DenseProperty((0, 1)),
    ]


@pytest.mark.parametrize(
    "tensor, expected",
    [
        (
            FillTensor((2, 3), 0),
            [
                DenseProperty((0,)),
                DenseProperty((0, 1)),
                RepeatedProperty((), (0,)),
                RepeatedProperty((0,), (1,)),
            ],
        ),
        (
            IndexTensor((2, 3)),
            [DenseProperty((0,)), DenseProperty((0, 1))],
        ),
        (ReshapeMaskTensor((2, 3), (3, 2), dtype=np.bool_), []),
        (EyeTensor((2, 3)), []),
        (
            UpperTriangleTensor((3, 4)),
            [BlockedProperty((0,), (1,)), BlockedProperty((1,), (0,))],
        ),
        (
            LowerTriangleTensor((3, 4)),
            [BlockedProperty((0,), (1,)), BlockedProperty((1,), (0,))],
        ),
        (PairSumTensor((3, 6)), [BlockedProperty((0,), (1,))]),
        (PairCarryTensor((6, 3)), [BlockedProperty((1,), (0,))]),
        (ReverseTensor((3, 3)), []),
        (RollTensor((3, 3), k=1), []),
        (
            RepeatTensor((3, 6), k=2),
            [BlockedProperty((0,), (1,)), RepeatedProperty((0,), (1,))],
        ),
        (OddEvenMergeSortPartnerMaskTensor((8, 8), p=2, k=1), []),
        (OddEvenMergeSortLowerMaskTensor(8, p=2, k=1), []),
        (OneHotMaskTensor(5, index=2), []),
        (ParityMaskTensor(5), []),
    ],
)
def test_symbolic_tensor_level_format_properties(tensor, expected):
    assert tensor.ftype.level_format_properties == expected


@pytest.mark.parametrize(
    "make_tensor, expected",
    [
        (lambda: finch.eye(3, 4, dtype=np.int32), np.eye(3, 4, dtype=np.int32)),
        (
            lambda: finch.eye(3, 4, k=1, dtype=np.int32),
            np.eye(3, 4, k=1, dtype=np.int32),
        ),
    ],
)
def test_matrix_pattern_tensors(make_tensor, expected):
    tensor = make_tensor()
    actual = np.array(
        [
            [tensor[i, j].item() for j in range(tensor.shape[1])]
            for i in range(tensor.shape[0])
        ],
        dtype=expected.dtype,
    )

    assert tensor.shape == expected.shape
    assert tensor.fill_value.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "mask, groups",
    [
        (finch.ChunkMaskTensor((4, 10), b=3), [0, 0, 0, 1, 1, 1, 2, 2, 2, 3]),
        (ChunkMaskTensor((3, 6), b=2, dtype=np.int32), [0, 0, 1, 1, 2, 2]),
        (ChunkMaskTensor((3, 3), b=1), [0, 1, 2]),
        (ChunkMaskTensor((1, 2), b=5), [0, 0]),
        (ChunkMaskTensor((0, 0), b=3), []),
        (finch.SplitMaskTensor((3, 10)), [0, 0, 0, 1, 1, 1, 2, 2, 2, 2]),
        (SplitMaskTensor((3, 6), dtype=np.float64), [0, 0, 1, 1, 2, 2]),
        (SplitMaskTensor((5, 3)), [1, 3, 4]),
        (SplitMaskTensor((1, 3)), [0, 0, 0]),
        (SplitMaskTensor((3, 0)), []),
    ],
)
def test_partition_mask_tensors(mask, groups):
    p, n = mask.shape
    groups = np.asarray(groups, dtype=np.intp)
    expected = (np.arange(p)[:, None] == groups[None, :]).astype(mask.fill_value.dtype)
    reconstructed = mask.ftype.construct(mask.shape)
    assert reconstructed.ftype == mask.ftype
    for tensor in (mask, reconstructed):
        actual = np.array(
            [tensor[idx].item() for idx in np.ndindex(tensor.shape)],
            dtype=tensor.fill_value.dtype,
        ).reshape(tensor.shape)
        np.testing.assert_array_equal(actual, expected)

    data = np.arange(1, n + 1, dtype=np.int64)[None, :]
    result = finch.compute(finch.sum(finch.defer(mask) * finch.defer(data), axis=1))
    np.testing.assert_array_equal(to_numpy(result), (expected * data).sum(axis=1))


@pytest.mark.parametrize("b", [0, -1])
def test_chunk_mask_requires_positive_chunk_size(b):
    with pytest.raises(ValueError, match="b must be positive"):
        ChunkMaskTensor((4, 10), b=b)


def test_chunk_mask_requires_integer_chunk_size():
    with pytest.raises(TypeError):
        ChunkMaskTensor((4, 10), b=2.5)  # ty: ignore[invalid-argument-type]


def test_chunk_mask_requires_matching_shape():
    with pytest.raises(ValueError, match=r"shape\[0\] must equal"):
        ChunkMaskTensor((3, 10), b=3)


@pytest.mark.parametrize("p", [0, -1])
def test_split_mask_requires_positive_region_count(p):
    with pytest.raises(ValueError, match=r"shape\[0\] must be positive"):
        SplitMaskTensor((p, 10))


@pytest.mark.parametrize(
    "make_mask",
    [lambda: ChunkMaskTensor((0, -1), b=3), lambda: SplitMaskTensor((3, -1))],
    ids=["chunk", "split"],
)
def test_partition_masks_require_nonnegative_length(make_mask):
    with pytest.raises(ValueError, match="n must be nonnegative"):
        make_mask()


@pytest.mark.parametrize(
    "shape, expected",
    [
        (16, [0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1]),
        ((4, 5), [[1, 0, 0, 0, 0], [0, 1, 1, 1, 0], [1, 0, 0, 0, 0], [0, 0, 1, 0, 0]]),
    ],
)
def test_random_mask_matches_julia_seeded_values(shape, expected):
    mask = finch.RandomMaskTensor(shape, 0.5, seed=42, dtype=np.intp)
    reconstructed = mask.ftype.construct(mask.shape)
    assert reconstructed.ftype == mask.ftype
    for tensor in (mask, reconstructed):
        actual = np.array([tensor[idx].item() for idx in np.ndindex(tensor.shape)])
        np.testing.assert_array_equal(actual.reshape(tensor.shape), expected)
        assert actual.dtype == np.dtype(np.intp)
    result = finch.compute(finch.defer(mask) + finch.defer(np.zeros(mask.shape)))
    np.testing.assert_array_equal(to_numpy(result), expected)


@pytest.mark.parametrize("shape", [(), (0,), (3, 0), (5,), (2, 3, 4)])
@pytest.mark.parametrize("p", [0.0, 1.0])
def test_random_mask_constant_probabilities(shape, p):
    mask = RandomMaskTensor(shape, p, seed=(1 << 64) - 1)
    assert mask.shape == shape
    assert mask.fill_value.dtype == np.dtype(np.bool_)
    for idx in np.ndindex(shape):
        assert mask[idx].item() == bool(p)
    if not shape:
        assert mask.item() == bool(p)


@pytest.mark.parametrize(
    "seed, p, expected",
    [
        (0, np.nextafter(0.0, 1.0), True),
        (42, 0.4, True),
        ((1 << 63) - 1, 0.5, True),
        (1 << 63, 0.5, False),
        ((1 << 64) - 1, np.nextafter(1.0, 0.0), False),
    ],
)
def test_random_mask_scalar_uses_seed_directly(seed, p, expected):
    mask = RandomMaskTensor((), p, seed=seed)
    assert mask[()].item() == expected
    assert mask.item() == expected


@pytest.mark.parametrize("bit_generator", [np.random.PCG64, np.random.MT19937])
def test_random_mask_accepts_rng(bit_generator):
    rng = np.random.Generator(bit_generator(42))
    reference = np.random.Generator(bit_generator(42))
    seed = int(reference.integers(0, 1 << 64, dtype=np.uint64))
    mask = RandomMaskTensor((3, 4), 0.5, rng=rng)
    same = RandomMaskTensor((3, 4), 0.5, seed=seed)
    assert mask.ftype == same.ftype
    reconstructed = mask.ftype.construct(mask.shape)
    for idx in reversed(list(np.ndindex(mask.shape))):
        assert mask[idx].item() == same[idx].item() == reconstructed[idx].item()
    RandomMaskTensor((3, 4), 0.5, rng=rng, seed=42)
    assert rng.integers(0, 1 << 64, dtype=np.uint64) == reference.integers(
        0, 1 << 64, dtype=np.uint64
    )


def test_random_mask_coordinates_do_not_depend_on_shape():
    shape = (int(np.iinfo(np.intp).max), int(np.iinfo(np.intp).max), 8)
    huge = RandomMaskTensor(shape, 0.5, seed=42)
    small = RandomMaskTensor((4, 5, 2), 0.5, seed=42)
    assert huge.shape == shape
    for idx in np.ndindex(small.shape):
        assert huge[idx].item() == small[idx].item()


@pytest.mark.parametrize("p", [-0.1, 1.1, np.nan, np.inf, -np.inf])
def test_random_mask_requires_probability(p):
    with pytest.raises(ValueError, match="p must lie"):
        RandomMaskTensor(3, p)


def test_random_mask_validates_probability_before_rounding():
    from fractions import Fraction

    with pytest.raises(ValueError, match="p must lie"):
        RandomMaskTensor(3, Fraction((1 << 64) + 1, 1 << 64))  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("seed", [-1, 1 << 64])
def test_random_mask_requires_uint64_seed(seed):
    with pytest.raises(ValueError, match="seed must lie"):
        RandomMaskTensor(3, 0.5, seed=seed)


def test_random_mask_requires_integer_seed():
    with pytest.raises(TypeError):
        RandomMaskTensor(3, 0.5, seed=0.5)  # ty: ignore[invalid-argument-type]


def test_random_mask_requires_nonnegative_shape():
    with pytest.raises(ValueError, match="shape dimensions must be nonnegative"):
        RandomMaskTensor((3, -1), 0.5)


def test_random_mask_requires_intp_dimensions():
    with pytest.raises(OverflowError, match="shape dimensions must fit in intp"):
        RandomMaskTensor((int(np.iinfo(np.intp).max) + 1,), 0.5)


def test_lazy_matrix_pattern_tensor_compute():
    tensor = finch.defer(EyeTensor((2, 3), dtype=np.int32))
    result = finch.compute(tensor)

    assert tensor.shape == (2, 3)
    assert result.fill_value.dtype == np.dtype(np.int32)
    actual = np.array(
        [
            [result[i, j].item() for j in range(result.shape[1])]
            for i in range(result.shape[0])
        ],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(actual, np.eye(2, 3, dtype=np.int32))


@pytest.mark.parametrize(
    "tensor",
    [
        EyeTensor((2, 3)),
        ParityMaskTensor(3),
        ReshapeMaskTensor((2, 3), (3, 2), dtype=np.bool_),
    ],
)
def test_pattern_tensors_share_parent(tensor):
    assert isinstance(tensor, PatternTensor)
    assert isinstance(tensor, finch.PatternTensor)
    assert isinstance(tensor.ftype.construct(tensor.shape), type(tensor))


@pytest.mark.parametrize(
    "tensor",
    [
        finch.ReshapeMaskTensor((2, 3), (3, 2), dtype=np.bool_),
        FillTensor((2, 3), 0),
        IndexTensor((2, 3)),
        ParityMaskTensor(3),
        EyeTensor((2, 3)),
    ],
)
def test_symbolic_tensors_reject_materialization(tensor):
    with pytest.raises(NotImplementedError, match="does not support to_numpy"):
        tensor.to_numpy()
    with pytest.raises(NotImplementedError, match="does not support to_scipy"):
        tensor.to_scipy()


@pytest.mark.parametrize("k", [-1, 0, 1])
def test_triu_tril(k):
    arr = np.arange(12, dtype=np.int32).reshape((3, 4))

    np.testing.assert_array_equal(to_numpy(finch.triu(arr, k=k)), np.triu(arr, k=k))
    np.testing.assert_array_equal(to_numpy(finch.tril(arr, k=k)), np.tril(arr, k=k))


@pytest.mark.parametrize("k", [-1, 0, 1])
def test_diag(k):
    vec = np.array([1, 2, 3], dtype=np.int32)
    mat = np.arange(12, dtype=np.int32).reshape((3, 4))

    np.testing.assert_array_equal(to_numpy(finch.diag(vec, k=k)), np.diag(vec, k=k))
    np.testing.assert_array_equal(to_numpy(finch.diag(mat, k=k)), np.diag(mat, k=k))


@pytest.mark.parametrize(
    "arr, axis, n",
    [
        (np.arange(5, dtype=np.int32), -1, 1),
        (np.array([0, 2, 7, 15], dtype=np.uint8), -1, 2),
        (np.arange(6, dtype=np.float32).reshape((2, 3)), -1, 1),
        (np.arange(24, dtype=np.int64).reshape((2, 3, 4)), 0, 1),
        (np.arange(24, dtype=np.int64).reshape((2, 3, 4)), 1, 2),
        (np.arange(24, dtype=np.int64).reshape((2, 3, 4)), 2, 2),
    ],
)
def test_diff(arr, axis, n):
    expected = np.diff(arr, axis=axis, n=n)

    np.testing.assert_array_equal(
        to_numpy(finch.diff(arr, axis=axis, n=n)),
        expected,
    )
    np.testing.assert_array_equal(
        to_numpy(finch.compute(finch.diff(finch.defer(arr), axis=axis, n=n))),
        expected,
    )


def test_diff_n_zero():
    arr = np.arange(6, dtype=np.float32).reshape((2, 3))

    np.testing.assert_array_equal(to_numpy(finch.diff(arr, n=0)), arr)
    np.testing.assert_array_equal(
        to_numpy(finch.compute(finch.diff(finch.defer(arr), n=0))),
        arr,
    )


def test_diff_empty_axis():
    arr = np.arange(3, dtype=np.int32)
    expected = np.diff(arr, n=4)

    np.testing.assert_array_equal(to_numpy(finch.diff(arr, n=4)), expected)
    np.testing.assert_array_equal(
        to_numpy(finch.compute(finch.diff(finch.defer(arr), n=4))),
        expected,
    )


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.uint8, np.uint16])
def test_sum_integer_accumulation_dtype(dtype):
    arr = np.arange(6, dtype=dtype)
    result = finch.sum(arr)

    assert to_numpy(result).dtype == np.sum(arr).dtype


@pytest.mark.parametrize(
    "arr, axis, dtype, include_initial",
    [
        (np.arange(5, dtype=np.int32), None, None, False),
        (np.arange(6, dtype=np.float32).reshape((2, 3)), 1, None, False),
        (np.arange(6, dtype=np.int16).reshape((2, 3)), 0, np.int64, False),
        (np.arange(6, dtype=np.uint8).reshape((2, 3)), -1, None, True),
        (np.arange(6, dtype=np.float64).reshape((2, 3)), 1, np.float32, True),
    ],
)
def test_cumulative_sum(arr, axis, dtype, include_initial):
    np_axis = 0 if axis is None else axis
    expected = np.cumsum(arr, axis=np_axis, dtype=dtype)
    if include_initial:
        pad_shape = list(expected.shape)
        pad_shape[np_axis] = 1
        expected = np.concatenate(
            (np.zeros(tuple(pad_shape), dtype=expected.dtype), expected),
            axis=np_axis,
        )

    result = finch.cumulative_sum(
        arr, axis=axis, dtype=dtype, include_initial=include_initial
    )
    lazy_result = finch.compute(
        finch.cumulative_sum(
            finch.defer(arr),
            axis=axis,
            dtype=dtype,
            include_initial=include_initial,
        )
    )

    np.testing.assert_array_equal(to_numpy(result), expected)
    np.testing.assert_array_equal(to_numpy(lazy_result), expected)
    assert to_numpy(result).dtype == expected.dtype
    assert to_numpy(lazy_result).dtype == expected.dtype


@pytest.mark.parametrize(
    "arr, axis, dtype, include_initial",
    [
        (np.arange(1, 6, dtype=np.int32), None, None, False),
        (np.arange(1, 7, dtype=np.float32).reshape((2, 3)), 1, None, False),
        (np.arange(1, 7, dtype=np.int16).reshape((2, 3)), 0, np.int64, False),
        (np.arange(1, 7, dtype=np.uint8).reshape((2, 3)), -1, None, True),
        (np.arange(1, 7, dtype=np.float64).reshape((2, 3)), 1, np.float32, True),
    ],
)
def test_cumulative_prod(arr, axis, dtype, include_initial):
    np_axis = 0 if axis is None else axis
    expected = np.cumprod(arr, axis=np_axis, dtype=dtype)
    if include_initial:
        pad_shape = list(expected.shape)
        pad_shape[np_axis] = 1
        expected = np.concatenate(
            (np.ones(tuple(pad_shape), dtype=expected.dtype), expected),
            axis=np_axis,
        )

    result = finch.cumulative_prod(
        arr, axis=axis, dtype=dtype, include_initial=include_initial
    )
    lazy_result = finch.compute(
        finch.cumulative_prod(
            finch.defer(arr),
            axis=axis,
            dtype=dtype,
            include_initial=include_initial,
        )
    )

    np.testing.assert_array_equal(to_numpy(result), expected)
    np.testing.assert_array_equal(to_numpy(lazy_result), expected)
    assert to_numpy(result).dtype == expected.dtype
    assert to_numpy(lazy_result).dtype == expected.dtype


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_trace(offset):
    arr = np.arange(12, dtype=np.int32).reshape((3, 4))

    assert finch.trace(arr, offset=offset).item() == np.trace(arr, offset=offset)


def test_lazy_array_api_matrix_functions():
    arr = np.arange(12, dtype=np.int32).reshape((3, 4))
    x = finch.defer(arr)

    np.testing.assert_array_equal(
        to_numpy(finch.compute(finch.triu(x, k=1))), np.triu(arr, k=1)
    )
    np.testing.assert_array_equal(
        to_numpy(finch.compute(finch.tril(x, k=-1))), np.tril(arr, k=-1)
    )
    np.testing.assert_array_equal(
        to_numpy(finch.compute(finch.diag(x, k=1))), np.diag(arr, k=1)
    )
    assert finch.compute(finch.trace(x, offset=1)).item() == np.trace(arr, offset=1)


@pytest.mark.parametrize("csr_type", [scipy.sparse.csr_matrix, scipy.sparse.csr_array])
def test_asarray_scipy_sparse(csr_type):
    csr = csr_type(
        (
            np.array([1.0, 2.0, 3.0]),
            np.array([0, 2, 1], dtype=np.int32),
            np.array([0, 2, 3], dtype=np.int32),
        ),
        shape=(2, 3),
    )

    tensor = asarray(csr)

    assert isinstance(tensor, FiberTensor)
    assert isinstance(tensor.lvl, DenseLevel)
    assert isinstance(tensor.lvl.lvl, SparseListLevel)
    assert isinstance(tensor.lvl.lvl.lvl, ElementLevel)
    np.testing.assert_array_equal(tensor.lvl.lvl.lvl.val.arr, csr.data)
    assert tensor.lvl.lvl.idx is not None
    np.testing.assert_array_equal(tensor.lvl.lvl.idx.arr, csr.indices)
    assert tensor.lvl.lvl.ptr is not None
    np.testing.assert_array_equal(tensor.lvl.lvl.ptr.arr, csr.indptr)

    scipy_tensor = to_scipy(tensor)
    np.testing.assert_array_equal(scipy_tensor.data, csr.data)
    np.testing.assert_array_equal(scipy_tensor.indices, csr.indices)
    np.testing.assert_array_equal(scipy_tensor.indptr, csr.indptr)


@pytest.mark.parametrize("coo_type", [scipy.sparse.coo_matrix, scipy.sparse.coo_array])
def test_asarray_scipy_coo(coo_type):
    coo = coo_type(
        (
            np.array([1.0, 2.0, 3.0]),
            (
                np.array([0, 0, 1], dtype=np.int32),
                np.array([0, 2, 1], dtype=np.int32),
            ),
        ),
        shape=(2, 3),
    )

    tensor = asarray(coo)

    assert isinstance(tensor, FiberTensor)
    assert isinstance(tensor.lvl, SparseCOOLevel)
    assert isinstance(tensor.lvl.lvl, ElementLevel)
    np.testing.assert_array_equal(tensor.lvl.lvl.val.arr, coo.data)
    np.testing.assert_array_equal(tensor.lvl.tbl[0].arr, coo.row)
    np.testing.assert_array_equal(tensor.lvl.tbl[1].arr, coo.col)
    assert all(type(d) is np.int32 for d in tensor.lvl.coo_shape)

    scipy_tensor = to_scipy(tensor)
    np.testing.assert_array_equal(scipy_tensor.data, coo.data)
    np.testing.assert_array_equal(scipy_tensor.row, coo.row)
    np.testing.assert_array_equal(scipy_tensor.col, coo.col)


def test_fiber_tensor_to_csr():
    data = np.array([1.0, 2.0, 3.0])
    indices = np.array([0, 2, 1], dtype=np.int32)
    indptr = np.array([0, 2, 3], dtype=np.int32)

    tensor = FiberTensor(
        DenseLevel(
            SparseListLevel(
                ElementLevel(
                    element(
                        fill_type=np.float64(0),
                        position_type=int32,
                    ),
                    NumpyBuffer(data),
                ),
                np.int32(3),
                NumpyBuffer(indptr),
                NumpyBuffer(indices),
            ),
            np.int32(2),
        )
    )

    scipy_tensor = to_scipy(tensor)

    assert isinstance(scipy_tensor, scipy.sparse.csr_array)
    np.testing.assert_array_equal(scipy_tensor.data, data)
    np.testing.assert_array_equal(scipy_tensor.indices, indices)
    np.testing.assert_array_equal(scipy_tensor.indptr, indptr)
    assert np.shares_memory(scipy_tensor.data, data)
    assert np.shares_memory(scipy_tensor.indices, indices)
    assert np.shares_memory(scipy_tensor.indptr, indptr)


def test_fiber_tensor_to_coo():
    data = np.array([1.0, 2.0, 3.0])
    row = np.array([0, 1, 1], dtype=np.int32)
    col = np.array([0, 1, 2], dtype=np.int32)

    tensor = FiberTensor(
        SparseCOOLevel(
            ElementLevel(
                element(
                    fill_type=np.float64(0),
                    position_type=int32,
                ),
                NumpyBuffer(data),
            ),
            (np.int32(2), np.int32(3)),
            tbl=(NumpyBuffer(row), NumpyBuffer(col)),
        )
    )

    scipy_tensor = to_scipy(tensor)

    assert isinstance(scipy_tensor, scipy.sparse.coo_array)
    np.testing.assert_array_equal(scipy_tensor.data, data)
    np.testing.assert_array_equal(scipy_tensor.row, row)
    np.testing.assert_array_equal(scipy_tensor.col, col)
    assert np.shares_memory(scipy_tensor.data, data)
    assert np.shares_memory(scipy_tensor.row, row)
    assert np.shares_memory(scipy_tensor.col, col)


@pytest.mark.parametrize("dimension_type", [np.int32, np.int64])
def test_dense_stride_stops_at_sparse_level(dimension_type):
    elem = ElementLevel(element(0, finch.int32))
    sparse = SparseListLevel(DenseLevel(elem, dimension_type(7)), dimension_type(5))
    inner = DenseLevel(sparse, dimension_type(3))
    outer = DenseLevel(inner, dimension_type(2))
    assert inner.stride == 1
    assert outer.stride == 3
    assert type(outer.stride) is dimension_type
    assert not hasattr(sparse, "stride")
    fields = [getattr(sparse, name) for name, _ in sparse.ftype.struct_fields]
    rebuilt = sparse.ftype.from_fields(*fields)
    assert rebuilt.lvl is sparse.lvl
    assert rebuilt.ptr is sparse.ptr
    assert rebuilt.idx is sparse.idx


@pytest.mark.parametrize("inner_size, expected", [(4, 4), (0, 0)])
def test_dense_stride(inner_size, expected):
    elem = ElementLevel(element(0, finch.int32))
    inner = DenseLevel(elem, np.intp(inner_size))
    outer = DenseLevel(inner, np.intp(2))
    assert inner.stride == 1
    assert outer.stride == expected
