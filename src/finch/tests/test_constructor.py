import pytest

import numpy as np
import scipy.sparse as sps

from finch.algebra import StaticFill
from finch.interface.constructor import (
    asarray,
    from_numpy,
    from_parts_coo,
    from_parts_csr,
    from_pydata,
    from_scipy,
    to_numpy,
    to_scipy,
)
from finch.tensor.scalar import Scalar

from .conftest import finch_assert_equal


def test_to_numpy_scalar():
    actual = to_numpy(Scalar(np.int64(0)))

    np.testing.assert_array_equal(actual, np.int64(0))
    assert actual.shape == ()


@pytest.mark.parametrize(
    "a",
    [
        np.array([1.0, 2.0, 3.0]),
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        np.array(5.0),
    ],
)
def test_from_numpy_wraps_array(a):
    t = from_numpy(a)
    finch_assert_equal(t, a)


@pytest.mark.parametrize(
    "a",
    [
        np.array([1.0, 2.0, 3.0]),
        np.array([[1.0, 2.0], [3.0, 4.0]]),
    ],
)
def test_from_numpy_is_zero_copy(a):
    t = from_numpy(a)
    a.flat[0] = 99.0
    assert to_numpy(t).flat[0] == 99.0


@pytest.mark.parametrize(
    "a",
    [
        np.array([[1.0, 0.0], [0.0, 2.0]]),
        np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]]),
    ],
)
@pytest.mark.skip(
    reason=(
        "Lower-level interpreter cannot declare FiberTensor outputs "
        "during CSR-to-dense reformat."
    )
)
def test_from_scipy_csr_wraps_matrix(a):
    mat = sps.csr_matrix(a)
    t = from_scipy(mat)
    np.testing.assert_array_equal(to_numpy(t), mat.toarray())


@pytest.mark.skip(
    reason=(
        "Lower-level interpreter cannot declare FiberTensor outputs "
        "during CSR-to-dense reformat."
    )
)
@pytest.mark.parametrize(
    "data, indices, indptr, shape, expected",
    [
        (
            np.array([1.0, 2.0]),
            np.array([0, 1], dtype=np.int64),
            np.array([0, 2], dtype=np.int64),
            (1, 2),
            np.array([[1.0, 2.0]]),
        ),
        (
            np.array([1.0, 2.0, 3.0]),
            np.array([0, 2, 1], dtype=np.int64),
            np.array([0, 2, 3], dtype=np.int64),
            (2, 3),
            np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]]),
        ),
    ],
)
def test_from_parts_csr(data, indices, indptr, shape, expected):
    t = from_parts_csr(data, indices, indptr, shape=shape)
    np.testing.assert_array_equal(to_numpy(t), expected)


@pytest.mark.skip(
    reason=(
        "Lower-level interpreter cannot declare FiberTensor outputs "
        "during CSR-to-dense reformat."
    )
)
def test_from_parts_csr_is_zero_copy():
    data = np.array([1.0, 2.0])
    indices = np.array([0, 1], dtype=np.int64)
    indptr = np.array([0, 2], dtype=np.int64)
    t = from_parts_csr(data, indices, indptr, shape=(1, 2))
    data[0] = 99.0
    assert to_numpy(t)[0, 0] == 99.0


@pytest.mark.parametrize(
    "data, indices, indptr, shape, match",
    [
        (
            np.array([1.0]),
            np.array([0], dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            (1, 1, 1),
            "2D",
        ),
        (
            np.array([1.0]),
            np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int64),
            (1, 1),
            "indptr",
        ),
        (
            np.array([1.0, 2.0]),
            np.array([0], dtype=np.int64),
            np.array([0, 2], dtype=np.int64),
            (1, 2),
            "indices",
        ),
    ],
)
def test_from_parts_csr_rejects_malformed(data, indices, indptr, shape, match):
    with pytest.raises(ValueError, match=match):
        from_parts_csr(data, indices, indptr, shape=shape)


@pytest.mark.skip(reason="COO format is not working in the lower-level reformat path.")
def test_from_pydata_coo_roundtrip():
    sparse = pytest.importorskip("sparse")
    coo = sparse.COO(coords=[[0, 1], [0, 1]], data=[1.0, 2.0], shape=(2, 2))
    t = from_pydata(coo)
    np.testing.assert_array_equal(to_numpy(t), coo.todense())


@pytest.mark.parametrize("compressed_axes", [(0,), (1,)])
@pytest.mark.skip(reason="Lower-level interpreter cannot declare FiberTensor outputs.")
def test_from_pydata_gcxs(compressed_axes):
    sparse = pytest.importorskip("sparse")
    coo = sparse.COO(
        coords=[[0, 1, 2], [1, 3, 0]],
        data=[1.0, 2.0, 3.0],
        shape=(3, 4),
    )
    gcxs = sparse.GCXS.from_coo(coo, compressed_axes=compressed_axes)

    for tensor in (from_pydata(gcxs), asarray(gcxs)):
        np.testing.assert_array_equal(to_numpy(tensor), coo.todense())

    with pytest.raises(ValueError, match="Unable to avoid copy"):
        from_pydata(gcxs, copy=False)


@pytest.mark.skip(reason="COO format is not working in the lower-level reformat path.")
@pytest.mark.parametrize(
    "coords, data, shape, expected",
    [
        (
            np.array([[0, 1], [0, 1]], dtype=np.int64),
            np.array([1.0, 2.0]),
            (2, 2),
            np.array([[1.0, 0.0], [0.0, 2.0]]),
        ),
        (
            np.array([[0, 2], [2, 1]], dtype=np.int64),
            np.array([3.0, 5.0]),
            (3, 3),
            np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 0.0], [0.0, 5.0, 0.0]]),
        ),
    ],
)
def test_from_parts_coo_roundtrip(coords, data, shape, expected):
    t = from_parts_coo(coords, data, shape=shape)
    np.testing.assert_array_equal(to_numpy(t), expected)


def test_from_parts_coo_sorts_coordinates_and_data():
    coords = np.array([[1, 0, 0, 1], [0, 2, 1, 1]], dtype=np.int64)
    data = np.array([10.0, 20.0, 30.0, 40.0])

    tensor = from_parts_coo(coords, data, shape=(2, 3))
    sparse = to_scipy(tensor)

    np.testing.assert_array_equal(sparse.row, [0, 0, 1, 1])
    np.testing.assert_array_equal(sparse.col, [1, 2, 0, 1])
    np.testing.assert_array_equal(sparse.data, [30.0, 20.0, 10.0, 40.0])


@pytest.mark.skip(reason="COO format is not working in the lower-level reformat path.")
def test_from_parts_coo_accepts_index_vectors_and_infers_shape():
    tensor = from_parts_coo(([1, 0, 0], [0, 2, 1]), [10.0, 20.0, 30.0])

    assert tensor.shape == (2, 3)
    np.testing.assert_array_equal(
        to_numpy(tensor),
        np.array([[0.0, 30.0, 20.0], [10.0, 0.0, 0.0]]),
    )


def test_from_parts_coo_requires_shape_for_empty_coordinates():
    with pytest.raises(
        ValueError, match="Cannot infer shape from empty COO coordinates"
    ):
        from_parts_coo(np.empty((2, 0), dtype=np.int64), np.array([]))

    tensor = from_parts_coo(
        np.empty((2, 0), dtype=np.int64),
        np.array([]),
        shape=(2, 3),
    )
    assert tensor.shape == (2, 3)


def test_from_scipy_csr_is_zero_copy():
    source = sps.csr_matrix(np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]]))
    t = to_scipy(from_scipy(source, copy=False))

    np.testing.assert_array_equal(t.toarray(), source.toarray())
    assert np.shares_memory(t.data, source.data)
    assert np.shares_memory(t.indices, source.indices)
    assert np.shares_memory(t.indptr, source.indptr)


def test_from_pydata_returns_fiber_tensor():
    from finch.tensor import BufferizedNDArray, FiberTensor

    sparse = pytest.importorskip("sparse")
    coo = sparse.COO(coords=[[0, 1], [0, 1]], data=[1.0, 2.0], shape=(2, 2))
    t = from_pydata(coo)
    assert isinstance(t, FiberTensor)
    assert not isinstance(t, BufferizedNDArray)


def test_from_parts_csr_returns_fiber_tensor():
    from finch.tensor import BufferizedNDArray, FiberTensor

    data = np.array([1.0, 2.0])
    indices = np.array([0, 1], dtype=np.int64)
    indptr = np.array([0, 2], dtype=np.int64)
    t = from_parts_csr(data, indices, indptr, shape=(1, 2))
    assert isinstance(t, FiberTensor)
    assert not isinstance(t, BufferizedNDArray)


def test_from_parts_coo_returns_fiber_tensor():
    from finch.tensor import BufferizedNDArray, FiberTensor

    coords = np.array([[0, 1], [0, 1]], dtype=np.int64)
    data = np.array([1.0, 2.0])
    t = from_parts_coo(coords, data, shape=(2, 2))
    assert isinstance(t, FiberTensor)
    assert not isinstance(t, BufferizedNDArray)


@pytest.mark.parametrize(
    "coords, data, shape, match",
    [
        (
            np.array([0, 1], dtype=np.int64),
            np.array([1.0, 2.0]),
            (2, 2),
            "2D",
        ),
        (
            np.array([[0, 1], [0, 1]], dtype=np.int64),
            np.array([1.0, 2.0]),
            (2, 2, 2),
            "shape",
        ),
        (
            np.array([[0, 1], [0, 1]], dtype=np.int64),
            np.array([1.0]),
            (2, 2),
            "second dimension",
        ),
    ],
)
def test_from_parts_coo_rejects_malformed(coords, data, shape, match):
    with pytest.raises(ValueError, match=match):
        from_parts_coo(coords, data, shape=shape)


@pytest.mark.skip(reason="COO format is not working in the lower-level reformat path.")
@pytest.mark.parametrize(
    "a",
    [
        np.array([[1.0, 0.0], [0.0, 2.0]]),
        np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]]),
    ],
)
def test_from_scipy_coo_wraps_matrix(a):
    mat = sps.coo_matrix(a)
    t = from_scipy(mat)
    np.testing.assert_array_equal(to_numpy(t), mat.toarray())


@pytest.mark.parametrize(
    "sparse_type",
    [
        pytest.param(
            sps.csr_matrix,
            marks=pytest.mark.skip(
                reason=(
                    "Lower-level interpreter cannot declare FiberTensor outputs "
                    "during CSR-to-dense reformat."
                )
            ),
        ),
        pytest.param(
            sps.coo_matrix,
            marks=pytest.mark.skip(
                reason="COO format is not working in the lower-level reformat path."
            ),
        ),
    ],
)
def test_from_scipy_sparse_to_numpy_reformats_dense(sparse_type):
    expected = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])
    tensor = from_scipy(sparse_type(expected))

    np.testing.assert_array_equal(to_numpy(tensor), expected)


@pytest.mark.skip(reason="COO format is not working in the lower-level reformat path.")
def test_sparse_coo_to_numpy_preserves_nonzero_fill():
    tensor = from_parts_coo(
        np.array([[0], [1]], dtype=np.intp),
        np.array([2], dtype=np.int64),
        shape=(2, 2),
    ).with_fill(StaticFill(np.int64(7)))

    np.testing.assert_array_equal(
        to_numpy(tensor),
        np.array([[7, 2], [7, 7]], dtype=np.int64),
    )
