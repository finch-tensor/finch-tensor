# Why `finch-tensor`?

Sparse tensors appear in machine learning, quantum chemistry, and graph analytics, for example as pruned neural network weights, the block-sparse amplitude tensors of coupled-cluster methods, and the adjacency matrices of large graphs. A sparse tensor is an array of any number of dimensions that stores only the entries that differ from a fill value, usually zero.

Python libraries support sparse tensors unevenly. [`scipy.sparse`](https://docs.scipy.org/doc/scipy/reference/sparse.html) provides seven formats (CSR, CSC, COO, BSR, DIA, DOK, and LIL) for one- and two-dimensional arrays. Since SciPy 1.15, its COO format also holds arrays with more than two dimensions, while the other six formats remain limited to two. [`pydata/sparse`](https://sparse.pydata.org/) supports arrays of any number of dimensions in its COO, GCXS, and DOK formats.

Both libraries implement each operation separately for a fixed set of storage formats. Supporting a new operation or format therefore means writing new kernels, and neither library supports binary operations on tensors of different formats.

`finch-tensor` replaces hand-written sparse kernels with a compiler. It traces a program written against the [Array API standard](https://data-apis.org/array-api/latest/), chooses a loop order and intermediate formats, and generates code specialized to how every input is stored.

| Feature / Tool                      | [`finch-tensor`](https://github.com/finch-tensor/finch-tensor) | [`scipy.sparse`](https://docs.scipy.org/doc/scipy/reference/sparse.html) | [`pydata/sparse`](https://sparse.pydata.org/) |
| :---                                | ---:      | ---:         | ---:          |
| Sparse Array Operations and Formats | &check;   | &check;      | &check;       |
| Tensor Support                      | &check;   | COO only     | &check;       |
| Optimizing Compiler / Scheduler     | &check;   | &cross;      | &cross;       |
| Custom Sparse Array Formats         | &check;   | &cross;      | &cross;       |
| Binary operations supported on tensors of different formats | &check;   | &cross;      | &cross;       |
| Multiple Backend Targets            | &check;   | &cross;      | &check;       |

## Formats built from levels

`finch-tensor` describes a tensor format as a stack of levels, one per dimension (a `sparse_coo` level can cover several), with an `element` level at the bottom that holds the values. It supports five level types: `dense`, `sparse_list`, `sparse_hash`, `sparse_bytemap`, and `sparse_coo`.

Composing levels produces familiar formats. `dense(sparse_list(element))` is CSR, `sparse_list(sparse_list(element))` is DCSR, `dense(sparse_list(sparse_list(element)))` is CSF for three-dimensional tensors, and `dense(sparse_hash(element))` stores each row of a matrix as a hash table.

```py
csr = finch.fiber_tensor(finch.dense(finch.sparse_list(finch.element(0.0), finch.intp)))
dcsr = finch.fiber_tensor(
    finch.sparse_list(finch.sparse_list(finch.element(0.0), finch.intp), finch.intp)
)
hashed = finch.fiber_tensor(finch.dense(finch.sparse_hash(finch.element(0.0), finch.intp)))
```

## Structure beyond sparsity

`finch-tensor` also supports structure beyond sparsity, through tensors such as `EyeTensor`, `UpperTriangleTensor`, `LowerTriangleTensor`, `FillTensor`, and `RepeatTensor`.

<figure markdown="span">
  ![Eight kinds of array structure: repeated values, sparse, banded, circular shift, triangular, symmetric, range query, and blocked](images/structures-examples.png){ width="480" }
</figure>

## Fused programs

`finch-tensor` defers array operations and compiles them together. A function marked with `finch.fused` runs as one program, so the scheduler can fuse every operation in the function and skip the fill values of every sparse input.

```pycon
>>> import scipy.sparse as sps
>>> import finch

>>> finch.set_default_scheduler(finch.COMPILE_NUMBA)

# Define sparse tensors A and B
>>> A = finch.asarray(sps.csr_array([[0, 1.1, 0], [2.2, 0, 3.3], [4.4, 0, 0], [0, 0, 5.5]]))
>>> B = finch.asarray(sps.csr_array([[0, 1.0, 1.0], [1.0, 0, 0], [0, 0, 1.0], [0, 0, 1.0]]))

# Element-wise multiplication and a max-plus row reduction, fused into one program
>>> @finch.fused
... def mul_and_row_max(A, B):
...     return A * B, finch.max(A + B, axis=1)

>>> C, D = finch.fuse(mul_and_row_max, A, B)
>>> finch.to_numpy(C)
array([[0. , 1.1, 0. ],
       [2.2, 0. , 0. ],
       [0. , 0. , 0. ],
       [0. , 0. , 5.5]])
>>> finch.to_numpy(D)
array([2.1, 3.3, 4.4, 6.5])
```

## Schedulers and backends

A scheduler decides the loop order and the format of each intermediate result, and users can swap schedulers, for example to use the [Galley](https://github.com/finch-tensor/galley-jl-python) optimizer. Users also choose the backend that runs the generated code: an interpreter for debugging, or a compiled target such as [`numba`](https://numba.pydata.org/), [`mlir`](https://mlir.llvm.org/), C, or [`julia`](https://julialang.org/). The C backend is used by default.
