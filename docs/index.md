`finch-tensor` is a compiler for sparse and structured multidimensional arrays in Python. It compiles array programs written in Python to multiple backend targets, including [`numba`](https://numba.pydata.org/), [`mlir`](https://mlir.llvm.org/), C, and [`julia`](https://julialang.org/).

!!! warning "Under construction"
    `finch-tensor` remains under active development. Please use
    [Finch.jl](https://github.com/finch-tensor/Finch.jl) for benchmarking.

## Why `finch-tensor`?

`finch-tensor` was built to make sparse and structured array programming easier and more efficient. `finch-tensor` leverages compiler technology to automatically generate customized, fused sparse kernels for each specific use case. This allows users to write readable sparse array programs without worrying about the performance of the generated code. `finch-tensor` can automatically generate efficient implementations even for unique problems that lack existing library solutions.

A scheduler decides the loop order and the format of each intermediate result, and users can swap schedulers, for example to use the [Galley](https://github.com/finch-tensor/galley-jl-python) optimizer. Users also choose the backend that runs the generated code: an interpreter for debugging, or a compiled target such as [`numba`](https://numba.pydata.org/), [`mlir`](https://mlir.llvm.org/), C, or [`julia`](https://julialang.org/).

| Feature / Tool                      | [`finch-tensor`](https://github.com/finch-tensor/finch-tensor) | [`scipy.sparse`](https://docs.scipy.org/doc/scipy/reference/sparse.html) | [`pydata/sparse`](https://sparse.pydata.org/) |
| :---                                | ---:      | ---:         | ---:          |
| Sparse Array Operations and Formats | &check;   | &check;      | &check;       |
| Tensor Support                      | &check;   | &cross;      | &cross;       |
| Optimizing Compiler / Scheduler     | &check;   | &cross;      | &cross;       |
| Custom Sparse Array Formats         | &check;   | &cross;      | &cross;       |
| Binary operations supported on tensors of different formats | &check;   | &cross;      | &cross;       |
| Multiple Backend Targets            | &check;   | &cross;      | &check;       |

<!--
### Dimensionality

Previous work in the python ecosystem often restricts the user to only two dimensions worth of sparsity. Finch has no such restriction. This makes finch extremely powerful for a much broader class of problems.

### An optimizing runtime

Finch is meant to handle large sparse programming problems, and has methods of optimizing operations
such as re-ordering iteration orders and matrix multiplications minimizing the use of work and resources.
Other runtimes often to do not optimize sparse problems, and are therefore slower than Finch.

### Extensibility

While many sparse array formats already exist, some computations may require a novel format, as certain problem may have attributes that can be more informative when represented in an uncommon way, not yet available in Finch's codebase. In other sparse array programming suites, this is quite limiting, as a new implementation for every operator must be provided, not only for the format with itself, but also with every other format it interfaces with. Finch, however, requires a couple definitions per type, which the finch library the generalizes to all the common operations, both with the novel data format, and with all existing data formats. This is an asymptotic reduction in the amount of work required to fully integrate and test a novel format.

Finch allows end-users to create their own sparse array data-types, and then automatically optimizes those sparse arrays to interface with all prior and future novel sparse array data structures.

### Multiple evaluation runtimes

Finch does not run purely in Python, or purely in a C context compiled for your operating system.

Finch can:

 - JIT a calculation to execute it much faster than standard python.
 - Generate, compile, and execute sparse programs in C code.
 - Generate and run MLIR, an intermediate code representation, which can take advantage of hardware specifics to optimize problem runtime.
 - Execute the calculation in Python, for debugging and when speed is not a priority.
-->

## Installation

Install `finch-tensor` from PyPI, directly from GitHub, or from a local clone of the repository.

=== "PyPI"

    ```{ .sh, .copy }
    pip install finch-tensor
    ```

=== "GitHub"

    Install the latest development version:

    ```{ .sh, .copy }
    pip install git+https://github.com/finch-tensor/finch-tensor.git
    ```

=== "From source"

    Clone the repository and install it in editable mode:

    ```{ .sh, .copy }
    git clone https://github.com/finch-tensor/finch-tensor.git
    cd finch-tensor
    pip install -e .
    ```

    For a full development setup with Pixi, see the [Contributing Guide](contributing/index.md).

## Quickstart

```pycon
>>> import numpy as np
>>> import scipy.sparse as sps
>>> import finch

# Compile programs with Numba
>>> finch.set_default_scheduler(finch.COMPILE_NUMBA)

# Create a sparse matrix in CSR format
>>> A = finch.asarray(sps.csr_array([[1.0, 0, 0], [0, 2.0, 0], [0, 0, 3.0]]))

# Create a dense input vector
>>> x = finch.asarray(np.array([1.0, 2.0, 3.0]))

# Compute a sparse matrix-vector product
>>> y = A @ x
>>> finch.to_numpy(y)
array([1., 4., 9.])
```

## Sparse and Structured Tensors

`finch-tensor` builds each tensor format from a stack of levels, one per dimension. Dense, sparse list, sparse hash, sparse bytemap, and sparse COO levels compose into formats such as CSR, DCSR, and CSF.

```py
csr = finch.fiber_tensor(finch.dense(finch.sparse_list(finch.element(0.0), finch.intp)))
dcsr = finch.fiber_tensor(
    finch.sparse_list(finch.sparse_list(finch.element(0.0), finch.intp), finch.intp)
)
hashed = finch.fiber_tensor(finch.dense(finch.sparse_hash(finch.element(0.0), finch.intp)))
```

`finch-tensor` also supports structure beyond sparsity, through tensors such as `EyeTensor`, `UpperTriangleTensor`, `LowerTriangleTensor`, `FillTensor`, and `RepeatTensor`.

## Examples

`finch-tensor` defers array operations and compiles them together. A function marked with `finch.fused` runs as one program, so the scheduler can fuse several operations and skip the zeros of every sparse input.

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

## Contributing

We welcome contributions. See the [Contributing Guide](contributing/index.md) for development setup and conventions, and report bugs or request features on the [issue tracker](https://github.com/finch-tensor/finch-tensor/issues).
