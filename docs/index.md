![finch-tensor logo](images/logo.png){ width="120" }

# finch-tensor

**Sparse and structured array programming for Python.**

`finch-tensor` is a compiler for sparse and structured array programs in Python. It implements the [Array API standard](https://data-apis.org/array-api/latest/), so programs use familiar functions such as `matmul`, `sum`, and `einsum`.

Rather than providing a fixed kernel for each operation and format, `finch-tensor` generates kernels specialized to how every input is stored. These kernels fuse operations and iterate only over stored entries.

Each stage is extensible: a format is a stack of storage levels, users can swap schedulers to change how `finch-tensor` optimizes programs, and `finch-tensor` can compile the same program for [Numba](https://numba.pydata.org/), [MLIR](https://mlir.llvm.org/), C, or [Julia](https://julialang.org/).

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

    For a full development setup with [Pixi](https://pixi.sh/), see the [Contributing Guide](contributing/index.md).

## Example

```python
import scipy.sparse as sps
import finch

finch.set_default_scheduler(finch.COMPILE_NUMBA)

# Load a sparse matrix from SciPy and multiply it by a dense vector
A = finch.asarray(sps.csr_array([[1.0, 0, 0], [0, 2.0, 0], [0, 0, 3.0]]))
x = finch.asarray([1.0, 2.0, 3.0])
finch.to_numpy(finch.matmul(A, x))  # array([1., 4., 9.])
```

## Contents

<div class="grid cards" markdown>

-   :lucide-lightbulb:{ .lg .middle } __[Why finch-tensor](why-finch-tensor.md)__
-   :lucide-library:{ .lg .middle } __[User Documentation](documentation/index.md)__
-   :lucide-book-open:{ .lg .middle } __[finch-tensor API](autoapi/finch/index.md)__
-   :lucide-git-pull-request:{ .lg .middle } __[Contributing](contributing/index.md)__

</div>

!!! warning "Under construction"
    `finch-tensor` remains under active development. Please use
    [Finch.jl](https://github.com/finch-tensor/Finch.jl) for benchmarking.
