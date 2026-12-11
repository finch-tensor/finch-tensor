# Tensor Formats


As sparse arrays arise from various analogues and open problems, the most efficient way to represent a sparse array varies to a great extent.

## Constructing Tensors

A `finch-tensor` format is a stack of levels wrapped in `finch.fiber_tensor`. The format describes how a tensor is stored, and `construct` creates an empty tensor of a given shape in that format.

```pycon
>>> import finch

>>> csr = finch.fiber_tensor(finch.dense(finch.sparse_list(finch.element(0.0), finch.intp)))
>>> print(csr)
FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=0.0))))

>>> A = csr.construct((4, 3))
>>> finch.to_scipy(A).toarray()
array([[0., 0., 0.],
       [0., 0., 0.],
       [0., 0., 0.],
       [0., 0., 0.]])
```

To load existing data, pass a [SciPy CSR matrix](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_array.html) to `finch.asarray`. The result has the same level structure as the `csr` format in the first example.

```pycon
>>> import scipy.sparse as sps

>>> B = finch.asarray(sps.csr_array([[0, 0, 4.4], [1.1, 0, 0], [2.2, 0, 5.5], [3.3, 0, 0]]))
>>> print(B.ftype)
FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=0.0))))
>>> finch.to_scipy(B).toarray()
array([[0. , 0. , 4.4],
       [1.1, 0. , 0. ],
       [2.2, 0. , 5.5],
       [3.3, 0. , 0. ]])
```

## Constructors

### Format constructors

Format constructors describe how a tensor is stored. Each one returns a format, not a tensor.

| Constructor | Builds |
| :--- | :--- |
| `finch.fiber_tensor` | A tensor format from a stack of levels |
| [`finch.element`](#finch.element) | The leaf level, which holds the values and the fill value |
| [`finch.dense`](#finch.dense) | A level that stores every slice |
| [`finch.sparse_list`](#finch.sparse_list) | A level that stores a sorted list of non-fill indices |
| [`finch.sparse_hash`](#finch.sparse_hash) | A level that stores non-fill indices in a hash table |
| [`finch.sparse_bytemap`](#finch.sparse_bytemap) | A level that marks stored indices in a table with one entry per index |
| [`finch.sparse_coo`](#finch.sparse_coo) | A level that stores the coordinates of `coo_ndim` dimensions at once |

Each level entry under [Level Types](#level-types) shows the constructor's signature, arguments, an example, and its source code.

### Creating tensors from a format

- `fmt.construct(shape, fill_value=None)` creates an empty tensor in the format `fmt`.
- `finch.asarray(obj)` converts existing data. A [NumPy](https://numpy.org/) array becomes a dense array, a SciPy `csr_array` becomes the CSR format `dense(sparse_list(element))`, and a SciPy COO array becomes a `sparse_coo` format.

`finch.asarray` does not yet accept a sparse format through `format=fmt`.

### Other creation functions

`finch-tensor` also provides the [Array API creation functions](https://data-apis.org/array-api/latest/API_specification/creation_functions.html) `zeros`, `ones`, `full`, `empty`, their `_like` variants, `eye`, `arange`, `linspace`, and `meshgrid`, which return dense arrays. `from_binsparse` reads tensors stored in the [binsparse](https://github.com/GraphBLAS/binsparse-specification) format. For structured tensors, `finch-tensor` exports `EyeTensor`, `UpperTriangleTensor`, `LowerTriangleTensor`, `FillTensor`, `RepeatTensor`, and `IndexTensor`.

## Levels

Each level stores one dimension of the tensor, and levels nest to form a tree. The outermost level stores the first index. Every slice it holds is stored by the next level, and the innermost `element` level holds the values themselves. All slices at one level share that level's format.

In the `csr` format from [Constructing Tensors](#constructing-tensors), the outer `dense` level stores every row, each row is a `sparse_list` that keeps only its nonzero columns, and the `element` level stores the values with a fill value of `0.0`. The [CSR diagram](#compressed-sparse-row-csr) below shows this layout for a 4 × 5 matrix.

Levels are ordered from the first index to the last. `dense(sparse_list(...))` is therefore CSR in `finch-tensor`, while the same stack in [Finch.jl](https://github.com/finch-tensor/Finch.jl) is CSC, because Finch.jl orders levels from the last index to the first.

<figure markdown="span">
  ![A matrix stored as a dense level over a sparse level over an element level, with fibers and positions labelled](../images/levels-fibers-matrix.png)
  <figcaption>A matrix stored as a dense level over a sparse level over an element level. Each fiber is one slice of a level, and positions link a stored slice to its fiber in the level below. This diagram follows Finch.jl's order, so the outer level indexes columns (<code>j</code>). The same stack in <code>finch-tensor</code> indexes rows first. Diagram from <a href="https://github.com/finch-tensor/Finch.jl">Finch.jl</a> (MIT License).</figcaption>
</figure>

<figure markdown="span">
  ![A three-dimensional tensor stored as two sparse levels over a dense level and an element level](../images/levels-fibers-tensor.png)
  <figcaption>A three-dimensional tensor stored as two sparse levels over a dense level and an element level. Diagram from <a href="https://github.com/finch-tensor/Finch.jl">Finch.jl</a> (MIT License).</figcaption>
</figure>

## Examples of Popular Formats

Each level stack in the table is passed to `finch.fiber_tensor`. The `finch.` prefix is omitted, and `intp` is the index type.

| Format | Levels |
| :--- | :--- |
| Sparse vector | `sparse_list(element(0.0), intp)` |
| Dense matrix | `dense(dense(element(0.0)))` |
| CSR matrix | `dense(sparse_list(element(0.0), intp))` |
| DCSR (hypersparse) matrix | `sparse_list(sparse_list(element(0.0), intp), intp)` |
| CSF 3-tensor | `dense(sparse_list(sparse_list(element(0.0), intp), intp))` |
| Rows stored as hash tables | `dense(sparse_hash(element(0.0), intp))` |
| Rows stored as byte maps | `dense(sparse_bytemap(element(0.0), intp))` |
| COO matrix | `sparse_coo(element(0.0), 2, intp)` |

`finch-tensor` can construct COO tensors but cannot yet compute with them.

## Level Types

::: finch.element
    options:
      show_root_heading: true
      show_root_full_path: false
      heading_level: 3

The leaf level of every format. It stores the values of the tensor. Its first argument is the fill value, the value that sparse levels leave out, such as `0.0`.

::: finch.dense
    options:
      show_root_heading: true
      show_root_full_path: false
      heading_level: 3

#### Dense Element Storage

Every index in a dense element array is mapped to a corresponding value in memory, with zeros (sparsity fill) expressed literally in the array. Numpy arrays are examples of dense element storage. This format expresses excellent reads and writes, but wastes memory bandwidth and can lead to excess calculations when the sparsity of a matrix is high.

::: finch.sparse_list
    options:
      show_root_heading: true
      show_root_full_path: false
      heading_level: 3

#### Compressed Sparse Row (CSR)

Compressed Sparse Row (CSR) format can often reduce the space required to store sparse formats, due to lack of duplication in coordinates, and can also accelerate reads due to better memory access patterns. CSR format is composed of three arrays. The first array is the value array, which stores the non-fill (more loosely, the non-zero) entries of the array in a flat, dense form. The second array is the column indices array, when converting a dense array to CSR, the column indices array records the column of every value in the dense array. The third array is the row ptr array, but essentially, it represents an array so that `ptr[r]..ptr[r+1]` slices into the column indices array. The difference between `ptr[r+1]` and `ptr[r]` computes how many non-zero values there are in that row, meanwhile, `col_indices[ptr[r]..ptr[r+1]]` represents the columns of entries in that row. This structure expresses the behavior of having each row map to a list of tuples of column and value, but it is important to note that in memory, the CSR format is storing it as provided above, not as tuples directly, as it would be less efficient.


Below is a visualization of a 4 X 5 sparse matrix in CSR format, with the second row highlighted to show how the pattern in arrays.

![CSR Visualization](../images/csr.svg)

CSR can be directly indexed for each row, but cannot be directly indexed for each column. For row r, the lower bound on that row's data is `rl = row_ptr[r]` and the upper bound is `rh = row_ptr[r+1]`. The column indices are stored in `col_indicies[rl..rh]` and the values in that column are `values[rl..rh]`. The first value can be found at (`r`, `col_indicies[rl..rh][0]`, `values[rl..rh][0]`), the second in the row is stored at (`r`, `col_indicies[rl..rh][1]`, `values[rl..rh][1]`). Note that because CSR is a truly sparse array, the concept of a "second" value might not be index 1 in the matrix, so it must be looked up in the `col_indices[rl..rh]` array instead.

Note that CSR, as provided in the examples, can be more memory efficient than COO, and almost always will be when each row in the matrix has at least one value. Regardless of it's memory efficiency, CSR is a much more efficient for reads when compared to COO, and therefore is often a good choice for performing sparse array operations.

Note that CSR also has an sister format named CSC (compressed sparse column), which essentially just flips whether the top level array refers to rows or refers to columns. This is useful for certain operations, but most likely, CSR will be seen much more frequently.

::: finch.sparse_hash
    options:
      show_root_heading: true
      show_root_full_path: false
      heading_level: 3

#### Sparse Hash Level


A sparse hash level creates a hashmap that maps indexes to values in an array. Because of it's lookup characteristics and storage mechanism, it can perform COO on certain workloads, particularly write heavy work loads, such as matrix multiplication outputs. It can sometimes be more efficient to first compute a result and store it in a sparse hash level, and then later transform that sparse hash level to another format such as CSR.

Sparse hash levels can be suitable for write-heavy workload, but the sparsity and disjoint memory can make them significantly slower than denser memory layouts for many sparse array operations.

::: finch.sparse_bytemap
    options:
      show_root_heading: true
      show_root_full_path: false
      heading_level: 3

::: finch.sparse_coo
    options:
      show_root_heading: true
      show_root_full_path: false
      heading_level: 3

#### Sparse Coordinate Format (COO)

Sparse Coordinate format (COO) is perhaps the next most intuitive format in python. It can store arbitrarily many dimensions extremely intuitively. To construct one in let's say, two dimensions. This construction would require two arrays for the indexes and one array for the values.

To write a sparse coo into a dense format, the procedure is simple, given a rows, columns, and values array.

```py
for i in range(len(values)):
  dense[row[i], col[i]] = value[i]
```

Generalizations to higher domains follow naturally. For the more functional programming minded, COO storage could be constructed by first creating a list of tuples of `(row, col, value)`. Call this list `L`. From here the COO format can be implemented in python via:

```py
row, col, value = unzip(*L)
```

As COO must store the row and column values for each non-zero (non-fill) entry, it becomes more memory efficient when the array is less than 1/3 dense. However, this is not where efficiency gains begin, because memory access patterns compared to dense arrays are subpar. Some gains can be achieved by sorting the array, which helps slightly with reads, but does not help with writes to the array.


![COO Diagram](../images/coo.svg)

Note that the actual finch definition of COO is more general, and does not have row and column fields, as finch's COO implementation is not limited to only matrices.
