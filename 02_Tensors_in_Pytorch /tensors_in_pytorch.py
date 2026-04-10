# ============================================================
# 🧠 TENSORS IN PYTORCH
# ============================================================

"""
📌 1. INTRODUCTION TO TENSORS

Definition:
A tensor is a multi-dimensional array used for efficient numerical
computation. It is the core data structure in PyTorch and deep learning.

Think of tensors as a generalization of:
- Scalars → single values
- Vectors → 1D arrays
- Matrices → 2D arrays
- Higher dimensions → complex data structures

------------------------------------------------------------
📌 2. TENSOR DIMENSIONS (RANK)

Tensor rank = number of dimensions (axes)

0D Tensor (Scalar):
- Single value
- Example: loss = 0.25

1D Tensor (Vector):
- List of values
- Example: word embedding vector

2D Tensor (Matrix):
- Rows × Columns
- Example: grayscale image

3D Tensor:
- Height × Width × Channels
- Example: RGB image

4D Tensor:
- Batch × Height × Width × Channels
- Used in training batches

5D Tensor:
- Batch × Frames × Height × Width × Channels
- Example: video data

------------------------------------------------------------
📌 3. REAL-WORLD EXAMPLES

- Scalar (0D) → Loss value
- Vector (1D) → Word embeddings (NLP)
- Matrix (2D) → Grayscale images
- 3D Tensor → Colored images (RGB)
- 4D Tensor → Batch of images
- 5D Tensor → Video sequences

------------------------------------------------------------
📌 4. WHY TENSORS ARE IMPORTANT

1. Efficient Computation:
   - Supports fast operations (matrix multiplication, dot products)

2. Data Representation:
   - Images, text, audio, video → all represented as tensors

3. Hardware Acceleration:
   - Optimized for GPUs/TPUs
   - Parallel computation → significant speedup

------------------------------------------------------------
📌 5. CREATING TENSORS IN PYTORCH

torch.empty(size)
- Allocates memory (uninitialized values)

torch.zeros(size)
- Tensor filled with zeros

torch.ones(size)
- Tensor filled with ones

torch.rand(size)
- Random values (uniform distribution)

torch.randn(size)
- Random values (normal distribution)

torch.tensor(data)
- Create tensor from Python list

Example:
>>> x = torch.tensor([1, 2, 3])

------------------------------------------------------------
📌 6. REPRODUCIBILITY

torch.manual_seed(42)

- Ensures same random values every run
- Important for experiments and debugging

------------------------------------------------------------
📌 7. DATA TYPES (DTYPES)

Common types:
- torch.float32 (default)
- torch.float64
- torch.int32 / int64
- torch.bool

Conversion:
>>> x = x.float()
>>> x = x.int()

------------------------------------------------------------
📌 8. BASIC OPERATIONS

Scalar Operations:
- +, -, *, /

Element-wise Operations:
- add(), sub(), mul(), div()

Reduction Operations:
- sum(), mean(), max(), min()

Matrix Operations:
- torch.matmul()
- dot product
- transpose (x.T)

Comparison:
- x > y, x == y

------------------------------------------------------------
📌 9. IN-PLACE OPERATIONS

- Modify original tensor
- Indicated by "_"

Example:
>>> x.add_(5)

⚠️ Warning:
- Can break gradient computation if used carelessly

------------------------------------------------------------
📌 10. COPYING TENSORS

x_clone = x.clone()

- Creates independent copy
- Prevents shared memory issues

------------------------------------------------------------
📌 11. GPU ACCELERATION

Check GPU:
>>> torch.cuda.is_available()

Move tensor:
>>> device = "cuda" if torch.cuda.is_available() else "cpu"
>>> x = x.to(device)

Benefits:
- Faster computation
- Essential for large models

------------------------------------------------------------
📌 12. RESHAPING & MANIPULATION

Reshape:
>>> x.reshape(new_shape)

Flatten:
>>> x.flatten()

Permute (reorder dimensions):
>>> x.permute(0, 3, 1, 2)

Unsqueeze (add dimension):
>>> x.unsqueeze(dim)

Squeeze (remove dimension):
>>> x.squeeze()

------------------------------------------------------------
📌 13. NUMPY INTEROPERABILITY

Tensor → NumPy:
>>> x.numpy()

NumPy → Tensor:
>>> torch.from_numpy(arr)

⚠️ Shared memory:
- Changing one affects the other

------------------------------------------------------------
📌 14. ADVANCED CONCEPTS (IMPORTANT)

🔹 requires_grad
- Tracks gradients for backpropagation

Example:
>>> x = torch.tensor([1.0], requires_grad=True)

🔹 Computational Graph
- Built dynamically
- Stores operations for gradient calculation

🔹 Backpropagation
>>> loss.backward()

🔹 Gradient Storage
>>> x.grad

------------------------------------------------------------
📌 15. BROADCASTING

- Allows operations on tensors of different shapes

Example:
(3,1) + (1,4) → (3,4)

Rules:
- Dimensions must match or be 1

------------------------------------------------------------
📌 16. MEMORY MANAGEMENT

🔹 Contiguous vs Non-Contiguous
- reshape() may require contiguous memory

🔹 view() vs reshape()
- view() requires contiguous memory
- reshape() is safer

------------------------------------------------------------
📌 17. INDEXING & SLICING

>>> x[0]
>>> x[:, 1]
>>> x[0:2]

Supports:
- Boolean indexing
- Fancy indexing

------------------------------------------------------------
📌 18. PERFORMANCE OPTIMIZATION

🔹 Vectorization
- Avoid Python loops

🔹 Pin Memory (DataLoader)
- Faster CPU → GPU transfer

🔹 Non-blocking transfers
>>> x.to(device, non_blocking=True)

------------------------------------------------------------
📌 19. SPARSE TENSORS

- Efficient storage for large sparse data

Example:
>>> torch.sparse_coo_tensor()

Used in:
- Graph neural networks
- NLP (large vocab)

------------------------------------------------------------
📌 20. MIXED PRECISION (AMP)

- Combines FP16 + FP32
- Faster + less memory

Used via:
>>> torch.cuda.amp

------------------------------------------------------------
📌 21. COMMON PITFALLS

- In-place ops breaking gradients
- Shape mismatches
- Device mismatch (CPU vs GPU)
- Shared memory with NumPy

------------------------------------------------------------
📌 22. SUMMARY

Tensors are:
- Core building blocks of PyTorch
- Used for data representation and computation
- Essential for training deep learning models

Mastering tensors means:
✔ Understanding dimensions
✔ Performing operations efficiently
✔ Using GPU acceleration
✔ Managing memory and gradients

------------------------------------------------------------
"""
