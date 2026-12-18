# Lesson 1: LLM foundations and tensors

Language models operate on numbers. A scalar is one value, a vector is an
ordered list, a matrix has rows and columns, and a tensor generalizes this idea
to any number of dimensions. A vector is a rank-1 tensor and a matrix is rank 2.

Shapes tell us how data is arranged. For example, a batch of 2 sequences, each
with 3 tokens represented by 4 values, has shape `(2, 3, 4)`.

The program `foundations/01_numpy_basics.py` demonstrates arrays and matrix
multiplication; `foundations/02_tensors.py` prints the equivalent PyTorch tensor
shapes. Run them with:

```powershell
.\venv\Scripts\python.exe foundations/01_numpy_basics.py
.\venv\Scripts\python.exe foundations/02_tensors.py
```

**Analogy:** a tensor is a labeled box of numbers; its shape describes the
number of shelves, rows, and columns in that box.

**Practice:** create a `(2, 3, 4)` tensor and print its shape and number of
dimensions.
