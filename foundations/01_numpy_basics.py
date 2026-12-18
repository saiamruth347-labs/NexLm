import numpy as np


def main() -> None:
    scalar = np.array(5)
    vector = np.array([1, 2, 3])
    matrix = np.array([[1, 2], [3, 4]])
    print("Scalar:", scalar, "shape:", scalar.shape)
    print("Vector:", vector, "shape:", vector.shape)
    print("Matrix:\n", matrix, "shape:", matrix.shape)
    print("Matrix-vector product:", matrix @ vector[:2])


if __name__ == "__main__":
    main()
