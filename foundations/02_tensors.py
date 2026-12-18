import torch


def main() -> None:
    torch.set_num_threads(4)
    values = {
        "Scalar": torch.tensor(5),
        "Vector": torch.tensor([1, 2, 3]),
        "Matrix": torch.tensor([[1, 2], [3, 4]]),
        "3D tensor": torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]),
    }
    for label, tensor in values.items():
        print(f"{label}: shape={tuple(tensor.shape)}, dimensions={tensor.ndim}")
    print("Matrix product:\n", values["Matrix"] @ values["Matrix"])


if __name__ == "__main__":
    main()
