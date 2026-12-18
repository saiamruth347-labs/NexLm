import torch
import torch.nn.functional as functional


def main() -> None:
    values = torch.tensor([-2.0, 0.0, 2.0])
    print("Input:   ", values.tolist())
    print("ReLU:    ", functional.relu(values).tolist())
    print("Sigmoid: ", torch.sigmoid(values).tolist())
    print("Softmax: ", torch.softmax(values, dim=0).tolist())


if __name__ == "__main__":
    main()
