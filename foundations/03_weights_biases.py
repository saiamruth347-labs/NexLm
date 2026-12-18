import torch


def main() -> None:
    inputs = torch.tensor([1.0, 2.0])
    weights = torch.tensor([0.5, -0.25])
    bias = torch.tensor(1.0)
    prediction = torch.dot(inputs, weights) + bias
    print("Weighted sum + bias:", prediction.item())
    print("Formula: y = x1*w1 + x2*w2 + b")


if __name__ == "__main__":
    main()
