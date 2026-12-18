import torch
import torch.nn.functional as functional


def main() -> None:
    prediction = torch.tensor([2.5, 0.0, 2.0])
    target = torch.tensor([3.0, -0.5, 2.0])
    print("Mean squared error:", functional.mse_loss(prediction, target).item())

    logits = torch.tensor([[2.0, 0.5, -1.0]])
    class_index = torch.tensor([0])
    print(
        "Cross-entropy:",
        functional.cross_entropy(logits, class_index).item(),
    )


if __name__ == "__main__":
    main()
