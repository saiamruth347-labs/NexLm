import torch
from torch import nn


def main() -> None:
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(1, 4), nn.Tanh(), nn.Linear(4, 1))
    inputs = torch.tensor([[1.0], [2.0], [3.0]])
    targets = 2 * inputs + 1
    loss = nn.functional.mse_loss(model(inputs), targets)
    loss.backward()

    print(f"Loss before update: {loss.item():.4f}")
    for name, parameter in model.named_parameters():
        print(f"{name} gradient shape: {tuple(parameter.grad.shape)}")


if __name__ == "__main__":
    main()
