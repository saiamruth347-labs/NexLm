from pathlib import Path

import matplotlib
import torch
from torch import nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def train_linear_model(
    epochs: int = 300,
    learning_rate: float = 0.01,
    plot_path: Path = Path("results/foundation_linear_loss.png"),
) -> tuple[nn.Linear, list[float]]:
    torch.manual_seed(42)
    torch.set_num_threads(4)
    inputs = torch.arange(1.0, 6.0).unsqueeze(1)
    targets = 2 * inputs + 1
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()
    losses = []

    for _ in range(epochs):
        predictions = model(inputs)
        loss = loss_function(predictions, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Mean squared error")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    return model, losses


def main() -> None:
    model, losses = train_linear_model()
    weight = model.weight.item()
    bias = model.bias.item()
    prediction = model(torch.tensor([[10.0]])).item()
    print(f"Learned weight: {weight:.3f} (target 2.0)")
    print(f"Learned bias: {bias:.3f} (target 1.0)")
    print(f"Final loss: {losses[-1]:.6f}")
    print(f"Prediction for x=10: {prediction:.3f} (target 21.0)")
    print("Loss graph saved to results/foundation_linear_loss.png")


if __name__ == "__main__":
    main()
