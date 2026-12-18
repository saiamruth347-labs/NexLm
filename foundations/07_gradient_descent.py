import torch


def main() -> None:
    weight = torch.tensor(0.0)
    learning_rate = 0.1
    for step in range(20):
        weight.requires_grad_()
        loss = (weight - 2.0) ** 2
        loss.backward()
        with torch.no_grad():
            weight -= learning_rate * weight.grad
        weight = weight.detach()
        if step in (0, 4, 9, 19):
            print(f"Step {step + 1:>2}: weight={weight.item():.4f}, loss={loss.item():.6f}")


if __name__ == "__main__":
    main()
