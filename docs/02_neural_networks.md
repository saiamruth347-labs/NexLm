# Lesson 2: Parameters and learning

A simple neuron computes a weighted sum:

`y = w1*x1 + w2*x2 + ... + b`

Weights and biases are **parameters**: training adjusts them from examples.
Learning rate, batch size, context length, layer count, and attention-head count
are **hyperparameters**: we configure them before a training run. Temperature
is different again; it is an inference setting that changes token sampling.

For the example `y = 2x + 1`, mean squared error is
`MSE = average((prediction - target)^2)`. Gradient descent updates a parameter
using `parameter = parameter - learning_rate * gradient`. Backpropagation
computes the gradients of the loss through the network.

Run `foundations/03_weights_biases.py` through `08_backpropagation.py` to see
these operations. `foundations/05_neural_network.py` learns `y = 2x + 1` and
saves its measured loss curve to `results/foundation_linear_loss.png`.

**Analogy:** parameters are adjustable knobs; the loss is the score showing
how far the current settings are from the examples.

**Practice:** change the training epochs in `05_neural_network.py`, then compare
the learned weight, bias, and loss.
