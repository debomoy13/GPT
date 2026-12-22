import numpy as np


class FeedForward:

    def __init__(self, dim):
        hidden_dim = 4 * dim

        self.W1 = np.random.randn(dim, hidden_dim) * 0.02
        self.b1 = np.zeros(hidden_dim)

        self.W2 = np.random.randn(hidden_dim, dim) * 0.02
        self.b2 = np.zeros(dim)

        self.grad_W1 = np.zeros_like(self.W1)
        self.grad_b1 = np.zeros_like(self.b1)
        self.grad_W2 = np.zeros_like(self.W2)
        self.grad_b2 = np.zeros_like(self.b2)

    def gelu(self, x):
        return 0.5 * x * (1.0 + np.tanh(
            np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)
        ))

    def gelu_backward(self, x):
        k = np.sqrt(2.0 / np.pi)
        u = k * (x + 0.044715 * x**3)
        tanh_u = np.tanh(u)
        sech2_u = 1.0 - tanh_u**2
        du_dx = k * (1.0 + 3.0 * 0.044715 * x**2)
        return 0.5 * (1.0 + tanh_u) + 0.5 * x * sech2_u * du_dx

    def forward(self, x):
        self.x = x

        self.hidden = x @ self.W1 + self.b1

        self.activated = self.gelu(self.hidden)

        output = self.activated @ self.W2 + self.b2

        return output

    def backward(self, grad):
        # Second linear layer
        self.grad_W2 = self.activated.T @ grad
        self.grad_b2 = np.sum(grad, axis=0)
        d_activated = grad @ self.W2.T
        # GELU backward
        d_hidden = (
            d_activated * self.gelu_backward(self.hidden)
        )
        # First linear layer
        self.grad_W1 = self.x.T @ d_hidden
        self.grad_b1 = np.sum(d_hidden, axis=0)
        dx = d_hidden @ self.W1.T
        return dx