import numpy as np

class FeedForward:

    def __init__(self, dim):

        hidden_dim = 4 * dim

        self.W1 = np.random.randn(dim, hidden_dim) * 0.02
        self.b1 = np.zeros(hidden_dim)

        self.W2 = np.random.randn(hidden_dim, dim) * 0.02
        self.b2 = np.zeros(dim)

    def gelu(self, x):

        return 0.5 * x * (1 + np.tanh(
            np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)
        ))

    def forward(self, x):

        hidden = x @ self.W1 + self.b1

        activated = self.gelu(hidden)

        output = activated @ self.W2 + self.b2

        return output