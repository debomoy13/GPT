import numpy as np
class LayerNorm:

    def __init__(self, dim, eps=1e-5):

        self.eps = eps

        self.gamma = np.ones(dim)
        self.beta = np.zeros(dim)

    def forward(self, x):

        mean = np.mean(x, axis=-1, keepdims=True)

        variance = np.var(x, axis=-1, keepdims=True)

        normalized = (x - mean) / np.sqrt(variance + self.eps)

        output = self.gamma * normalized + self.beta

        return output