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

    def backward(self, grad):

        # 1. Gradient w.r.t gamma
        self.grad_gamma = np.sum(
            grad * self.normalized,
            axis=0
        )

        # 2. Gradient w.r.t beta
        self.grad_beta = np.sum(
            grad,
            axis=0
        )

        # 3. Gradient w.r.t normalized input
        d_normalized = grad * self.gamma

        # 4. Gradient w.r.t input
        N = self.x.shape[-1]

        dx = (1.0 / N) * (1.0 / self.std) * (
            N * d_normalized
            - np.sum(
                d_normalized, axis=-1, keepdims=True
            )
            - self.normalized * np.sum(
                d_normalized * self.normalized,
                axis=-1, keepdims=True
            )
        )

        return dx        