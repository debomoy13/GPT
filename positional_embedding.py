import numpy as np


class PositionalEmbedding:

    def __init__(self, max_seq_len, dim):
        self.embeddings = np.random.randn(
            max_seq_len, dim
        ) * 0.02
        self.grad_embeddings = np.zeros_like(self.embeddings)

    def forward(self, seq_len):
        if seq_len > self.embeddings.shape[0]:
            raise ValueError(
                f"seq_len ({seq_len}) exceeds max_seq_len ({self.embeddings.shape[0]})"
            )
        self.seq_len = seq_len
        return self.embeddings[:seq_len]

    def backward(self, grad):
        self.grad_embeddings.fill(0.0)
        self.grad_embeddings[:self.seq_len] = grad
        return None