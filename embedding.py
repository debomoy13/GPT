import numpy as np


class Embedding:
    def __init__(self, vocab_size, dim):
        self.embeddings = np.random.randn(vocab_size, dim) * 0.02

        # gradients
        self.grad_embeddings = np.zeros_like(self.embeddings)

    def forward(self, inputs):
        self.inputs = np.asarray(inputs, dtype=np.int64)
        return self.embeddings[self.inputs]

    def backward(self, prev_grad):
        self.grad_embeddings.fill(0.0)
        np.add.at(self.grad_embeddings, self.inputs, prev_grad)
        return self.grad_embeddings
        