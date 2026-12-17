import numpy as np

class PositionalEmbedding:

    def __init__(self, max_seq_len, dim):

        self.embeddings = np.random.randn(
            max_seq_len, dim
        ) * 0.02

    def forward(self, seq_len):

        return self.embeddings[:seq_len]