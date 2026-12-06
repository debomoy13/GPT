import numpy as np

class MultiHeadAttention:

    def __init__(self, dim, num_heads):

        assert dim % num_heads == 0

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # Projection weights
        self.Wq = np.random.randn(dim, dim) * 0.02
        self.Wk = np.random.randn(dim, dim) * 0.02
        self.Wv = np.random.randn(dim, dim) * 0.02

        # Output projection
        self.Wo = np.random.randn(dim, dim) * 0.02

    def forward(self, x):

        seq_len = x.shape[0]

        # 1. Generate Q, K, V
        Q = x @ self.Wq
        K = x @ self.Wk
        V = x @ self.Wv

        # 2. Split into multiple heads
        Q = Q.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
        K = K.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
        V = V.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)

        # 3. Attention scores
        scores = Q @ K.transpose(0, 2, 1)

        scores /= np.sqrt(self.head_dim)

        # 4. Causal mask
        mask = np.triu(
            np.ones((seq_len, seq_len)), k=1
        ).astype(bool)

        scores[:, mask] = -np.inf

        # 5. Softmax
        exp_scores = np.exp(
            scores - np.max(scores, axis=-1, keepdims=True)
        )

        attention = exp_scores / np.sum(
            exp_scores, axis=-1, keepdims=True
        )

        # 6. Weighted sum of values
        output = attention @ V

        # 7. Concatenate heads
        output = output.transpose(1, 0, 2).reshape(
            seq_len, self.dim
        )

        # 8. Final projection
        output = output @ self.Wo

        return output