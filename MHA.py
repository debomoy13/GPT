import numpy as np


class MultiHeadAttention:

    def __init__(self, dim, num_heads):
        assert dim % num_heads == 0

        self.dim = dim #initialising dimensions
        self.num_heads = num_heads #no of heads we r gonna split into
        self.head_dim = dim // num_heads

        # Projection weights
        self.Wq = np.random.randn(dim, dim) * 0.02 #initialising matrix random for specified dimensions
        self.Wk = np.random.randn(dim, dim) * 0.02 #initialising matrix random for specified dimensions
        self.Wv = np.random.randn(dim, dim) * 0.02 #initialising matrix random for specified dimensions

        # Output projection
        self.Wo = np.random.randn(dim, dim) * 0.02 #initialising matrix random for specified dimensions

        # Gradients
        self.grad_Wq = np.zeros_like(self.Wq)
        self.grad_Wk = np.zeros_like(self.Wk)
        self.grad_Wv = np.zeros_like(self.Wv)
        self.grad_Wo = np.zeros_like(self.Wo)

    def softmax_backward(self, d_probs, probs):
        dot = np.sum(d_probs * probs, axis=-1, keepdims=True)
        return probs * (d_probs - dot)

    def forward(self, x):
        self.x = x
        seq_len = x.shape[0] #counting the no of rows of the resulting matrix in embedding file.py

        # 1. Generate Q, K, V
        Q = x @ self.Wq
        K = x @ self.Wk
        V = x @ self.Wv

        # 2. Split into multiple heads
        self.Q_heads = Q.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
        self.K_heads = K.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
        self.V_heads = V.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)

        # 3. Attention scores
        scores = self.Q_heads @ self.K_heads.transpose(0, 2, 1)

        scores /= np.sqrt(self.head_dim)

        # 4. Causal mask
        self.mask = np.triu(
            np.ones((seq_len, seq_len)), k=1
        ).astype(bool)

        scores[:, self.mask] = -np.inf

        # 5. Softmax
        exp_scores = np.exp(
            scores - np.max(scores, axis=-1, keepdims=True)
        )

        self.attention_weights = exp_scores / np.sum(
            exp_scores, axis=-1, keepdims=True
        )

        # 6. Weighted sum of values
        context = self.attention_weights @ self.V_heads

        # 7. Concatenate heads
        self.concatenated = context.transpose(1, 0, 2).reshape(
            seq_len, self.dim
        )

        # 8. Final projection
        output = self.concatenated @ self.Wo

        return output
    def backward(self, grad):

        seq_len = self.x.shape[0]

        # 1. Output projection backward
        self.grad_Wo = self.concatenated.T @ grad

        d_concatenated = grad @ self.Wo.T

        # 2. Split concatenated gradient into heads
        d_context = (
            d_concatenated
            .reshape(seq_len, self.num_heads, self.head_dim)
            .transpose(1, 0, 2)
        )

        # 3. Context = Attention_weights @ V
        d_attention_weights = (
            d_context @ self.V_heads.transpose(0, 2, 1)
        )

        d_V_heads = (
            self.attention_weights.transpose(0, 2, 1)
            @ d_context
        )

        # 4. Softmax backward
        d_masked_scores = self.softmax_backward(
            d_attention_weights,
            self.attention_weights
        )

        # Masked positions cannot receive gradients
        d_scores = np.where(
            self.mask,
            0.0,
            d_masked_scores
        )

        # 5. Scaled dot-product backward
        scale = np.sqrt(self.head_dim)

        d_Q_heads = (
            d_scores @ self.K_heads
        ) / scale

        d_K_heads = (
            d_scores.transpose(0, 2, 1) @ self.Q_heads
        ) / scale

        # 6. Merge head gradients
        d_Q = (
            d_Q_heads.transpose(1, 0, 2)
            .reshape(seq_len, self.dim)
        )

        d_K = (
            d_K_heads.transpose(1, 0, 2)
            .reshape(seq_len, self.dim)
        )

        d_V = (
            d_V_heads.transpose(1, 0, 2)
            .reshape(seq_len, self.dim)
        )

        # 7. Q, K, V linear projections backward
        self.grad_Wq = self.x.T @ d_Q
        self.grad_Wk = self.x.T @ d_K
        self.grad_Wv = self.x.T @ d_V

        dx_q = d_Q @ self.Wq.T
        dx_k = d_K @ self.Wk.T
        dx_v = d_V @ self.Wv.T

        # All three projections originate from x
        dx = dx_q + dx_k + dx_v

        return dx