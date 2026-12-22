import numpy as np

from gpt_embedding import GPTEmbedding
from architechture.transformer import TransformerBlock
from Layer_norm import LayerNorm


class GPT:

    def __init__(
        self,
        vocab_size,
        dim,
        num_heads,
        num_layers,
        max_seq_len
    ):

        # Embedding layer
        self.embedding = GPTEmbedding(
            vocab_size, dim, max_seq_len
        )

        # Transformer blocks
        self.blocks = [
            TransformerBlock(dim, num_heads)
            for _ in range(num_layers)
        ]

        # Final LayerNorm
        self.final_ln = LayerNorm(dim)

        # Language Model Head
        self.lm_head = np.random.randn(
            dim, vocab_size
        ) * 0.02

        self.grad_lm_head = np.zeros_like(self.lm_head)

    # =====================================
    # FORWARD PASS
    # =====================================

    def forward(self, token_ids):

        # 1. Embeddings
        x = self.embedding.forward(token_ids)

        # 2. Transformer blocks
        for block in self.blocks:
            x = block.forward(x)

        # 3. Final LayerNorm
        x = self.final_ln.forward(x)

        self.final_ln_output = x

        # 4. Language Model Head
        logits = x @ self.lm_head

        return logits

    # =====================================
    # BACKWARD PASS
    # =====================================

    def backward(self, grad):

        # 1. LM Head backward
        self.grad_lm_head = (
            self.final_ln_output.T @ grad
        )

        grad = grad @ self.lm_head.T

        # 2. Final LayerNorm backward
        grad = self.final_ln.backward(grad)

        # 3. Transformer blocks backward
        for block in reversed(self.blocks):

            grad = block.backward(grad)

        # 4. Embedding backward
        self.embedding.backward(grad)

        return None

    # =====================================
    # COLLECT PARAMETERS
    # =====================================

    def parameters(self):

        params = {}

        # Embedding parameters
        params["token_embedding"] = (
            self.embedding.token_embedding.embeddings
        )

        params["position_embedding"] = (
            self.embedding.position_embedding.embeddings
        )

        # Transformer block parameters
        for i, block in enumerate(self.blocks):

            prefix = f"block_{i}"

            # LayerNorm 1
            params[f"{prefix}_ln1_gamma"] = block.ln1.gamma
            params[f"{prefix}_ln1_beta"] = block.ln1.beta

            # LayerNorm 2
            params[f"{prefix}_ln2_gamma"] = block.ln2.gamma
            params[f"{prefix}_ln2_beta"] = block.ln2.beta

            # Attention
            params[f"{prefix}_Wq"] = block.mha.Wq
            params[f"{prefix}_Wk"] = block.mha.Wk
            params[f"{prefix}_Wv"] = block.mha.Wv
            params[f"{prefix}_Wo"] = block.mha.Wo

            # FeedForward
            params[f"{prefix}_W1"] = block.ffn.W1
            params[f"{prefix}_b1"] = block.ffn.b1
            params[f"{prefix}_W2"] = block.ffn.W2
            params[f"{prefix}_b2"] = block.ffn.b2

        # Final LayerNorm
        params["final_ln_gamma"] = self.final_ln.gamma
        params["final_ln_beta"] = self.final_ln.beta

        # Language Model Head
        params["lm_head"] = self.lm_head

        return params

    # =====================================
    # COLLECT GRADIENTS
    # =====================================

    def gradients(self):

        grads = {}

        # Embedding gradients
        grads["token_embedding"] = (
            self.embedding.token_embedding.grad_embeddings
        )

        grads["position_embedding"] = (
            self.embedding.position_embedding.grad_embeddings
        )

        # Transformer block gradients
        for i, block in enumerate(self.blocks):

            prefix = f"block_{i}"

            # LayerNorm 1
            grads[f"{prefix}_ln1_gamma"] = block.ln1.grad_gamma
            grads[f"{prefix}_ln1_beta"] = block.ln1.grad_beta

            # LayerNorm 2
            grads[f"{prefix}_ln2_gamma"] = block.ln2.grad_gamma
            grads[f"{prefix}_ln2_beta"] = block.ln2.grad_beta

            # Attention
            grads[f"{prefix}_Wq"] = block.mha.grad_Wq
            grads[f"{prefix}_Wk"] = block.mha.grad_Wk
            grads[f"{prefix}_Wv"] = block.mha.grad_Wv
            grads[f"{prefix}_Wo"] = block.mha.grad_Wo

            # FeedForward
            grads[f"{prefix}_W1"] = block.ffn.grad_W1
            grads[f"{prefix}_b1"] = block.ffn.grad_b1
            grads[f"{prefix}_W2"] = block.ffn.grad_W2
            grads[f"{prefix}_b2"] = block.ffn.grad_b2

        # Final LayerNorm
        grads["final_ln_gamma"] = self.final_ln.grad_gamma
        grads["final_ln_beta"] = self.final_ln.grad_beta

        # Language Model Head
        grads["lm_head"] = self.grad_lm_head

        return grads