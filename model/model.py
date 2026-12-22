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

        # 1. Token + Positional Embeddings
        self.embedding = GPTEmbedding(
            vocab_size,
            dim,
            max_seq_len
        )

        # 2. Stack Transformer Blocks
        self.blocks = [
            TransformerBlock(dim, num_heads)
            for _ in range(num_layers)
        ]

        # 3. Final Layer Normalization
        self.final_ln = LayerNorm(dim)

        # 4. Language Model Head
        self.lm_head = np.random.randn(
            dim, vocab_size
        ) * 0.02

    def forward(self, token_ids):

        # Embeddings
        x = self.embedding.forward(token_ids)

        # Transformer Blocks
        for block in self.blocks:
            x = block.forward(x)

        # Final LayerNorm
        x = self.final_ln.forward(x)

        # Generate vocabulary logits
        logits = x @ self.lm_head

        return logits