from positional_embedding import PositionalEmbedding
from embedding import Embedding
class GPTEmbedding:
    def __init__(self, vocab_size, dim, max_seq_len):
        self.token_embedding = Embedding(vocab_size, dim)
        self.position_embedding = PositionalEmbedding(max_seq_len, dim)

    def forward(self, token_ids):
        token_vectors = self.token_embedding.forward(token_ids)

        position_vectors = self.position_embedding.forward(
            len(token_ids)
        )

        return token_vectors + position_vectors
    def backward(self, grad):

        self.token_embedding.backward(grad)

        self.position_embedding.backward(grad)

        return None