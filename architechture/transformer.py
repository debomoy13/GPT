from MHA import MultiHeadAttention #importing each file lego block 
from Layer_norm import LayerNorm #same as above
from feed_forward import FeedForward #same as above


class TransformerBlock:
    def __init__(self, dim, num_heads):
        self.ln1 = LayerNorm(dim) #normalized layer with specified dimensions
        self.ln2 = LayerNorm(dim) #normalized layer 2 with specified dimensions
        self.mha = MultiHeadAttention(dim, num_heads) #multi head attention layer 
        self.ffn = FeedForward(dim) # feed forward layer

    def forward(self, x):

        # First sub-layer: Multi-Head Attention
        normalized_x = self.ln1.forward(x) #first normalized layer dimensions let (6,128)
        attention_output = self.mha.forward(normalized_x) #attention layer dim(6,128)
        x = x + attention_output #residual connection dim(6,128)

        # Second sub-layer: Feed Forward Network
        normalized_x = self.ln2.forward(x) #2nd normalized  layer dim(6,128)
        ffn_output = self.ffn.forward(normalized_x) #feed forward layer dim(6,128)
        x = x + ffn_output #residual connection

        return x
    
    def backward(self, grad):
        d_ffn = self.ffn.backward(grad)
        d_ln2 = self.ln2.backward(d_ffn)
        grad = grad + d_ln2
        d_mha = self.mha.backward(grad)
        d_ln1 = self.ln1.backward(d_mha)
        grad = grad + d_ln1

        return grad