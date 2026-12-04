import numpy as np
class Embedding:
    def __init__(self,vocab_size,dim):
        self.embeddings=np.random.randn(vocab_size,dim)*0.02
        
        #gradients
        self.gradients=np.zeros(self.embeddings.shape)
    def forward(self,inputs):
        self.inputs=inputs
        return self.embeddings[inputs]
    def backward(self,prev_grad):
        grad_embeddings=np.zeros(self.embeddings.shape)
        np.add.at(grad_embeddings,self.inputs,prev_grad)

        self.gradients+=grad_embeddings
        return grad_embeddings
        