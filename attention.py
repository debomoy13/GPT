import numpy as np
import embedding
class AttentionLayer:
    def __init__(self,dim):
        self.W_q=np.random.randn(dim,dim)*0.01
        self.W_k=np.random.randn(dim,dim)*0.01
        self.W_v=np.random.randn(dim,dim)*0.01

    def forward(self,x):
        Q=x@self.W_q
        K=x@self.W_k
        V=x@self.W_v
        # calculating scores
        scores=Q@K.T

        # scaled scores of self attention 
        scaled_scores=scores/np.sqrt(K.shape[-1])

        #apllying softmax
        
        exp_scores = np.exp(
        scaled_scores - np.max(scaled_scores, axis=-1, keepdims=True)
        )

        softmaxed_scores = exp_scores/ np.sum(
        exp_scores, axis=-1, keepdims=True
        )
