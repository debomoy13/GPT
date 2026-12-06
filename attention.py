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

        # casual masking 

        mask=np.triu( #extracting the upper triangle from a matrix divided into 2 parts by the diagonal
            np.ones(scaled_scores.shape),k=1).astype=(bool) # extracting from one diagonal above and replaced with 1 where 0 is false and 1 is true
        scaled_scores[mask]=-np.inf # when the element in s true then replace the element by - infinity , making the softmax(-infinty)=0

        softmaxed_scores = exp_scores/ np.sum(
        exp_scores, axis=-1, keepdims=True
        )

        #weighted sum of values
        output=softmaxed_scores@V
        output=x+output #residual layer 

        return output
