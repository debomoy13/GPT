from model import GPT
import numpy as np

class Softmax:

    def forward(self, logits):

        shifted = logits - np.max(
            logits, axis=-1, keepdims=True
        )

        exp_values = np.exp(shifted)

        probabilities = exp_values / np.sum(
            exp_values, axis=-1, keepdims=True
        )

        return probabilities