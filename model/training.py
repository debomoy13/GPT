"""had to use AI too hard to code specially the adam and training part"""
import numpy as np

class CrossEntropyLoss:

    def forward(self, logits, targets):
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp_values = np.exp(shifted)
        sum_exp = np.sum(exp_values, axis=-1, keepdims=True)
        self.probs = exp_values / sum_exp
        log_probs = shifted - np.log(sum_exp)
        self.targets = np.asarray(targets, dtype=np.int64)
        self.seq_len = len(self.targets)
        loss = -np.mean(log_probs[np.arange(self.seq_len), self.targets]) #sparse softmax cross entropy loss
        return loss

    def backward(self):
        grad = self.probs.copy()
        grad[np.arange(self.seq_len), self.targets] -= 1.0
        grad /= self.seq_len
        return grad



    
# ==========================================
# 2. ADAM OPTIMIZER
# ==========================================

class Adam:

    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8
    ):

        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self.m = {}
        self.v = {}
        self.t = 0

    def update(self, parameters, gradients):

        self.t += 1

        for name in parameters:

            param = parameters[name]
            grad = gradients[name]

            if name not in self.m:
                self.m[name] = np.zeros_like(param)
                self.v[name] = np.zeros_like(param)

            # First moment
            self.m[name] = (
                self.beta1 * self.m[name]
                + (1 - self.beta1) * grad
            )

            # Second moment
            self.v[name] = (
                self.beta2 * self.v[name]
                + (1 - self.beta2) * grad**2
            )

            # Bias correction
            m_hat = self.m[name] / (
                1 - self.beta1**self.t
            )

            v_hat = self.v[name] / (
                1 - self.beta2**self.t
            )

            # Update parameters
            parameters[name] -= (
                self.lr * m_hat
                / (np.sqrt(v_hat) + self.epsilon)
            )


# ==========================================
# 3. TRAINING FUNCTION
# ==========================================

def train(model, data, epochs, optimizer, block_size=None):

    criterion = CrossEntropyLoss()
    max_seq_len = model.embedding.position_embedding.embeddings.shape[0]
    seq_len = max_seq_len if block_size is None else min(block_size, max_seq_len)

    for epoch in range(epochs):

        total_loss = 0.0
        steps = 0

        # Next-token prediction over fixed-length context windows
        for i in range(0, len(data) - 1, seq_len):

            # Input tokens
            x = data[i:i+seq_len]

            # Expected next tokens
            targets = data[i+1:i+1+len(x)]

            if len(x) == 0 or len(targets) != len(x):
                continue

            # Forward pass
            logits = model.forward(x)

            # Calculate loss
            loss = criterion.forward(logits, targets)

            # Calculate gradient of loss
            grad = criterion.backward()

            # Backpropagation through GPT
            model.backward(grad)

            # Update weights
            optimizer.update(
                model.parameters(),
                model.gradients()
            )

            total_loss += loss
            steps += 1

        avg_loss = total_loss / max(steps, 1)

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Loss: {avg_loss:.4f}"
        )


# ==========================================
# 4. SAVE CHECKPOINT
# ==========================================

def save_checkpoint(model, filename="gpt_checkpoint.npz"):

    np.savez(
        filename,
        **model.parameters()
    )

    print("Model checkpoint saved!")


# ==========================================
# 5. LOAD CHECKPOINT
# ==========================================

def load_checkpoint(model, filename="gpt_checkpoint.npz"):

    checkpoint = np.load(filename)

    parameters = model.parameters()

    for name in parameters:
        parameters[name][...] = checkpoint[name]

    print("Model checkpoint loaded!")