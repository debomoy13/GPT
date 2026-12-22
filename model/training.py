"""had to use AI too hard to code specially the adam and training part"""
import numpy as np

class CrossEntropyLoss:

    def forward(self, logits, targets):
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_values = np.exp(shifted)
        self.probs = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.targets = targets
        self.seq_len = len(targets)
        correct_probs = self.probs[np.arange(self.seq_len), targets]
        loss = -np.mean(np.log(correct_probs + 1e-12)) #sparse softmax cross entropy loss
        return loss

    def backward(self):
        grad = self.probs.copy()
        grad[np.arange(self.seq_len), self.targets] -= 1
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

def train(model, data, epochs, optimizer):

    criterion = CrossEntropyLoss()

    for epoch in range(epochs):

        total_loss = 0
        steps = 0

        # Next-token prediction
        for i in range(len(data) - 1):

            # Input tokens
            x = data[:i+1]

            # Expected next tokens
            targets = data[1:i+2]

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