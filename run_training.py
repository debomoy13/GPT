import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tokenizer import load_dataset
from model.model import GPT
from model.training import Adam, train, save_checkpoint
from model.softmax import Softmax


def generate(model, start_tokens, max_new_tokens, max_seq_len, temperature=0.8, top_k=20):
    tokens = list(start_tokens)
    softmax = Softmax()
    for _ in range(max_new_tokens):
        context = np.array(tokens[-max_seq_len:], dtype=np.int32)
        logits = model.forward(context)[-1]
        if temperature <= 0:
            next_token = int(np.argmax(logits))
        else:
            scaled_logits = logits / temperature
            if top_k is not None and 0 < top_k < len(scaled_logits):
                top_indices = np.argpartition(scaled_logits, -top_k)[-top_k:]
                probs = softmax.forward(scaled_logits[top_indices])
                probs = probs / np.sum(probs)
                next_token = int(np.random.choice(top_indices, p=probs))
            else:
                probs = softmax.forward(scaled_logits)
                probs = probs / np.sum(probs)
                next_token = int(np.random.choice(len(probs), p=probs))
        tokens.append(next_token)
    return tokens


def main():
    np.random.seed(42)

    max_chars = 100_000
    dim = 128
    num_heads = 4
    num_layers = 2
    max_seq_len = 64
    epochs = 20
    learning_rate = 1e-3

    data, stoi, itos, encode, decode = load_dataset(max_chars=max_chars)
    vocab_size = len(stoi)
    print(f"Dataset loaded: {len(data)} tokens, vocab_size={vocab_size}")

    model = GPT(
        vocab_size=vocab_size,
        dim=dim,
        num_heads=num_heads,
        num_layers=num_layers,
        max_seq_len=max_seq_len,
    )
    optimizer = Adam(learning_rate=learning_rate)

    train(model, data, epochs=epochs, optimizer=optimizer, block_size=max_seq_len)
    save_checkpoint(model, filename="gpt_checkpoint.npz")

    prompt = data[:5]
    generated_ids = generate(model, prompt, max_new_tokens=15, max_seq_len=max_seq_len)
    print("Prompt:   ", decode(prompt))
    print("Generated:", decode(generated_ids))


if __name__ == "__main__":
    main()
