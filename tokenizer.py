import numpy as np

DEFAULT_DATASET_PATH = r"C:\Users\Debomoy Patra\Downloads\wikisent2.txt\wikisent2.txt"


def load_dataset(filepath=DEFAULT_DATASET_PATH, max_chars=100_000):
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        text = f.read(max_chars) if max_chars is not None else f.read()

    words = sorted(set(text.split()))
    stoi = {word: i for i, word in enumerate(words)}
    itos = {i: word for word, i in stoi.items()}

    def encode(s):
        return [stoi[w] for w in s.split()]

    def decode(tokens):
        return " ".join(itos[i] for i in tokens)

    data = np.array(encode(text), dtype=np.int32)
    return data, stoi, itos, encode, decode


if __name__ == "__main__":
    data, stoi, itos, encode, decode = load_dataset()
    print(f"Loaded {len(data)} tokens, vocab_size={len(stoi)}")
    print(data[:20])