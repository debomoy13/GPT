import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from model.model import GPT
from model.training import load_checkpoint
from run_training import generate
from tokenizer import load_dataset

# Must match the configuration used in run_training.py
MAX_CHARS = 100_000
DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
MAX_SEQ_LEN = 64
CHECKPOINT_PATH = os.path.join(ROOT_DIR, "gpt_checkpoint.npz")

MODEL = None
STOI = None
ENCODE = None
DECODE = None


def init_model():
    global MODEL, STOI, ENCODE, DECODE
    if MODEL is not None:
        return

    _, stoi, _, encode, decode = load_dataset(max_chars=MAX_CHARS)
    model = GPT(
        vocab_size=len(stoi),
        dim=DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        max_seq_len=MAX_SEQ_LEN,
    )
    if os.path.exists(CHECKPOINT_PATH):
        load_checkpoint(model, filename=CHECKPOINT_PATH)
    else:
        print(f"Warning: checkpoint not found at {CHECKPOINT_PATH}; using untrained weights.")

    MODEL = model
    STOI = stoi
    ENCODE = encode
    DECODE = decode


class PromptHandler(BaseHTTPRequestHandler):
    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html_path = os.path.join(FRONTEND_DIR, "index.html")
            with open(html_path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        self.send_error(404, "Not Found")

    def do_POST(self):
        if self.path != "/generate":
            self.send_error(404, "Not Found")
            return

        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON body."})
            return

        prompt = str(body.get("prompt", "")).strip()
        if not prompt:
            self._send_json(400, {"error": "Please enter a non-empty prompt."})
            return

        try:
            max_new_tokens = int(body.get("max_new_tokens", 15))
        except (TypeError, ValueError):
            self._send_json(400, {"error": "max_new_tokens must be an integer."})
            return
        max_new_tokens = max(1, min(max_new_tokens, 100))

        try:
            temperature = float(body.get("temperature", 0.8))
        except (TypeError, ValueError):
            self._send_json(400, {"error": "temperature must be a number."})
            return
        temperature = max(0.0, min(temperature, 2.0))

        unknown = [w for w in prompt.split() if w not in STOI]
        if unknown:
            self._send_json(
                400,
                {
                    "error": (
                        f"Unknown word(s) not in vocabulary: {', '.join(unknown)}. "
                        "Try words from the dataset (e.g. '0.000123, which corresponds to a')."
                    )
                },
            )
            return

        prompt_ids = ENCODE(prompt)
        generated_ids = generate(
            MODEL,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            max_seq_len=MAX_SEQ_LEN,
            temperature=temperature,
            top_k=20,
        )
        self._send_json(200, {"generated_text": DECODE(generated_ids)})


def main(host="127.0.0.1", port=8000):
    init_model()
    server = ThreadingHTTPServer((host, port), PromptHandler)
    print(f"Serving Mini GPT frontend at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
