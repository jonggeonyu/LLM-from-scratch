"""Type a sentence and watch a trained checkpoint continue it.

Run from the repository root after the notebook has saved a checkpoint:

    python experiments/try_model.py            # Light (data/light_ckpt.pth)
    python experiments/try_model.py --scale smoke

At the prompt, type a sentence, or one of these commands:

    :t 0.8   temperature (0 = greedy)      :k 20   top-k (0 = off)
    :n 40    number of new tokens          :s 3    samples per sentence
    :q       quit
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bpe import BPETokenizer  # noqa: E402
from configs import LIGHT_CONFIG, LIGHT_DATA, SMOKE_CONFIG, SMOKE_DATA  # noqa: E402
from model import GPTModel  # noqa: E402
from train import generate, load_checkpoint  # noqa: E402

SCALES = {
    "smoke": (SMOKE_CONFIG, SMOKE_DATA, "data/smoke_ckpt.pth"),
    "light": (LIGHT_CONFIG, LIGHT_DATA, "data/light_ckpt.pth"),
}


def load_model(scale):
    (config, data, ckpt_path) = SCALES[scale]
    tokenizer = BPETokenizer(vocab_size=data["vocab_size"]).load(ROOT / data["vocab_path"])
    model = GPTModel(config)
    load_checkpoint(model, None, ROOT / ckpt_path, "cpu")
    model.eval()
    return (model, tokenizer, config)


def show_token(tokenizer, token_id):
    token_bytes = tokenizer.id_to_token.get(token_id, b"")
    text = token_bytes.decode("utf-8", errors="replace")
    if "\ufffd" in text:
        return f"{text!r} (bytes {token_bytes.hex(' ')})"
    else:
        return repr(text)


def print_next_token_table(model, tokenizer, prompt_ids, context_length, temperature):
    context_ids = torch.tensor([prompt_ids[-context_length:]])
    with torch.no_grad():
        logits = model(context_ids)
    last_logits = logits[0, -1, :]

    if temperature > 0:
        probabilities = torch.softmax(last_logits / temperature, dim=-1)
    else:
        probabilities = torch.softmax(last_logits, dim=-1)

    (top_probabilities, top_ids) = torch.topk(probabilities, 5)
    print("  next-token top 5:")
    for probability, token_id in zip(top_probabilities.tolist(), top_ids.tolist(), strict=True):
        print(f"    {probability:6.1%}  {show_token(tokenizer, token_id)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=sorted(SCALES), default="light")
    args = parser.parse_args()

    (model, tokenizer, config) = load_model(args.scale)
    context_length = config["context_length"]
    settings = {"temperature": 0.0, "top_k": 0, "new_tokens": 40, "samples": 1}
    print(f"{args.scale}: vocab {config['vocab_size']}, context {context_length}")
    print("commands: :t temperature  :k top-k  :n new tokens  :s samples  :q quit")

    while True:
        print(
            f"\n[t={settings['temperature']} k={settings['top_k']} "
            f"n={settings['new_tokens']} s={settings['samples']}]"
        )
        try:
            line = input("> ").strip()
        except EOFError:
            break

        if not line:
            continue
        if line == ":q":
            break
        if line.startswith(":"):
            (command, _, value) = line.partition(" ")
            names = {":t": "temperature", ":k": "top_k", ":n": "new_tokens", ":s": "samples"}
            if command in names and value:
                name = names[command]
                if name == "temperature":
                    settings[name] = float(value)
                else:
                    settings[name] = int(value)
            else:
                print("  unknown command")
            continue

        prompt_ids = tokenizer.encode(line)
        print(f"  {len(prompt_ids)} tokens: {[show_token(tokenizer, i) for i in prompt_ids]}")
        print_next_token_table(
            model, tokenizer, prompt_ids, context_length, settings["temperature"]
        )

        if settings["top_k"] > 0:
            top_k = settings["top_k"]
        else:
            top_k = None
        for sample_number in range(settings["samples"]):
            idx = torch.tensor([prompt_ids])
            output_ids = generate(
                model,
                idx,
                settings["new_tokens"],
                context_length,
                temperature=settings["temperature"],
                top_k=top_k,
            )
            text = tokenizer.decode(output_ids[0].tolist())
            print(f"  ({sample_number + 1}) {text}")


if __name__ == "__main__":
    main()
