"""Type a sentence and watch a trained checkpoint continue it.

Run from the repository root after the notebook has saved a checkpoint:

    python experiments/try_model.py            # Light (data/light_ckpt.pth)
    python experiments/try_model.py --scale smoke
    python experiments/try_model.py --scale basic   # data/exp_basic.pth (experiments/basic_run.py)
    python experiments/try_model.py --scale kogpt2  # pretrained KoGPT2 (experiments/kogpt2_load.py)
    python experiments/try_model.py --scale chatbot_eos     # Basic + Chatbot_data, eos after answers
    python experiments/try_model.py --scale chatbot_no_eos  # the same without eos

The chatbot scales ask each sentence as "Q: {sentence}\\nA:", stop at eos, and print the answer alone.

At the prompt, type a sentence, or one of these commands:

    :t 0.8   temperature (0 = greedy)      :k 20   top-k (0 = off)
    :n 40    number of new tokens          :s 3    samples per sentence
    :q       quit

--seed N sets the sampling seed before every generation, so a sampled output can be repeated.

Sentences on the command line run without the prompt, once per temperature, then exit:

    python experiments/try_model.py "안녕?" --scale basic --seed 0 --temperatures 0 0.5

The next-token table uses the first temperature.
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bpe import BPETokenizer  # noqa: E402
from configs import (  # noqa: E402
    BASIC_CONFIG,
    BASIC_DATA,
    LIGHT_CONFIG,
    LIGHT_DATA,
    SMOKE_CONFIG,
    SMOKE_DATA,
)
from model import GPTModel  # noqa: E402
from train import generate, load_checkpoint  # noqa: E402

from kogpt2_load import load_kogpt2  # noqa: E402

SCALES = {
    "smoke": (SMOKE_CONFIG, SMOKE_DATA, "data/smoke_ckpt.pth"),
    "light": (LIGHT_CONFIG, LIGHT_DATA, "data/light_ckpt.pth"),
    "basic": (BASIC_CONFIG, BASIC_DATA, "data/exp_basic.pth"),
    "chatbot_eos": (BASIC_CONFIG, BASIC_DATA, "data/chatbot/exp_eos_42.pth"),
    "chatbot_no_eos": (BASIC_CONFIG, BASIC_DATA, "data/chatbot/exp_no_eos_42.pth"),
}
# Basic fine-tuned on Chatbot_data (experiments/chatbot_eos.py): asked as "Q: {sentence}\nA:".
CHAT_SCALES = {"chatbot_eos", "chatbot_no_eos"}
PRETRAINED = {"kogpt2": load_kogpt2}


def load_model(scale):
    if scale in PRETRAINED:
        return PRETRAINED[scale]()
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


def continue_ids(model, prompt_ids, context_length, temperature, top_k, new_tokens, eos_id=None):
    """Token IDs of the prompt followed by up to new_tokens generated ones (stops at eos_id)."""
    output_ids = generate(
        model,
        torch.tensor([prompt_ids]),
        new_tokens,
        context_length,
        temperature=temperature,
        top_k=top_k,
        eos_id=eos_id,
    )
    return output_ids[0].tolist()


def prompt_for(tokenizer, sentence, chat):
    if chat:
        return tokenizer.encode(f"Q: {sentence}\nA:")
    else:
        return tokenizer.encode(sentence)


def eos_for(tokenizer, chat):
    if chat:
        return tokenizer.get_eos_id()
    else:
        return None


def shown_text(tokenizer, ids, prompt_ids, chat):
    """A chat model's output is its answer alone; any other model's is prompt plus output."""
    if chat:
        return tokenizer.decode(ids[len(prompt_ids) :])
    else:
        return tokenizer.decode(ids)


def print_prompt_tokens(tokenizer, prompt_ids):
    shown = ", ".join(show_token(tokenizer, i) for i in prompt_ids)
    print(f"  {len(prompt_ids)} tokens: [{shown}]")


def output_label(temperature):
    if temperature == 0:
        return "greedy"
    else:
        return f"t={temperature:g}"


def run_sentences(model, tokenizer, context_length, sentences, temperatures, seed, chat=False):
    for sentence in sentences:
        print(f"\n> {sentence}")
        prompt_ids = prompt_for(tokenizer, sentence, chat)
        print_prompt_tokens(tokenizer, prompt_ids)
        print_next_token_table(model, tokenizer, prompt_ids, context_length, temperatures[0])
        for temperature in temperatures:
            if seed is not None:
                torch.manual_seed(seed)
            ids = continue_ids(
                model, prompt_ids, context_length, temperature, None, 40, eos_for(tokenizer, chat)
            )
            print(f"  ({output_label(temperature)}) {shown_text(tokenizer, ids, prompt_ids, chat)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=sorted([*SCALES, *PRETRAINED]), default="light")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.0])
    parser.add_argument("sentences", nargs="*")
    args = parser.parse_args()

    (model, tokenizer, config) = load_model(args.scale)
    context_length = config["context_length"]
    chat = args.scale in CHAT_SCALES
    print(f"{args.scale}: vocab {config['vocab_size']}, context {context_length}")
    if args.sentences:
        run_sentences(
            model, tokenizer, context_length, args.sentences, args.temperatures, args.seed, chat
        )
        return

    settings = {"temperature": args.temperatures[0], "top_k": 0, "new_tokens": 40, "samples": 1}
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

        prompt_ids = prompt_for(tokenizer, line, chat)
        print_prompt_tokens(tokenizer, prompt_ids)
        print_next_token_table(
            model, tokenizer, prompt_ids, context_length, settings["temperature"]
        )

        if settings["top_k"] > 0:
            top_k = settings["top_k"]
        else:
            top_k = None
        if args.seed is not None:
            torch.manual_seed(args.seed)
        for sample_number in range(settings["samples"]):
            ids = continue_ids(
                model,
                prompt_ids,
                context_length,
                settings["temperature"],
                top_k,
                settings["new_tokens"],
                eos_for(tokenizer, chat),
            )
            print(f"  ({sample_number + 1}) {shown_text(tokenizer, ids, prompt_ids, chat)}")


if __name__ == "__main__":
    main()
