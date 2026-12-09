"""Candidate causes for why dropout 0 repeats less than A (docs/repetition-rate-causes.md).

A setting (first 100,000 chars, 20 epochs), dropout 0.1 (A) and dropout 0, training seeds
42, 1, 2, 3. Greedy, 40 new tokens, the first 200 val review prompts. Per checkpoint:

    repetition      repetition rate (the measure the candidates try to explain)
    copied          length of the longest piece of the output found word for word in the
                    100,000 training chars, divided by the output length
    top1            mean probability of the top-1 token at each greedy step
    frequent        share of output tokens among the 50 most frequent tokens of the training text
    newlines        newline characters per output

Trains nothing. Runs one process per checkpoint.

    python experiments/repetition_causes.py

Writes experiments/results/repetition_causes.json.
"""

import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from light_more_training import LIGHT_DATA, RESULTS_DIR, ROOT, BPETokenizer, repetition_rate  # noqa: E402
from problem3_repetition import greedy_with_top1, load_model, mean  # noqa: E402
from repetition_noise import many_review_prompts  # noqa: E402

PROMPT_COUNT = 200
FREQUENT_TOKENS = 50
SEEDS = [42, 1, 2, 3]
SETTINGS = {"A": "exp_light_A", "dropout_0": "exp_light_dropout_0"}

state = {}


def checkpoint_name(stem, seed):
    if seed == 42:
        return f"{stem}.pth"
    else:
        return f"{stem}_seed{seed}.pth"


def setup():
    torch.set_num_threads(1)
    tokenizer = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(
        ROOT / LIGHT_DATA["vocab_path"]
    )
    train_text = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")[:100_000]
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    counts = Counter(tokenizer.encode(train_text))
    state["tokenizer"] = tokenizer
    state["train_text"] = train_text
    state["frequent"] = {token for token, _ in counts.most_common(FREQUENT_TOKENS)}
    state["prompts"] = many_review_prompts(val_text, PROMPT_COUNT)


def longest_copied(text):
    """Length of the longest substring of text that appears in the training text."""
    train_text = state["train_text"]
    best = 0
    for start in range(len(text)):
        end = start + best + 1
        while end <= len(text) and text[start:end] in train_text:
            best = end - start
            end += 1
    return best


def measure(job):
    (setting, seed) = job
    model = load_model(checkpoint_name(SETTINGS[setting], seed))
    tokenizer = state["tokenizer"]
    rows = {"repetition": [], "copied": [], "top1": [], "frequent": [], "newlines": []}
    for prompt in state["prompts"]:
        (new_ids, top1_probabilities) = greedy_with_top1(model, tokenizer.encode(prompt))
        text = tokenizer.decode(new_ids)
        rows["repetition"].append(repetition_rate(new_ids))
        rows["copied"].append(longest_copied(text) / max(len(text), 1))
        rows["top1"].append(mean(top1_probabilities))
        rows["frequent"].append(mean([token in state["frequent"] for token in new_ids]))
        rows["newlines"].append(text.count("\n"))
    return (setting, seed, {key: mean(values) for key, values in rows.items()})


def main():
    jobs = [(setting, seed) for setting in SETTINGS for seed in SEEDS]
    results = {}
    with Pool(len(jobs), initializer=setup) as pool:
        for setting, seed, row in pool.imap_unordered(measure, jobs):
            results.setdefault(setting, {})[str(seed)] = row
    results = {
        setting: {str(seed): results[setting][str(seed)] for seed in SEEDS} for setting in SETTINGS
    }
    (RESULTS_DIR / "repetition_causes.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
