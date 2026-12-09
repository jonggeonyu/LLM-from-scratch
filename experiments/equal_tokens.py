"""C: all 1,378,687 train chars, stopped at A's tokens seen (Problem 1, model side).

A (first 100,000 chars, 20 epochs) and B (all chars, 5 epochs) differ in their text and in their
tokens seen (about 1.64M against 5.7M). C trains on B's text for exactly A's 3,200 steps
(8 x 64 tokens each, 1,638,400 tokens seen, about 1.4 epochs), so A and C differ only in their
text. Seeds 42, 1, 2, 3, one process each.

Run from the repository root (a few minutes on CPU), then problem1_model_broken.py:

    python experiments/equal_tokens.py

Writes data/exp_light_C_seed<seed>.pth and experiments/results/equal_tokens.json (histories).
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from light_more_training import (  # noqa: E402
    LIGHT_CONFIG,
    LIGHT_DATA,
    LIGHT_TRAIN,
    RESULTS_DIR,
    ROOT,
    BPETokenizer,
    train_run,
)
from seed_histories import make_loader  # noqa: E402

SEEDS = [42, 1, 2, 3]
A_TOKENS_SEEN = 1_638_400
STEPS = A_TOKENS_SEEN // (LIGHT_TRAIN["batch_size"] * LIGHT_CONFIG["context_length"])
THREADS_PER_RUN = 5


class FirstSteps:
    """The first `steps` batches of a shuffled loader, reshuffled whenever it runs out."""

    def __init__(self, loader, steps):
        self.loader = loader
        self.steps = steps

    def __len__(self):
        return self.steps

    def __iter__(self):
        given = 0
        while given < self.steps:
            for batch in self.loader:
                if given == self.steps:
                    return
                yield batch
                given += 1


def train_one(seed):
    torch.set_num_threads(THREADS_PER_RUN)
    tokenizer = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(
        ROOT / LIGHT_DATA["vocab_path"]
    )
    corpus = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    full = make_loader(corpus, tokenizer, LIGHT_TRAIN["batch_size"], shuffle=True, drop_last=True)
    val_loader = make_loader(val_text, tokenizer, 64, shuffle=False, drop_last=False)
    train_loader = FirstSteps(full, STEPS)
    settings = {"train_chars": len(corpus), "epochs": 1}
    _, history, train_seconds = train_run(
        f"C_seed{seed}", settings, train_loader, val_loader, seed=seed
    )
    return str(seed), {
        "history": history,
        "train_seconds": train_seconds,
        "epochs_of_text": STEPS / len(full),
    }


def main():
    with Pool(len(SEEDS)) as pool:
        runs = dict(pool.map(train_one, SEEDS))
    (RESULTS_DIR / "equal_tokens.json").write_text(
        json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
