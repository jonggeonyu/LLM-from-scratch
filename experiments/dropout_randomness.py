"""Does dropout's randomness drive repetition rate? (experiments/logs/2026-12-10-dropout-randomness.md)

A setting (first 100,000 chars, 20 epochs), vocabulary 1,000. Two groups of runs:

    mask      dropout 0.1. The first weights (seed 42) and the batch order (seed 42) are fixed;
              only the positions dropout zeroes change, with mask seeds 42, 1, 2, 3.
    rate      dropout 0.05 and 0.2, training seeds 42, 1, 2, 3, the same way as every other
              seed run (one seed sets the first weights, the batch order and the masks).

In src/, one torch random stream feeds all three: set_seed() seeds it, the DataLoader has no
generator of its own, and nn.Dropout draws from it. Here the DataLoader gets its own generator,
and the stream is reseeded between building the model and training. src/ stays as it is.

Measures per run: the loss history, training time, and greedy repetition over the first 200 val
review prompts. Runs go in parallel, two threads each; the main process alone writes the file.

    python experiments/dropout_randomness.py

Writes experiments/results/dropout_randomness.json and data/exp_light_<run>.pth.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from light_more_training import (  # noqa: E402
    LIGHT_CONFIG,
    LIGHT_DATA,
    LIGHT_TRAIN,
    RESULTS_DIR,
    ROOT,
    RUNS,
    BPETokenizer,
    GPTModel,
    log,
    train_run,
)
from parts_and_size import PROMPT_COUNT, config_with, make_loader  # noqa: E402
from problem3_repetition import mean  # noqa: E402
from repetition_noise import many_review_prompts, repetition_per_prompt  # noqa: E402

from dataset import GPTDatasetV1  # noqa: E402

FIXED_SEED = 42
SEEDS = [42, 1, 2, 3]
RATES = [0.05, 0.2]
THREADS_PER_RUN = 2
PARALLEL_RUNS = 6

# (run name, dropout rate, mask seed or None, training seed)
JOBS = [(f"dropout_mask_seed{seed}", 0.1, seed, FIXED_SEED) for seed in SEEDS] + [
    (f"dropout_{rate}" if seed == 42 else f"dropout_{rate}_seed{seed}", rate, None, seed)
    for rate in RATES
    for seed in SEEDS
]

state = {}


def setup():
    """Runs once per worker process: data, loaders and prompts."""
    torch.set_num_threads(THREADS_PER_RUN)
    tokenizer = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(
        ROOT / LIGHT_DATA["vocab_path"]
    )
    corpus = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    context_length = LIGHT_CONFIG["context_length"]
    state["tokenizer"] = tokenizer
    state["train_text"] = corpus[: RUNS["A"]["train_chars"]]
    state["train_dataset"] = GPTDatasetV1(
        state["train_text"], tokenizer, context_length, context_length
    )
    state["val_loader"] = make_loader(val_text, tokenizer, 64, shuffle=False, drop_last=False)
    state["prompts"] = many_review_prompts(val_text, PROMPT_COUNT)


def fixed_order_loader():
    """Train loader whose batch order comes from its own generator, seeded FIXED_SEED."""
    return DataLoader(
        state["train_dataset"],
        batch_size=LIGHT_TRAIN["batch_size"],
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(FIXED_SEED),
    )


def run(job):
    (name, rate, mask_seed, seed) = job
    config = config_with(drop_rate=rate)
    if mask_seed is None:
        train_loader = make_loader(
            state["train_text"],
            state["tokenizer"],
            LIGHT_TRAIN["batch_size"],
            shuffle=True,
            drop_last=True,
        )

        def build_model():
            return GPTModel(config)
    else:
        train_loader = fixed_order_loader()

        def build_model():
            torch.manual_seed(FIXED_SEED)
            model = GPTModel(config)
            # From here on the global stream feeds only dropout.
            torch.manual_seed(mask_seed)
            return model

    (model, history, train_seconds) = train_run(
        name, RUNS["A"], train_loader, state["val_loader"], seed=seed, build_model=build_model
    )
    rates = repetition_per_prompt(model, state["tokenizer"], state["prompts"])
    log(f"{name}: repetition {mean(rates):.3f}")
    row = {
        "drop_rate": rate,
        "mask_seed": mask_seed,
        "seed": seed,
        "train_seconds": train_seconds,
        "history": history,
        "repetition": mean(rates),
        "per_prompt": rates,
    }
    return (name, row)


def main():
    json_path = RESULTS_DIR / "dropout_randomness.json"
    results = {}
    with Pool(PARALLEL_RUNS, initializer=setup) as pool:
        for name, row in pool.imap_unordered(run, JOBS):
            results[name] = row
            json_path.write_text(
                json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    log("done")


if __name__ == "__main__":
    main()
