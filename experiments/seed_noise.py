"""Seed noise for Problem 4 (experiments/logs/2026-12-08-my-hypotheses-v2.md).

Trains the base Light setting (first 100,000 chars, 5 epochs) again with seeds 42, 1, 2, 3.
Only the random parts change: the first weights, the batch order, and the dropout positions.
The spread of the final val loss is the size of a difference that chance alone can make.
Seed 42 is the seed of light_more_training.py, so its val loss must equal that base run.

Run from the repository root (about 3 minutes on CPU):

    python experiments/seed_noise.py

Writes experiments/results/seed_noise.json and data/exp_light_base_seed<seed>.pth.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from light_more_training import (  # noqa: E402
    LIGHT_CONFIG,
    LIGHT_DATA,
    LIGHT_TRAIN,
    RESULTS_DIR,
    ROOT,
    RUNS,
    BPETokenizer,
    create_dataloader_v1,
    log,
    train_run,
)

SEEDS = [42, 1, 2, 3]


def main():
    tokenizer = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(
        ROOT / LIGHT_DATA["vocab_path"]
    )
    corpus = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    context_length = LIGHT_CONFIG["context_length"]
    settings = RUNS["base"]

    val_loader = create_dataloader_v1(
        val_text,
        tokenizer,
        batch_size=64,
        max_length=context_length,
        stride=context_length,
        shuffle=False,
        drop_last=False,
    )
    train_loader = create_dataloader_v1(
        corpus[: settings["train_chars"]],
        tokenizer,
        batch_size=LIGHT_TRAIN["batch_size"],
        max_length=context_length,
        stride=context_length,
        shuffle=True,
        drop_last=True,
    )

    results = {}
    for seed in SEEDS:
        name = f"base_seed{seed}"
        (model, history, train_seconds) = train_run(
            name, settings, train_loader, val_loader, seed=seed
        )
        results[name] = {"seed": seed, "train_seconds": train_seconds, "history": history}

    json_path = RESULTS_DIR / "seed_noise.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    final_val_losses = []
    for run in results.values():
        final_val_losses.append(run["history"]["val_loss"][-1])
    spread = max(final_val_losses) - min(final_val_losses)
    log(f"final val losses {[round(loss, 3) for loss in final_val_losses]}, spread {spread:.3f}")


if __name__ == "__main__":
    main()
