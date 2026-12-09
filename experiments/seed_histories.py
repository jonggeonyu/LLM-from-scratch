"""Seed runs with loss histories (experiments/logs/2026-12-09-problem3-v3.md).

Trains A (first 100,000 chars, 20 epochs) and B (all 1,378,687 chars, 5 epochs) with seeds
1, 2, 3 and keeps the loss history of each run. Seed 42 of both is in light_more_training.json.
The A runs repeat epoch_seeds.py with the same seeds; that script kept only the final values.

For each new B model it also measures the greedy repetition over the first 200 val review
prompts, the same way as epoch_seeds.py.

Run from the repository root (about 30 minutes on CPU):

    python experiments/seed_histories.py

Writes experiments/results/seed_histories.json (after every run) and
data/exp_light_<A|B>_seed<seed>.pth.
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
from problem3_repetition import mean  # noqa: E402
from repetition_noise import many_review_prompts, repetition_per_prompt  # noqa: E402

NEW_SEEDS = [1, 2, 3]
PROMPT_COUNT = 200


def make_loader(text, tokenizer, batch_size, shuffle, drop_last):
    context_length = LIGHT_CONFIG["context_length"]
    return create_dataloader_v1(
        text,
        tokenizer,
        batch_size=batch_size,
        max_length=context_length,
        stride=context_length,
        shuffle=shuffle,
        drop_last=drop_last,
    )


def main():
    tokenizer = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(
        ROOT / LIGHT_DATA["vocab_path"]
    )
    corpus = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    prompts = many_review_prompts(val_text, PROMPT_COUNT)
    val_loader = make_loader(val_text, tokenizer, 64, shuffle=False, drop_last=False)
    json_path = RESULTS_DIR / "seed_histories.json"

    results = {"A": {}, "B": {}}
    for run_name in ["A", "B"]:
        settings = RUNS[run_name]
        train_chars = settings["train_chars"]
        if train_chars is None:
            train_chars = len(corpus)
        train_loader = make_loader(
            corpus[:train_chars], tokenizer, LIGHT_TRAIN["batch_size"], shuffle=True, drop_last=True
        )
        for seed in NEW_SEEDS:
            (model, history, train_seconds) = train_run(
                f"{run_name}_seed{seed}", settings, train_loader, val_loader, seed=seed
            )
            row = {"history": history, "train_seconds": train_seconds}
            if run_name == "B":
                rates = repetition_per_prompt(model, tokenizer, prompts)
                row["repetition"] = mean(rates)
                row["per_prompt"] = rates
                log(f"B seed {seed}: repetition {row['repetition']:.3f}")
            results[run_name][str(seed)] = row
            json_path.write_text(
                json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    log("done")


if __name__ == "__main__":
    main()
