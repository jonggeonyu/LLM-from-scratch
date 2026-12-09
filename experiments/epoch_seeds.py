"""Does epoch 20 lower the repetition rate, across seeds? (experiments/logs/2026-12-09-problem3-v3.md)

Trains the A setting (first 100,000 chars, 20 epochs) again with seeds 1, 2, 3. Seed 42 is the
existing A run (data/exp_light_A.pth). Then measures every A model and every base seed model the
same way: greedy repetition over the first 200 val review prompts, and the final val loss.

The base seed models and the A seed-42 model are only measured, not trained again.

Run from the repository root (about 10 minutes on CPU):

    python experiments/epoch_seeds.py

Writes experiments/results/epoch_seeds.json, experiments/results/epoch_seeds.md, and
data/exp_light_A_seed<seed>.pth.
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
from problem3_repetition import SEED_CHECKPOINTS, load_model, mean  # noqa: E402
from repetition_noise import many_review_prompts, repetition_per_prompt  # noqa: E402

NEW_A_SEEDS = [1, 2, 3]
PROMPT_COUNT = 200


def value_range(values):
    return (min(values), max(values))


def write_markdown(results, path):
    lines = [
        "# epoch 20이 반복률을 낮추나: base 4개 대 A 4개 (seed별)",
        "",
        "`experiments/epoch_seeds.py`가 잰 값이다. greedy, 새 token 40개, val 리뷰 첫머리 prompt 200개.",
        "예측과 판정 기준: `experiments/logs/2026-12-09-problem3-v3.md`.",
        "base는 10만 자 5 epoch, A는 10만 자 20 epoch. 둘 다 사전 1,000개.",
        "",
        "| 설정 | seed | 반복률 | val loss |",
        "|---|---|---:|---:|",
    ]
    for group in ["base", "A"]:
        for seed, row in results[group].items():
            lines.append(f"| {group} | {seed} | {row['repetition']:.3f} | {row['val_loss']:.3f} |")
    lines.extend(["", "| 설정 | 반복률 범위 | 반복률 평균 | val loss 범위 |", "|---|---|---:|---|"])
    for group in ["base", "A"]:
        repetitions = [row["repetition"] for row in results[group].values()]
        val_losses = [row["val_loss"] for row in results[group].values()]
        (repetition_low, repetition_high) = value_range(repetitions)
        (val_low, val_high) = value_range(val_losses)
        lines.append(
            f"| {group} | {repetition_low:.3f}–{repetition_high:.3f} | {mean(repetitions):.3f} | "
            f"{val_low:.3f}–{val_high:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def measure(model, tokenizer, prompts, val_loader):
    from train import calc_loss_loader

    rates = repetition_per_prompt(model, tokenizer, prompts)
    val_loss = calc_loss_loader(val_loader, model, "cpu")
    return {"repetition": mean(rates), "val_loss": val_loss, "per_prompt": rates}


def main():
    tokenizer = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(
        ROOT / LIGHT_DATA["vocab_path"]
    )
    corpus = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    context_length = LIGHT_CONFIG["context_length"]
    settings = RUNS["A"]
    prompts = many_review_prompts(val_text, PROMPT_COUNT)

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

    a_checkpoints = {"42": "exp_light_A.pth"}
    for seed in NEW_A_SEEDS:
        name = f"A_seed{seed}"
        train_run(name, settings, train_loader, val_loader, seed=seed)
        a_checkpoints[str(seed)] = f"exp_light_{name}.pth"

    results = {"base": {}, "A": {}}
    for seed, checkpoint_name in SEED_CHECKPOINTS.items():
        model = load_model(checkpoint_name)
        results["base"][str(seed)] = measure(model, tokenizer, prompts, val_loader)
    for seed, checkpoint_name in a_checkpoints.items():
        model = load_model(checkpoint_name)
        results["A"][seed] = measure(model, tokenizer, prompts, val_loader)
        log(f"A seed {seed}: repetition {results['A'][seed]['repetition']:.3f}")

    json_path = RESULTS_DIR / "epoch_seeds.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(results, RESULTS_DIR / "epoch_seeds.md")
    log("done")


if __name__ == "__main__":
    main()
