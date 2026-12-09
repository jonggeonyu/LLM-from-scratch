"""Do the model parts or the model size move Problems 3 and 4? (experiments/logs/, parts runs)

Five runs, seed 42, vocabulary 1,000, context 64. Only experiments/ code changes the model;
src/ stays as it is.

    A setting (first 100,000 chars, 20 epochs), one change each, compared with A seed 42:
        dropout_0       drop_rate 0.0 (A uses 0.1)
        dropout_0.3     drop_rate 0.3
        no_layernorm    every LayerNorm replaced by identity (norm1, norm2, final_norm)
        no_shortcut     the two shortcut additions removed in every TransformerBlock
    B setting (all 1,378,687 chars, 5 epochs), compared with the four B seeds:
        bigger          emb_dim 192, n_heads 6, n_layers 4 (Light: 128, 4, 2)

Measures per run: the loss history, training time, parameter count, and greedy repetition over
the first 200 val review prompts.

Run from the repository root (about 40 minutes on CPU):

    python experiments/parts_and_size.py

Writes experiments/results/parts_and_size.json after every run and data/exp_light_<run>.pth.

More seeds for chosen runs (about 2.5 minutes per A run):

    python experiments/parts_and_size.py --seeds 1 2 3 \
        --runs dropout_0 dropout_0.3 no_layernorm no_shortcut

Writes experiments/results/parts_and_size_seeds.json, keyed by run then seed. Processes that run
at the same time each need their own file (--out NAME, a file name in experiments/results/), or
the last one to write drops the others' rows:

    python experiments/parts_and_size.py --seeds 1 --runs bigger --out parts_and_size_seeds_bigger1.json
"""

import argparse
import json
import sys
from pathlib import Path

from torch import nn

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
    create_dataloader_v1,
    log,
    train_run,
)
from problem3_repetition import mean  # noqa: E402
from repetition_noise import many_review_prompts, repetition_per_prompt  # noqa: E402

PROMPT_COUNT = 200


def config_with(**changes):
    config = dict(LIGHT_CONFIG)
    config.update(changes)
    return config


def without_layernorm():
    model = GPTModel(LIGHT_CONFIG)
    for block in model.trf_blocks:
        block.norm1 = nn.Identity()
        block.norm2 = nn.Identity()
    model.final_norm = nn.Identity()
    return model


def forward_without_shortcut(block, x):
    attention_output = block.drop_shortcut(block.att(block.norm1(x)))
    ff_output = block.drop_shortcut(block.ff(block.norm2(attention_output)))
    return ff_output


def without_shortcut():
    model = GPTModel(LIGHT_CONFIG)
    for block in model.trf_blocks:
        block.forward = forward_without_shortcut.__get__(block)
    return model


EXPERIMENTS = {
    "dropout_0": ("A", lambda: GPTModel(config_with(drop_rate=0.0))),
    "dropout_0.3": ("A", lambda: GPTModel(config_with(drop_rate=0.3))),
    "no_layernorm": ("A", without_layernorm),
    "no_shortcut": ("A", without_shortcut),
    "bigger": ("B", lambda: GPTModel(config_with(emb_dim=192, n_heads=6, n_layers=4))),
}


def make_loader(text, tokenizer, batch_size, shuffle, drop_last):
    return create_dataloader_v1(
        text,
        tokenizer,
        batch_size=batch_size,
        max_length=LIGHT_CONFIG["context_length"],
        stride=LIGHT_CONFIG["context_length"],
        shuffle=shuffle,
        drop_last=drop_last,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--runs", nargs="+", choices=list(EXPERIMENTS))
    parser.add_argument("--out", help="results file name in experiments/results/")
    arguments = parser.parse_args()
    if arguments.seeds is None:
        seeds = [42]
        json_path = RESULTS_DIR / "parts_and_size.json"
    else:
        seeds = arguments.seeds
        json_path = RESULTS_DIR / "parts_and_size_seeds.json"
    if arguments.out is not None:
        json_path = RESULTS_DIR / arguments.out
    if arguments.runs is None:
        run_names = list(EXPERIMENTS)
    else:
        run_names = arguments.runs

    tokenizer = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(
        ROOT / LIGHT_DATA["vocab_path"]
    )
    corpus = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    prompts = many_review_prompts(val_text, PROMPT_COUNT)
    val_loader = make_loader(val_text, tokenizer, 64, shuffle=False, drop_last=False)

    train_loaders = {}
    results = {}
    for name in run_names:
        (setting_name, build_model) = EXPERIMENTS[name]
        settings = RUNS[setting_name]
        train_chars = settings["train_chars"]
        if train_chars is None:
            train_chars = len(corpus)
        if setting_name not in train_loaders:
            train_loaders[setting_name] = make_loader(
                corpus[:train_chars],
                tokenizer,
                LIGHT_TRAIN["batch_size"],
                shuffle=True,
                drop_last=True,
            )
        for seed in seeds:
            if seed == 42:
                checkpoint_name = name
            else:
                checkpoint_name = f"{name}_seed{seed}"
            (model, history, train_seconds) = train_run(
                checkpoint_name,
                settings,
                train_loaders[setting_name],
                val_loader,
                seed=seed,
                build_model=build_model,
            )
            rates = repetition_per_prompt(model, tokenizer, prompts)
            parameter_count = sum(parameter.numel() for parameter in model.parameters())
            row = {
                "setting": setting_name,
                "parameters": parameter_count,
                "train_seconds": train_seconds,
                "history": history,
                "repetition": mean(rates),
                "per_prompt": rates,
            }
            if arguments.seeds is None:
                results[name] = row
            else:
                results.setdefault(name, {})[str(seed)] = row
            log(f"{checkpoint_name}: repetition {mean(rates):.3f}")
            json_path.write_text(
                json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    log("done")


if __name__ == "__main__":
    main()
