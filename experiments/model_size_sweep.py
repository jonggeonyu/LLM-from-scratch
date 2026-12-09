"""Val loss against parameter count between Light and the bigger model
(experiments/logs/2026-12-10-model-size.md).

B setting (all 1,378,687 chars, 5 epochs), vocabulary 1,000, context 64, dropout 0.1, seed 42.
Four sizes between Light (emb 128, 4 heads, 2 layers, 660,224 parameters) and the bigger run of
parts_and_size.py (emb 192, 6 heads, 4 layers, 2,173,824 parameters); the head size stays 32.
Runs go in parallel; the main process alone writes the results file.

    python experiments/model_size_sweep.py          # train
    python experiments/model_size_sweep.py --plot   # figure only

Writes experiments/results/model_size_sweep.json, data/exp_light_size_<emb>x<layers>.pth and
experiments/figures/model_size.png.
"""

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ablation_figure import FIGURES_DIR, baselines, changes, mean  # noqa: E402
from light_more_training import (  # noqa: E402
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
from repetition_noise import many_review_prompts, repetition_per_prompt  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]

# (emb_dim, n_heads, n_layers)
SIZES = [(128, 4, 3), (128, 4, 4), (192, 6, 2), (192, 6, 3)]
SEED = 42
THREADS_PER_RUN = 4
JSON_PATH = RESULTS_DIR / "model_size_sweep.json"

state = {}


def setup():
    torch.set_num_threads(THREADS_PER_RUN)
    tokenizer = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(
        ROOT / LIGHT_DATA["vocab_path"]
    )
    corpus = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    state["tokenizer"] = tokenizer
    state["train_loader"] = make_loader(
        corpus, tokenizer, LIGHT_TRAIN["batch_size"], shuffle=True, drop_last=True
    )
    state["val_loader"] = make_loader(val_text, tokenizer, 64, shuffle=False, drop_last=False)
    state["prompts"] = many_review_prompts(val_text, PROMPT_COUNT)


def run(size):
    (emb_dim, n_heads, n_layers) = size
    name = f"size_{emb_dim}x{n_layers}"
    config = config_with(emb_dim=emb_dim, n_heads=n_heads, n_layers=n_layers)
    (model, history, train_seconds) = train_run(
        name,
        RUNS["B"],
        state["train_loader"],
        state["val_loader"],
        seed=SEED,
        build_model=lambda: GPTModel(config),
    )
    rates = repetition_per_prompt(model, state["tokenizer"], state["prompts"])
    row = {
        "emb_dim": emb_dim,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "seed": SEED,
        "train_seconds": train_seconds,
        "history": history,
        "repetition": mean(rates),
    }
    log(f"{name}: val loss {history['val_loss'][-1]:.3f}")
    return (name, row)


def train():
    results = {}
    with Pool(len(SIZES), initializer=setup) as pool:
        for name, row in pool.imap_unordered(run, SIZES):
            results[name] = row
            JSON_PATH.write_text(
                json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    log("done")


def plot(path):
    """Val loss against parameters: Light and the bigger model with four seeds, the sweep with one."""
    four_seed = [
        (660_224, baselines()["B"]["val_loss"]),
        (2_173_824, changes()["bigger"]["val_loss"]),
    ]
    sweep = [
        (row["parameters"], row["history"]["val_loss"][-1])
        for row in json.loads(JSON_PATH.read_text(encoding="utf-8")).values()
    ]
    points = sorted([(count, mean(values)) for count, values in four_seed] + sweep)
    figure, axis = plt.subplots(figsize=(8, 4.6))
    axis.plot(
        [count / 1e4 for count, _ in points],
        [value for _, value in points],
        color="tab:blue",
        zorder=2,
    )
    for count, values in four_seed:
        axis.errorbar(
            count / 1e4,
            mean(values),
            yerr=[[mean(values) - min(values)], [max(values) - mean(values)]],
            fmt="o",
            color="tab:blue",
            capsize=4,
            zorder=3,
        )
    axis.plot(
        [count / 1e4 for count, _ in sweep],
        [value for _, value in sweep],
        "o",
        markerfacecolor="white",
        color="tab:blue",
        zorder=3,
    )
    for count, value in points:
        axis.annotate(
            f"{value:.3f}",
            (count / 1e4, value),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=10,
        )
    axis.set_xlabel("parameter 수 (만 개)")
    axis.set_title("val loss (위가 좋음), B 설정: 138만 자, 5 epoch", loc="left", fontsize=11)
    axis.grid(alpha=0.3)
    axis.margins(y=0.15)
    axis.invert_yaxis()
    figure.text(
        0.01,
        0.01,
        "채운 점 = seed 4개 평균과 범위(Light 66만, 217만). 빈 점 = seed 1개.",
        fontsize=9,
        color="gray",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true")
    if not parser.parse_args().plot:
        train()
    plot(FIGURES_DIR / "model_size.png")
