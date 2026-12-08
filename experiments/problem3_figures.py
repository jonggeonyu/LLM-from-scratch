"""Figures for Problem 3, repetition (experiments/logs/2026-12-09-problem3-v3.md).

Reads the saved results of problem3_repetition.py, repetition_noise.py, and epoch_seeds.py.
It trains and generates nothing.

    problem3_temperature.png  base model: repetition and broken-character share per temperature,
                              one dot per sampling seed (greedy is one dot: it has no sampling)
    problem3_seed_dots.png    one dot per training seed: repetition (200 prompts) next to
                              val loss, for base and A; B has one seed only

Run from the repository root (a few seconds):

    python experiments/problem3_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "experiments" / "results"
FIGURES_DIR = ROOT / "experiments" / "figures"
GROUP_COLORS = {"base": "tab:blue", "A": "tab:orange", "B": "tab:green"}
DOT_SPREAD = 0.08


def load_json(name):
    path = RESULTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


def plot_temperature(temperature_results, path):
    (figure, (repetition_axis, broken_axis)) = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    greedy_row = temperature_results["0.0"]["0"]
    greedy_broken = greedy_row["broken_share"]

    for axis in (repetition_axis, broken_axis):
        axis.axvspan(0.35, 0.65, color="tab:green", alpha=0.12)
    broken_axis.axhline(greedy_broken, color="gray", linestyle="--", label="greedy level")

    for temperature_label, seed_results in temperature_results.items():
        temperature = float(temperature_label)
        if temperature == 0.0:
            rows = [greedy_row]
        else:
            rows = list(seed_results.values())
        offsets = []
        for index in range(len(rows)):
            offsets.append(temperature + (index - (len(rows) - 1) / 2) * 0.04)
        repetition_axis.scatter(offsets, [row["repetition"] for row in rows], color="tab:blue")
        broken_axis.scatter(offsets, [row["broken_share"] for row in rows], color="tab:red")

    repetition_axis.annotate("greedy", xy=(0.0, greedy_row["repetition"]), xytext=(0.12, 0.2))
    repetition_axis.set_title("repetition rate")
    repetition_axis.set_ylabel("share of repeated 3-token groups")
    broken_axis.set_title("broken-character share (�)")
    broken_axis.legend(loc="upper left")
    for axis in (repetition_axis, broken_axis):
        axis.set_xticks([0.0, 0.5, 1.0, 1.5])
        axis.set_xticklabels(["0\n(greedy)", "0.5", "1.0", "1.5"])
        axis.set_xlabel("temperature")
    figure.suptitle(
        "At 0.5 repetition is gone while broken characters stay at greedy level;"
        " from 1.0 they rise\n"
        "(base model, 24 prompts, one dot per sampling seed 0/1/2)"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=120)


def spread_positions(center, count):
    positions = []
    for index in range(count):
        positions.append(center + (index - (count - 1) / 2) * DOT_SPREAD)
    return positions


def draw_groups(axis, groups, value_key, label_format):
    for position, (name, rows) in enumerate(groups.items()):
        values = [row[value_key] for row in rows]
        color = GROUP_COLORS[name]
        if len(values) > 1:
            axis.vlines(position, min(values), max(values), color=color, linewidth=8, alpha=0.2)
            facecolor = color
        else:
            facecolor = "white"
        xs = spread_positions(position, len(values))
        axis.scatter(xs, values, s=55, facecolors=facecolor, edgecolors=color, zorder=3)
        sorted_labels = [label_format.format(value) for value in sorted(values, reverse=True)]
        axis.annotate(
            "\n".join(sorted_labels),
            xy=(position + 0.18, (min(values) + max(values)) / 2),
            fontsize=8,
            va="center",
            color=color,
        )
    axis.set_xticks(range(len(groups)))
    axis.set_xticklabels(
        ["base\n5 epochs", "A\n20 epochs", "B (1 seed)\n1.38M chars"][: len(groups)]
    )
    axis.margins(y=0.12)
    axis.set_xlim(-0.5, len(groups) - 0.5)


def plot_seed_dots(epoch_seeds, repetition_noise, path):
    b_repetition = repetition_noise["models"]["B (138만 자, seed 42)"]["200"]
    repetition_groups = {
        "base": list(epoch_seeds["base"].values()),
        "A": list(epoch_seeds["A"].values()),
        "B": [{"repetition": b_repetition}],
    }
    val_loss_groups = {
        "base": list(epoch_seeds["base"].values()),
        "A": list(epoch_seeds["A"].values()),
    }

    (figure, (repetition_axis, val_axis)) = plt.subplots(
        1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [3, 2]}
    )
    draw_groups(repetition_axis, repetition_groups, "repetition", "{:.3f}")
    repetition_axis.set_title("greedy repetition rate (200 prompts)\nbase and A ranges overlap")
    draw_groups(val_axis, val_loss_groups, "val_loss", "{:.3f}")
    val_axis.set_title("val loss\nbase and A ranges are far apart")
    figure.suptitle(
        "20 epochs clearly lowers val loss, but repetition stays inside the seed noise"
        " (one dot per training seed)"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=120)


def main():
    problem3 = load_json("problem3_repetition.json")
    repetition_noise = load_json("repetition_noise.json")
    epoch_seeds = load_json("epoch_seeds.json")
    plot_temperature(problem3["temperature"], FIGURES_DIR / "problem3_temperature.png")
    plot_seed_dots(epoch_seeds, repetition_noise, FIGURES_DIR / "problem3_seed_dots.png")


if __name__ == "__main__":
    main()
