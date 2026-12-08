"""Figures for Problem 3, repetition (experiments/logs/2026-12-09-problem3-v3.md).

Reads the saved results of problem3_repetition.py, repetition_noise.py, and epoch_seeds.py.
It trains and generates nothing.

    problem3_temperature.png  base model: repetition and broken-character share per temperature,
                              one dot per sampling seed
    problem3_seed_dots.png    repetition of base seeds, A seeds, and B (seed 42), 200 prompts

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


def load_json(name):
    path = RESULTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


def plot_temperature(temperature_results, path):
    (figure, (repetition_axis, broken_axis)) = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True)
    temperatures = []
    repetition_means = []
    broken_means = []
    for temperature_label, seed_results in temperature_results.items():
        temperature = float(temperature_label)
        repetitions = [row["repetition"] for row in seed_results.values()]
        broken_shares = [row["broken_share"] for row in seed_results.values()]
        repetition_axis.scatter([temperature] * len(repetitions), repetitions, color="tab:blue")
        broken_axis.scatter([temperature] * len(broken_shares), broken_shares, color="tab:red")
        temperatures.append(temperature)
        repetition_means.append(sum(repetitions) / len(repetitions))
        broken_means.append(sum(broken_shares) / len(broken_shares))

    repetition_axis.plot(temperatures, repetition_means, color="tab:blue", alpha=0.5)
    repetition_axis.set_title("repetition rate")
    repetition_axis.set_xlabel("temperature (0 = greedy)")
    broken_axis.plot(temperatures, broken_means, color="tab:red", alpha=0.5)
    broken_axis.set_title("broken-character share")
    broken_axis.set_xlabel("temperature (0 = greedy)")
    figure.suptitle("base model, one dot per sampling seed (0, 1, 2), 24 prompts")
    figure.tight_layout()
    figure.savefig(path, dpi=120)


def plot_seed_dots(epoch_seeds, repetition_noise, path):
    groups = {
        "base\n100k chars, 5 epochs": [row["repetition"] for row in epoch_seeds["base"].values()],
        "A\n100k chars, 20 epochs": [row["repetition"] for row in epoch_seeds["A"].values()],
        "B (seed 42 only)\n1.38M chars, 5 epochs": [
            repetition_noise["models"]["B (138만 자, seed 42)"]["200"]
        ],
    }
    (figure, axis) = plt.subplots(figsize=(7, 4))
    for position, values in enumerate(groups.values()):
        axis.scatter([position] * len(values), values, s=60)
        axis.vlines(position, min(values), max(values), linewidth=6, alpha=0.25)
    base_values = groups["base\n100k chars, 5 epochs"]
    axis.axhspan(min(base_values), max(base_values), color="gray", alpha=0.12, label="base range")
    axis.set_xticks(range(len(groups)))
    axis.set_xticklabels(list(groups.keys()))
    axis.set_ylabel("greedy repetition rate (200 prompts)")
    axis.set_title("One dot per training seed")
    axis.legend()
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
