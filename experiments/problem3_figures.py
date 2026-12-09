"""Figures for Problem 3, repetition (experiments/logs/2026-12-09-problem3-v3.md).

Reads the saved results of problem3_repetition.py, repetition_noise.py, epoch_seeds.py, and
seed_histories.py. It trains and generates nothing.

    problem3_temperature.png      base model: mean repetition and broken-character share
                                  per temperature (mean of 3 sampling seeds)
    problem3_seed_repetition.png  repetition (200 prompts) per training seed for base, A, B
    results/problem3_seed_repetition.md  the same numbers as a table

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


def load_json(name):
    path = RESULTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


def plot_temperature(temperature_results, path):
    temperatures = []
    repetition_means = []
    broken_means = []
    for temperature_label, seed_results in temperature_results.items():
        rows = list(seed_results.values())
        temperatures.append(float(temperature_label))
        repetition_means.append(mean([row["repetition"] for row in rows]))
        broken_means.append(mean([row["broken_share"] for row in rows]))

    (figure, axis) = plt.subplots(figsize=(8, 4))
    axis.plot(
        temperatures,
        repetition_means,
        marker="o",
        color="tab:blue",
        label="repetition rate (mean of 3 sampling seeds)",
    )
    axis.plot(
        temperatures,
        broken_means,
        marker="o",
        color="tab:red",
        label="broken-character share (mean of 3 sampling seeds)",
    )
    for values, color in [(repetition_means, "tab:blue"), (broken_means, "tab:red")]:
        axis.annotate(
            f"{values[-1]:.3f}",
            xy=(temperatures[-1], values[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            color=color,
            fontsize=9,
            va="center",
        )
    axis.set_xticks(temperatures)
    axis.set_xticklabels(["0\n(greedy)", "0.5", "1.0", "1.5"])
    axis.set_xlabel("temperature")
    axis.set_ylim(bottom=0)
    axis.set_title("base model (seed 42), 24 prompts")
    axis.legend(loc="upper center")
    figure.tight_layout()
    figure.savefig(path, dpi=120)


def mean(values):
    return sum(values) / len(values)


def repetition_by_setting(epoch_seeds, repetition_noise, seed_histories):
    """Greedy repetition (200 prompts) per training seed for base, A, and B."""
    by_setting = {"base": {}, "A": {}, "B": {}}
    for seed, row in epoch_seeds["base"].items():
        by_setting["base"][seed] = row["repetition"]
    for seed, row in epoch_seeds["A"].items():
        by_setting["A"][seed] = row["repetition"]
    by_setting["B"]["42"] = repetition_noise["models"]["B (138만 자, seed 42)"]["200"]
    for seed, row in seed_histories["B"].items():
        by_setting["B"][seed] = row["repetition"]
    return by_setting


def plot_seed_repetition(by_setting, path):
    seeds = ["42", "1", "2", "3"]
    labels = {
        "base": "base: 100k chars, 5 epochs",
        "A": "A: 100k chars, 20 epochs",
        "B": "B: 1.38M chars, 5 epochs",
    }
    offsets = {"base": -0.12, "A": 0.0, "B": 0.12}
    (figure, axis) = plt.subplots(figsize=(8, 4.2))
    for name, values_by_seed in by_setting.items():
        values = [values_by_seed[seed] for seed in seeds]
        positions = [index + offsets[name] for index in range(len(seeds))]
        axis.plot(
            positions,
            values,
            marker="o",
            markersize=8,
            linestyle="-",
            linewidth=1.2,
            color=GROUP_COLORS[name],
            label=labels[name],
        )
    axis.set_xticks(range(len(seeds)))
    axis.set_xticklabels([f"seed {seed}" for seed in seeds])
    axis.set_xlabel("training seed")
    axis.set_ylabel("greedy repetition rate (200 prompts)")
    axis.set_ylim(bottom=0)
    axis.set_title("Repetition rate per training seed, vocabulary 1,000 tokens")
    axis.legend(loc="lower left", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=120)


def write_seed_table(by_setting, path):
    seeds = ["42", "1", "2", "3"]
    lines = [
        "# 반복률: 설정 3개 × 학습 seed 4개",
        "",
        "greedy, 새 token 40개, val 리뷰 첫머리 prompt 200개, 사전 1,000개.",
        "base와 A는 `epoch_seeds.json`, B seed 42는 `repetition_noise.json`,",
        "B seed 1–3은 `seed_histories.json`에서 왔다.",
        "",
        "| 설정 | seed 42 | seed 1 | seed 2 | seed 3 | 범위 | 평균 |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for name, values_by_seed in by_setting.items():
        values = [values_by_seed[seed] for seed in seeds]
        cells = " | ".join(f"{value:.3f}" for value in values)
        lines.append(
            f"| {name} | {cells} | {min(values):.3f}–{max(values):.3f} | {mean(values):.3f} |"
        )
    lines.extend(["", "![seed repetition](../figures/problem3_seed_repetition.png)"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    problem3 = load_json("problem3_repetition.json")
    repetition_noise = load_json("repetition_noise.json")
    epoch_seeds = load_json("epoch_seeds.json")
    seed_histories = load_json("seed_histories.json")
    plot_temperature(problem3["temperature"], FIGURES_DIR / "problem3_temperature.png")
    by_setting = repetition_by_setting(epoch_seeds, repetition_noise, seed_histories)
    plot_seed_repetition(by_setting, FIGURES_DIR / "problem3_seed_repetition.png")
    write_seed_table(by_setting, RESULTS_DIR / "problem3_seed_repetition.md")


if __name__ == "__main__":
    main()
