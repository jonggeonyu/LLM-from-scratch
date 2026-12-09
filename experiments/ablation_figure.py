"""README figure for the ablation study (experiments/logs/2026-12-09-parts-and-size.md).

Two bar panels, val loss and repetition rate. Each bar is the seed mean of one change minus
the seed mean of its baseline: A (100,000 chars, 20 epochs) for dropout, LayerNorm and
shortcut, B (1.38M chars, 5 epochs) for the bigger model. It reads saved results only.

    python experiments/ablation_figure.py

Writes experiments/figures/ablation_vs_baseline.png.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXPERIMENTS = Path(__file__).resolve().parent
RESULTS_DIR = EXPERIMENTS / "results"
FIGURES_DIR = EXPERIMENTS / "figures"

plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]

# (run key in parts_and_size*.json, bar label, baseline)
CHANGES = [
    ("dropout_0", "dropout\n0", "A"),
    ("dropout_0.3", "dropout\n0.3", "A"),
    ("no_layernorm", "LayerNorm\n끄기", "A"),
    ("no_shortcut", "shortcut\n끄기", "A"),
    ("bigger", "모델\n키우기", "B"),
]


def load_json(name):
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def mean(values):
    return sum(values) / len(values)


def baselines():
    """Seed means of A and B: {"A": {"val_loss": ..., "repetition": ...}, "B": {...}}."""
    epoch_seeds = load_json("epoch_seeds.json")
    a_rows = epoch_seeds["A"].values()
    b_rows = list(load_json("seed_histories.json")["B"].values())
    b_val = [row["history"]["val_loss"][-1] for row in b_rows]
    b_val.append(load_json("light_more_training.json")["B"]["history"]["val_loss"][-1])
    b_repetition = [row["repetition"] for row in b_rows]
    b_repetition.append(load_json("repetition_noise.json")["models"]["B (138만 자, seed 42)"]["200"])
    return {
        "A": {
            "val_loss": mean([row["val_loss"] for row in a_rows]),
            "repetition": mean([row["repetition"] for row in a_rows]),
        },
        "B": {"val_loss": mean(b_val), "repetition": mean(b_repetition)},
    }


def change_means():
    """Seed means of every change: {run: {"val_loss": ..., "repetition": ...}}."""
    first = load_json("parts_and_size.json")
    more_seeds = load_json("parts_and_size_seeds.json")
    means = {}
    for run, _, _ in CHANGES:
        rows = [first[run]] + list(more_seeds.get(run, {}).values())
        means[run] = {
            "val_loss": mean([row["history"]["val_loss"][-1] for row in rows]),
            "repetition": mean([row["repetition"] for row in rows]),
        }
    return means


def plot(path):
    base = baselines()
    means = change_means()
    panels = [
        ("val_loss", "val loss: 기준과의 차이 (위가 좋음)"),
        ("repetition", "repetition rate: 기준과의 차이 (위가 반복이 적음)"),
    ]
    labels = [label for _, label, _ in CHANGES]
    colors = ["tab:gray"] * 4 + ["tab:green"]
    figure, axes = plt.subplots(2, 1, figsize=(8, 8.4))
    for axis, (key, title) in zip(axes, panels, strict=True):
        deltas = [means[run][key] - base[baseline][key] for run, _, baseline in CHANGES]
        bars = axis.bar(range(len(CHANGES)), deltas, color=colors, width=0.6, zorder=3)
        # The y axis is inverted below, so a positive (worse) bar grows downward on screen.
        for bar, delta in zip(bars, deltas, strict=True):
            axis.annotate(
                f"{delta:+.2f}",
                (bar.get_x() + bar.get_width() / 2, delta),
                xytext=(0, -4 if delta >= 0 else 4),
                textcoords="offset points",
                ha="center",
                va="top" if delta >= 0 else "bottom",
                fontsize=10,
            )
        axis.axhline(0, color="black", linewidth=1, zorder=4)
        axis.set_xticks(range(len(CHANGES)), labels, fontsize=9.5)
        axis.set_title(title, loc="left", fontsize=11)
        axis.grid(axis="y", alpha=0.3, zorder=0)
        axis.margins(y=0.15)
        axis.invert_yaxis()
    figure.text(
        0.01,
        0.01,
        "막대 = seed 평균 − 기준의 seed 평균.\n기준(0): 회색 막대는 A(10만 자, 20 epoch, dropout 0.1),"
        " 초록 막대는 B(138만 자, 5 epoch).",
        fontsize=9,
        color="gray",
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(FIGURES_DIR / "ablation_vs_baseline.png")
