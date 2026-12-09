"""README figure for the ablation study (experiments/logs/2026-12-09-parts-and-size.md).

Two bar panels, val loss and repetition rate. Each bar is the seed mean of one change minus
the seed mean of its baseline: A (100,000 chars, 20 epochs) for LayerNorm and shortcut,
B (1.38M chars, 5 epochs) for the bigger model. The light band behind each bar is its
baseline's seed range; the black line is the change's own seed range. Dropout has its own
figure (dropout_figure.py). It reads saved results only.

    python experiments/ablation_figure.py

Writes experiments/figures/ablation_vs_baseline.png.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

EXPERIMENTS = Path(__file__).resolve().parent
RESULTS_DIR = EXPERIMENTS / "results"
FIGURES_DIR = EXPERIMENTS / "figures"

plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]

# (run key in parts_and_size*.json, bar label, baseline)
CHANGES = [
    ("no_layernorm", "LayerNorm\n끄기", "A"),
    ("no_shortcut", "shortcut\n끄기", "A"),
    ("bigger", "모델\n키우기", "B"),
]


def load_json(name):
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def mean(values):
    return sum(values) / len(values)


def baselines():
    """Per-seed values of A and B: {"A": {"val_loss": [...], "repetition": [...]}, "B": {...}}."""
    a_rows = load_json("epoch_seeds.json")["A"].values()
    b_rows = list(load_json("seed_histories.json")["B"].values())
    b_val = [row["history"]["val_loss"][-1] for row in b_rows]
    b_val.append(load_json("light_more_training.json")["B"]["history"]["val_loss"][-1])
    b_repetition = [row["repetition"] for row in b_rows]
    b_repetition.append(
        load_json("repetition_noise.json")["models"]["B (138만 자, seed 42)"]["200"]
    )
    return {
        "A": {
            "val_loss": [row["val_loss"] for row in a_rows],
            "repetition": [row["repetition"] for row in a_rows],
        },
        "B": {"val_loss": b_val, "repetition": b_repetition},
    }


def changes():
    """Per-seed values of every change: {run: {"val_loss": [...], "repetition": [...]}}.

    Seed 42 is in parts_and_size.json; more seeds are in parts_and_size_seeds*.json, one file
    per process that wrote them."""
    first = load_json("parts_and_size.json")
    more_seeds = {}
    for path in sorted(RESULTS_DIR.glob("parts_and_size_seeds*.json")):
        for run, rows in load_json(path.name).items():
            more_seeds.setdefault(run, {}).update(rows)
    values = {}
    for run in first:
        rows = [first[run]] + list(more_seeds.get(run, {}).values())
        values[run] = {
            "val_loss": [row["history"]["val_loss"][-1] for row in rows],
            "repetition": [row["repetition"] for row in rows],
        }
    return values


def plot(path):
    base = baselines()
    runs = changes()
    panels = [
        ("val_loss", "val loss: 기준과의 차이 (위가 좋음)"),
        ("repetition", "repetition rate: 기준과의 차이 (위가 반복이 적음)"),
    ]
    labels = [label for _, label, _ in CHANGES]
    colors = ["dimgray"] * 2 + ["tab:green"]
    figure, axes = plt.subplots(2, 1, figsize=(8, 8.4))
    band_handle = Patch(color="lightgray", label="기준 seed 4개가 나온 범위")
    range_handle = Line2D(
        [], [], color="black", linewidth=1.5, label="이 설정 seed 4개가 나온 범위"
    )
    for axis, (key, title) in zip(axes, panels, strict=True):
        deltas = []
        for x, (run, _, baseline) in enumerate(CHANGES):
            base_seeds = base[baseline][key]
            base_mean = mean(base_seeds)
            low = min(base_seeds) - base_mean
            high = max(base_seeds) - base_mean
            axis.bar(x, high - low, bottom=low, width=0.9, color="lightgray", zorder=1)
            run_seeds = runs[run][key]
            axis.vlines(
                x,
                min(run_seeds) - base_mean,
                max(run_seeds) - base_mean,
                color="black",
                linewidth=1.5,
                zorder=5,
            )
            deltas.append(mean(run_seeds) - base_mean)
        axis.bar(range(len(CHANGES)), deltas, color=colors, width=0.6, zorder=3)
        for x, delta in enumerate(deltas):
            axis.annotate(
                f"{delta:+.2f}",
                (x + 0.32, delta),
                ha="left",
                va="center",
                fontsize=10,
            )
        axis.axhline(0, color="black", linewidth=1, zorder=4)
        axis.set_xticks(range(len(CHANGES)), labels, fontsize=9.5)
        axis.set_title(title, loc="left", fontsize=11)
        axis.grid(axis="y", alpha=0.3, zorder=0)
        # Bars pin the axis to their bottom edge; without this the B band touches the frame.
        axis.use_sticky_edges = False
        axis.margins(y=0.15)
        # Inverted so that the better side (lower val loss, less repetition) is up.
        axis.invert_yaxis()
    axes[0].legend(handles=[band_handle, range_handle], loc="upper left", fontsize=9)
    figure.text(
        0.01,
        0.01,
        "막대 = seed 평균 − 기준의 seed 평균.\n"
        "기준(0): 회색 막대는 A(10만 자, 20 epoch, dropout 0.1), 초록 막대는 B(138만 자, 5 epoch).",
        fontsize=9,
        color="gray",
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(FIGURES_DIR / "ablation_vs_baseline.png")
