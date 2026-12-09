"""README figure for dropout in the ablation study (experiments/logs/2026-12-09-parts-and-size.md).

Two panels on one x axis, dropout 0, 0.1 (A) and 0.3, all with the A setting (100,000 chars,
20 epochs): val loss on top, repetition rate below. The line joins the seed means; the shaded
band spans the four seeds at each dropout. It reads saved results only.

    python experiments/dropout_figure.py

Writes experiments/figures/ablation_dropout.png.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from ablation_figure import FIGURES_DIR, baselines, changes, mean  # noqa: E402

plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]

RATES = [0.0, 0.1, 0.3]


def per_rate():
    """{key: [seed values at dropout 0, 0.1, 0.3]} for val_loss and repetition."""
    runs = changes()
    a = baselines()["A"]
    return {
        key: [runs["dropout_0"][key], a[key], runs["dropout_0.3"][key]]
        for key in ("val_loss", "repetition")
    }


def plot(path):
    values = per_rate()
    panels = [
        ("val_loss", "val loss (위가 좋음)", "tab:blue"),
        ("repetition", "repetition rate (위가 반복이 적음)", "tab:orange"),
    ]
    figure, axes = plt.subplots(2, 1, figsize=(8, 7.4), sharex=True)
    for axis, (key, title, color) in zip(axes, panels, strict=True):
        seeds = values[key]
        means = [mean(rate_seeds) for rate_seeds in seeds]
        axis.fill_between(
            RATES,
            [min(rate_seeds) for rate_seeds in seeds],
            [max(rate_seeds) for rate_seeds in seeds],
            color=color,
            alpha=0.2,
            linewidth=0,
            label="seed 4개가 나온 범위",
        )
        axis.plot(RATES, means, color=color, marker="o", label="seed 4개 평균")
        for rate, value in zip(RATES, means, strict=True):
            axis.annotate(
                f"{value:.3f}",
                (rate, value),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=10,
            )
        axis.set_title(title, loc="left", fontsize=11)
        axis.grid(alpha=0.3)
        axis.margins(y=0.15)
        # Inverted so that the better side (lower val loss, less repetition) is up.
        axis.invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=9)
    axes[1].set_xticks(RATES, ["0", "0.1\n(기준 A)", "0.3"])
    axes[1].set_xlabel("dropout 비율 (학습할 때 지우는 값의 비율)")
    figure.text(
        0.01,
        0.01,
        "모두 A 설정: 10만 자, 20 epoch. 생성할 때는 dropout이 꺼져 있다.",
        fontsize=9,
        color="gray",
    )
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    plot(FIGURES_DIR / "ablation_dropout.png")
