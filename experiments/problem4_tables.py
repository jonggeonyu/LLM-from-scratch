"""Tables and a figure for Problem 4 (experiments/logs/2026-12-08-my-hypotheses-v2.md).

Reads the saved results of light_more_training.py and seed_noise.py. It trains nothing.

Run from the repository root (a few seconds):

    python experiments/problem4_tables.py

Writes experiments/results/problem4_loss.md and experiments/figures/problem4_A_epochs.png.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "experiments" / "results"
FIGURES_DIR = ROOT / "experiments" / "figures"
MATCHED_TOKENS = 409_600
LATER_MATCHED_TOKENS = 1_228_800


def load_json(name):
    path = RESULTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


def points_of(history):
    """(tokens_seen, train_loss, val_loss) per evaluation. Results saved before 2026-12-09
    may hold the final evaluation twice at the same tokens_seen; the later value wins."""
    points = []
    for tokens, train_loss, val_loss in zip(
        history["tokens_seen"], history["train_loss"], history["val_loss"], strict=True
    ):
        new_point = (tokens, train_loss, val_loss)
        if points and points[-1][0] == tokens:
            points[-1] = new_point
        else:
            points.append(new_point)
    return points


def point_at(history, tokens_wanted):
    for point in points_of(history):
        if point[0] == tokens_wanted:
            return point
    raise ValueError(f"no evaluation at {tokens_wanted:,} tokens seen")


def loss_cells(train_loss, val_loss):
    gap = val_loss - train_loss
    return f"{train_loss:.3f} | {val_loss:.3f} | {gap:.3f}"


def seed_table(seed_runs):
    lines = ["| seed | train loss | val loss | `val_loss - train_loss` |", "|---|---:|---:|---:|"]
    finals = []
    for run in seed_runs.values():
        (_, train_loss, val_loss) = points_of(run["history"])[-1]
        finals.append((train_loss, val_loss, val_loss - train_loss))
        lines.append(f"| {run['seed']} | {loss_cells(train_loss, val_loss)} |")
    spreads = []
    for column in range(3):
        values = [final[column] for final in finals]
        spreads.append(max(values) - min(values))
    lines.append(
        f"| 흔들림 폭 (최대 − 최소) | {spreads[0]:.3f} | {spreads[1]:.3f} | {spreads[2]:.3f} |"
    )
    return lines


def epoch_points(run):
    tokens_per_epoch = run["history"]["tokens_seen"][-1] / run["epochs"]
    rows = []
    for tokens, train_loss, val_loss in points_of(run["history"]):
        rows.append((tokens / tokens_per_epoch, tokens, train_loss, val_loss))
    return rows


def write_markdown(runs, seed_runs, path):
    lines = [
        "# Problem 4 loss 결과 (base, A, B, seed 흔들림)",
        "",
        "`experiments/problem4_tables.py`가 `light_more_training.json`과 `seed_noise.json`에서 만든 표다.",
        "가설과 설계: `experiments/logs/2026-12-08-my-hypotheses-v2.md`.",
        "",
        "## 판정 기준: base를 seed만 바꿔 다시 돌린 흔들림 폭",
        "",
        "seed가 바꾸는 것: 처음 가중치, batch 순서, dropout이 끄는 자리. 데이터, 사전, 모델 크기, epoch는 같다.",
        '이 폭보다 작은 차이는 "바뀌었다"로 치지 않는다.',
        "train loss는 학습 글에서 무작위 batch 20개로만 재서 val loss보다 더 흔들린다.",
        "",
    ]
    lines.extend(seed_table(seed_runs))
    lines.extend(
        [
            "",
            f"## 비교 시점 1: 같은 tokens seen ({MATCHED_TOKENS:,})",
            "",
            "A는 이 지점까지 base와 같은 run이라서 뺐다.",
            "",
            "| run | 이 지점의 epoch | train loss | val loss | `val_loss - train_loss` |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name in ["base", "B"]:
        run = runs[name]
        tokens_per_epoch = run["history"]["tokens_seen"][-1] / run["epochs"]
        (tokens, train_loss, val_loss) = point_at(run["history"], MATCHED_TOKENS)
        epoch = tokens / tokens_per_epoch
        lines.append(f"| {name} | {epoch:.2f} | {loss_cells(train_loss, val_loss)} |")
    lines.extend(
        [
            "",
            "## 비교 시점 2: 학습 끝",
            "",
            "| run | 학습 데이터 | epoch | tokens seen | train loss | val loss | `val_loss - train_loss` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, run in runs.items():
        (tokens, train_loss, val_loss) = points_of(run["history"])[-1]
        lines.append(
            f"| {name} | {run['train_chars']:,}자 | {run['epochs']} | {tokens:,} | "
            f"{loss_cells(train_loss, val_loss)} |"
        )
    rows = epoch_points(runs["A"])
    lines.extend(
        [
            "",
            "A와 B를 같은 읽은 양에서 비교 (선: seed 4개 평균, 띠: seed 범위, A가 끝나는 곳까지):",
            "",
            "![A vs B val loss](../figures/problem4_A_vs_B_val.png)",
            "",
            "![A vs B gap](../figures/problem4_A_vs_B_gap.png)",
            "",
            "A의 10 epoch 이후 확대 (seed 4개):",
            "",
            "![A zoom](../figures/problem4_A_zoom.png)",
            "",
            "## A의 epoch별 곡선 (10만 자, 20 epoch)",
            "",
            "200 step(1.25 epoch)마다 쟀다.",
            "",
            "![A epoch curve](../figures/problem4_A_epochs.png)",
            "",
            "| epoch | tokens seen | train loss | val loss | `val_loss - train_loss` |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for epoch, tokens, train_loss, val_loss in rows:
        lines.append(f"| {epoch:.2f} | {tokens:,} | {loss_cells(train_loss, val_loss)} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_A_epochs(runs, path):
    rows = epoch_points(runs["A"])
    epochs = [row[0] for row in rows]
    train_losses = [row[2] for row in rows]
    val_losses = [row[3] for row in rows]
    gaps = [val - train for (val, train) in zip(val_losses, train_losses, strict=True)]
    last_epoch = epochs[-1]

    (figure, (loss_axis, gap_axis)) = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    loss_axis.plot(epochs, train_losses, marker="o", linestyle="--", label="train loss")
    loss_axis.plot(epochs, val_losses, marker="o", label="val loss")
    loss_axis.set_ylabel("loss")
    loss_axis.set_title("A: 100,000 chars, 20 epochs, seed 42")
    loss_axis.legend(loc="lower left")

    gap_axis.plot(epochs, gaps, marker="o", color="tab:red")
    gap_axis.axhline(0, color="gray", linewidth=0.8)
    gap_axis.set_xlabel("epoch")
    gap_axis.set_ylabel("val loss - train loss")
    gap_axis.set_xlim(0.5, last_epoch + 0.5)

    figure.tight_layout()
    figure.savefig(path, dpi=120)


def seed_curves(runs, seed_histories, name):
    """Points per training seed for one setting: seed 42 plus seeds 1, 2, 3."""
    curves = {"42": points_of(runs[name]["history"])}
    for seed, row in seed_histories[name].items():
        curves[seed] = points_of(row["history"])
    return curves


def band(curves, value_index):
    """(tokens, low, mean, high) at each evaluation shared by every seed."""
    seed_points = list(curves.values())
    rows = []
    for index in range(len(seed_points[0])):
        values = [points[index][value_index] for points in seed_points]
        tokens = seed_points[0][index][0]
        rows.append((tokens, min(values), sum(values) / len(values), max(values)))
    return rows


def plot_A_zoom(runs, seed_histories, path):
    curves = seed_curves(runs, seed_histories, "A")
    tokens_per_epoch = runs["A"]["history"]["tokens_seen"][-1] / runs["A"]["epochs"]
    rows = [row for row in band(curves, 2) if row[0] / tokens_per_epoch >= 10]
    epochs = [row[0] / tokens_per_epoch for row in rows]
    means = [row[2] for row in rows]
    (final_low, final_high) = (rows[-1][1], rows[-1][3])

    (figure, axis) = plt.subplots(figsize=(8, 4.2))
    axis.axhspan(
        final_low,
        final_high,
        color="gray",
        alpha=0.2,
        label=f"seed spread at epoch 20 ({final_low:.3f}–{final_high:.3f})",
    )
    axis.plot(epochs, means, marker="o", color="tab:orange", label="mean of 4 training seeds")
    for epoch, mean_value in zip(epochs, means, strict=True):
        axis.annotate(
            f"{mean_value:.3f}",
            xy=(epoch, mean_value),
            xytext=(0, 8),
            textcoords="offset points",
            fontsize=7,
            ha="center",
        )
    axis.set_xlabel("epoch")
    axis.set_ylabel("val loss")
    axis.set_title("A (100k chars): val loss from epoch 10, training seeds 42/1/2/3")
    axis.legend(loc="upper right", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=120)


def plot_A_vs_B(runs, seed_histories, value, path):
    """value "val": val loss. value "gap": val loss - train loss. Up to A's last token."""
    colors = {"A": "tab:orange", "B": "tab:green"}
    labels = {"A": "A: 100k chars", "B": "B: 1.38M chars"}
    a_end = runs["A"]["history"]["tokens_seen"][-1]
    (figure, axis) = plt.subplots(figsize=(8, 4.2))
    widest_spread = 0.0
    drawn = {}
    for name in ["A", "B"]:
        curves = seed_curves(runs, seed_histories, name)
        if value == "val":
            rows = band(curves, 2)
        else:
            gap_curves = {}
            for seed, points in curves.items():
                gap_curves[seed] = [(t, 0.0, val - train) for (t, train, val) in points]
            rows = band(gap_curves, 2)
        rows = [row for row in rows if row[0] <= a_end]
        widest_spread = max(widest_spread, max(row[3] - row[1] for row in rows))
        tokens = [row[0] / 1e6 for row in rows]
        tokens_per_epoch = runs[name]["history"]["tokens_seen"][-1] / runs[name]["epochs"]
        drawn_epochs = rows[-1][0] / tokens_per_epoch
        label = f"{labels[name]}, {drawn_epochs:.3g} of {runs[name]['epochs']} epochs drawn"
        axis.plot(tokens, [row[2] for row in rows], color=colors[name], label=label)
        drawn[name] = rows
    axis.set_xlabel("tokens seen (millions)")
    note = f"mean of 4 training seeds; seed spread at most {widest_spread:.3f}"
    if value == "val":
        mark_split(axis, a_end / runs["A"]["epochs"], first_separated(drawn["A"], drawn["B"]))
        axis.set_ylabel("val loss")
        axis.set_title(f"val loss by tokens seen\n{note}")
    else:
        axis.axhline(0, color="gray", linewidth=0.8)
        axis.set_ylabel("val loss - train loss")
        axis.set_title(f"val loss - train loss by tokens seen\n{note}")
    axis.legend(loc="best", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=120)


def first_separated(rows_a, rows_b):
    """First tokens seen at which the seed ranges (low, high) of A and B do not overlap."""
    ranges_b = {row[0]: (row[1], row[3]) for row in rows_b}
    for tokens, low_a, _, high_a in rows_a:
        (low_b, high_b) = ranges_b[tokens]
        if high_b < low_a or high_a < low_b:
            return tokens
    raise ValueError("the seed ranges of A and B overlap at every evaluation")


def mark_split(axis, rereading_tokens, separated_tokens):
    """Two marks: where A starts reading its text again, where the seed ranges first part."""
    bottom = axis.get_ylim()[0]
    marks = [
        (rereading_tokens, "--", "A starts re-reading\n(epoch 2)"),
        (separated_tokens, ":", "seed ranges of A and B\nstop overlapping"),
    ]
    for tokens, style, text in marks:
        axis.axvline(tokens / 1e6, color="gray", linestyle=style, linewidth=1)
        axis.text(tokens / 1e6 + 0.015, bottom, text, va="bottom", fontsize=8, color="dimgray")


def main():
    runs = load_json("light_more_training.json")
    seed_runs = load_json("seed_noise.json")
    seed_histories = load_json("seed_histories.json")
    write_markdown(runs, seed_runs, RESULTS_DIR / "problem4_loss.md")
    plot_A_epochs(runs, FIGURES_DIR / "problem4_A_epochs.png")
    plot_A_zoom(runs, seed_histories, FIGURES_DIR / "problem4_A_zoom.png")
    plot_A_vs_B(runs, seed_histories, "val", FIGURES_DIR / "problem4_A_vs_B_val.png")
    plot_A_vs_B(runs, seed_histories, "gap", FIGURES_DIR / "problem4_A_vs_B_gap.png")


if __name__ == "__main__":
    main()
