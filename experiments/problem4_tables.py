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


def load_json(name):
    path = RESULTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


def points_of(history):
    """(tokens_seen, train_loss, val_loss) per evaluation; the final evaluation replaces a
    step evaluation at the same tokens_seen."""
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
    lowest_val = min(row[3] for row in rows)
    lines.extend(
        [
            "",
            "## A의 epoch별 곡선 (10만 자, 20 epoch)",
            "",
            "200 step(1.25 epoch)마다 쟀다. ★는 val loss가 가장 낮은 지점이다.",
            "",
            "![A epoch curve](../figures/problem4_A_epochs.png)",
            "",
            "| epoch | tokens seen | train loss | val loss | `val_loss - train_loss` |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for epoch, tokens, train_loss, val_loss in rows:
        if val_loss == lowest_val:
            mark = " ★"
        else:
            mark = ""
        lines.append(f"| {epoch:.2f}{mark} | {tokens:,} | {loss_cells(train_loss, val_loss)} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_A_epochs(runs, seed_runs, path):
    rows = epoch_points(runs["A"])
    epochs = [row[0] for row in rows]
    train_losses = [row[2] for row in rows]
    val_losses = [row[3] for row in rows]
    gaps = [val - train for (val, train) in zip(val_losses, train_losses, strict=True)]
    lowest_index = val_losses.index(min(val_losses))

    seed_val_losses = [points_of(run["history"])[-1][2] for run in seed_runs.values()]
    base_epochs = runs["base"]["epochs"]

    (figure, (loss_axis, gap_axis)) = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    loss_axis.plot(epochs, train_losses, marker="o", linestyle="--", label="train loss")
    loss_axis.plot(epochs, val_losses, marker="o", label="val loss")
    loss_axis.vlines(
        base_epochs,
        min(seed_val_losses),
        max(seed_val_losses),
        color="black",
        linewidth=4,
        label="base val loss, seeds 42/1/2/3",
    )
    loss_axis.axvline(epochs[lowest_index], color="gray", linestyle=":", label="lowest val loss")
    loss_axis.set_ylabel("loss")
    loss_axis.set_title("A: 100,000 chars, 20 epochs")
    loss_axis.legend()

    gap_axis.plot(epochs, gaps, marker="o", color="tab:red")
    gap_axis.axhline(0, color="gray", linewidth=0.8)
    gap_axis.axvline(epochs[lowest_index], color="gray", linestyle=":")
    gap_axis.set_xlabel("epoch")
    gap_axis.set_ylabel("val loss - train loss")

    figure.tight_layout()
    figure.savefig(path, dpi=120)


def main():
    runs = load_json("light_more_training.json")
    seed_runs = load_json("seed_noise.json")
    write_markdown(runs, seed_runs, RESULTS_DIR / "problem4_loss.md")
    plot_A_epochs(runs, seed_runs, FIGURES_DIR / "problem4_A_epochs.png")


if __name__ == "__main__":
    main()
