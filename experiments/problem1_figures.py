"""Figures for Problem 1, broken characters (experiments/logs/2026-12-09-problem1-v1.md).

Reads the vocabularies and results that problem1_fragments.py and problem1_vocab_sweep.py
saved. It trains nothing.

    problem1_sentence.png      the question split at each vocab size of problem1_vocab_sweep.png
                               (vocabularies from the first 100,000 chars); each token decoded alone
    problem1_broken_share.png  broken-character share on the val reviews, three own tokenizers
    problem1_vocab_sweep.png   broken-character share per vocabulary size, two texts

Run from the repository root (a few seconds):

    python experiments/problem1_figures.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from problem1_fragments import (  # noqa: E402
    QUESTION,
    RESULTS_DIR,
    ROOT,
    BPETokenizer,
    bpe_token_spans,
    char_status,
    encode_bpe,
)
from problem1_vocab_sweep import SIZES, cut  # noqa: E402

FIGURES_DIR = ROOT / "experiments" / "figures"
# NanumGothic has no U+FFFD (the replacement character); DejaVu Sans draws it.
plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]
BROKEN_COLOR = "tab:red"
BAR_ROWS = [
    # (label, vocabulary file)
    ("Light\n1,000 · 10만 자", "1k_100k"),
    ("vocab size를 3배\n3,000 · 10만 자", "3k_100k"),
    ("tokenizer용 dataset을 늘림\n1,000 · 138만 자", "1k_1.38M"),
]


def sentence_row(tokenizer):
    """Tokens of QUESTION, each decoded alone, and the number of broken characters."""
    tokens = [
        tokenizer.id_to_token[i].decode("utf-8", errors="replace")
        for i in encode_bpe(tokenizer, QUESTION)
    ]
    status = char_status(QUESTION, bpe_token_spans(tokenizer, QUESTION))
    return tokens, sum(1 for s in status.values() if s == "split")


def plot_sentence(path):
    largest = BPETokenizer().load(ROOT / "data" / "nsmc_bpe_vocab_5k_100k.json")
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.axis("off")
    right_edge = 0.0
    for row, size in enumerate(SIZES):
        tokens, broken_chars = sentence_row(cut(largest, size))
        label = f"{size:,}" + (" (Light)" if size == 1000 else "")
        axis.text(-0.4, row, label, ha="right", va="center", fontsize=11)
        x = 0.0
        for token in tokens:
            if token.startswith(" "):
                x += 0.5
            text = token.strip()
            if not text:
                continue
            width = 0.85 * len(text) + 0.15
            broken = "\ufffd" in text
            axis.add_patch(
                Rectangle(
                    (x, row - 0.32),
                    width,
                    0.64,
                    facecolor=to_rgba(BROKEN_COLOR, 0.25) if broken else "white",
                    edgecolor="lightgray",
                )
            )
            for k, ch in enumerate(text):
                axis.text(
                    x + 0.075 + 0.85 * (k + 0.5),
                    row,
                    ch,
                    ha="center",
                    va="center",
                    fontsize=12,
                    color=BROKEN_COLOR if ch == "\ufffd" else "black",
                )
            x += width + 0.18
        axis.text(
            x + 0.4,
            row,
            f"multi-token character {broken_chars}자",
            va="center",
            fontsize=10,
            color="gray",
        )
        right_edge = max(right_edge, x + 3.2)
    axis.set_xlim(0, right_edge)
    axis.set_ylim(len(SIZES) - 0.5, -0.6)
    axis.text(-0.4, -0.55, "vocab size", ha="right", va="center", fontsize=10, color="gray")
    axis.set_title(f'vocab size별로 쪼갠 질문 "{QUESTION}"', loc="left")
    figure.text(
        0.01,
        0.01,
        "칸 하나 = token 하나. 빨간 칸 = fragment token(따로 풀면 �). 10만 자로 만든 vocab.",
        fontsize=9,
        color="gray",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_broken_share(fragments, path):
    names = [vocab_name for _, vocab_name in BAR_ROWS]
    shares = [fragments["runs"][name]["val"]["split_share"] for name in names]
    labels = [label for label, _ in BAR_ROWS]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    bars = axis.bar(labels, shares, color=["tab:gray", "tab:blue", "tab:gray"], width=0.55)
    for bar, share in zip(bars, shares, strict=True):
        axis.text(bar.get_x() + bar.get_width() / 2, share + 0.003, f"{share:.3f}", ha="center")
    axis.set_ylabel("multi-token character 비율")
    axis.set_ylim(0, 0.2)
    axis.set_title("학습에 쓰지 않은 리뷰 9.6만 자의 multi-token character 비율", loc="left")
    kogpt2 = fragments["runs"]["KoGPT2"]["val"]
    figure.text(
        0.01,
        0.01,
        f"KoGPT2(vocab size 51,200): {kogpt2['not_whole_share']:.3f}, 남은 것은 대부분 <unk> ({kogpt2['unk']}자)",
        fontsize=9,
        color="gray",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_vocab_sweep(sweep, path):
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for text_name, label, color, marker in [
        ("100k", "10만 자로 만든 vocab", "tab:blue", "o"),
        ("1.38M", "138만 자로 만든 vocab", "tab:orange", "s"),
    ]:
        sizes = [int(size) for size in sweep[text_name]]
        shares = [row["share"] for row in sweep[text_name].values()]
        axis.plot(sizes, shares, marker=marker, color=color, label=label)
    axis.set_xscale("log")
    axis.set_xticks(sizes, [f"{size:,}" for size in sizes])
    axis.minorticks_off()
    axis.set_xlabel("vocab size (로그 눈금)")
    axis.set_ylabel("multi-token character 비율")
    axis.set_ylim(bottom=0)
    axis.set_title(
        "vocab size별, 학습에 쓰지 않은 리뷰 9.6만 자의 multi-token character 비율", loc="left"
    )
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def mean(values):
    return sum(values) / len(values)


def plot_model_broken(results, path):
    """Two panels, one dot per training seed: fragment tokens and broken characters."""
    groups = [
        ("base", "base\n10만 자\n5 epoch"),
        ("A", "A\n10만 자\n20 epoch"),
        ("C", "C\n138만 자\nA만큼 읽음"),
        ("B", "B\n138만 자\n5 epoch"),
    ]
    panels = [
        (
            "fragment_token_share",
            "fragment token 비율\n(모델이 낸 token 중 혼자서는 글자가 안 되는 token)",
        ),
        ("broken_share", "broken character 비율\n(모델이 낸 글자 중 화면에 찍힌 �)"),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for axis, (key, title) in zip(axes, panels, strict=True):
        for x, (group, _) in enumerate(groups):
            values = [row[key] for row in results[group].values()]
            axis.scatter([x] * len(values), values, color="tab:blue", alpha=0.7, zorder=3)
            axis.hlines(mean(values), x - 0.2, x + 0.2, color="black", linewidth=2, zorder=2)
        axis.set_xticks(range(len(groups)), [label for _, label in groups])
        axis.set_xlim(-0.5, len(groups) - 0.5)
        axis.set_ylim(bottom=0)
        axis.set_title(title, loc="left", fontsize=11)
        axis.grid(axis="y", alpha=0.3)
    figure.text(
        0.01,
        0.01,
        "점 = 학습 seed 하나(42, 1, 2, 3), 가로선 = 평균. C = 138만 자를 A와 같은 약 200만 자만큼만 읽음."
        " 모두 vocab size 1,000, greedy, prompt 200개.",
        fontsize=9,
        color="gray",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fragments = json.loads((RESULTS_DIR / "problem1_fragments.json").read_text(encoding="utf-8"))
    plot_sentence(FIGURES_DIR / "problem1_sentence.png")
    plot_broken_share(fragments, FIGURES_DIR / "problem1_broken_share.png")
    sweep_path = RESULTS_DIR / "problem1_vocab_sweep.json"
    if sweep_path.exists():
        sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
        if len(sweep) == 2:
            plot_vocab_sweep(sweep, FIGURES_DIR / "problem1_vocab_sweep.png")
    model_path = RESULTS_DIR / "problem1_model_broken.json"
    if model_path.exists():
        model_results = json.loads(model_path.read_text(encoding="utf-8"))
        plot_model_broken(model_results, FIGURES_DIR / "problem1_model_broken.png")


if __name__ == "__main__":
    main()
