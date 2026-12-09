"""Figures for Problem 1, broken characters (experiments/logs/2026-12-09-problem1-v1.md).

Reads the vocabularies and results that problem1_fragments.py and problem1_vocab_sweep.py
saved. It trains nothing.

    problem1_sentence.png      the question split by each tokenizer; each token decoded alone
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
from matplotlib.patches import Rectangle  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from problem1_fragments import (  # noqa: E402
    KOGPT2_PATH,
    QUESTION,
    RESULTS_DIR,
    ROOT,
    BPETokenizer,
    encode_bpe,
)

FIGURES_DIR = ROOT / "experiments" / "figures"
# NanumGothic has no U+FFFD (the replacement character); DejaVu Sans draws it.
plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]
BROKEN_COLOR = "tab:red"
ROWS = [
    # (label, vocabulary file or None for KoGPT2)
    ("Light\n1,000 · 10만 자", "1k_100k"),
    ("vocab size를 3배\n3,000 · 10만 자", "3k_100k"),
    ("tokenizer용 dataset을 늘림\n1,000 · 138만 자", "1k_1.38M"),
    ("KoGPT2\n51,200", None),
]


def tokens_decoded_alone(vocab_name):
    if vocab_name is None:
        tokens = Tokenizer.from_file(str(KOGPT2_PATH)).encode(QUESTION).tokens
        return [token.replace("▁", " ") for token in tokens]
    tokenizer = BPETokenizer().load(ROOT / "data" / f"nsmc_bpe_vocab_{vocab_name}.json")
    return [
        tokenizer.id_to_token[i].decode("utf-8", errors="replace")
        for i in encode_bpe(tokenizer, QUESTION)
    ]


def plot_sentence(path):
    figure, axis = plt.subplots(figsize=(12, 4.2))
    axis.set_xlim(0, 21)
    axis.set_ylim(len(ROWS), 0.05)
    axis.axis("off")
    for row, (label, vocab_name) in enumerate(ROWS):
        tokens = tokens_decoded_alone(vocab_name)
        axis.text(-0.2, row + 0.5, label, ha="right", va="center", fontsize=11)
        x = 0.0
        for token in tokens:
            width = max(0.6, 0.55 * len(token.strip() or " ") + 0.25)
            broken = "\ufffd" in token
            axis.add_patch(
                Rectangle(
                    (x, row + 0.15),
                    width,
                    0.7,
                    fill=broken,
                    facecolor=BROKEN_COLOR if broken else "none",
                    alpha=0.25 if broken else 1,
                    edgecolor="gray",
                )
            )
            axis.text(
                x + width / 2,
                row + 0.5,
                token.strip() or "␣",
                ha="center",
                va="center",
                fontsize=14,
                color=BROKEN_COLOR if broken else "black",
            )
            x += width + 0.08
        axis.text(
            x + 0.3, row + 0.5, f"token {len(tokens)}개", va="center", fontsize=10, color="gray"
        )
    axis.set_title(
        f'"{QUESTION}"를 tokenizer별로 쪼갠 token (한 칸 = token 하나, 각 token을 따로 글자로 바꿈)',
        fontsize=12,
        loc="left",
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_broken_share(fragments, path):
    names = ["1k_100k", "3k_100k", "1k_1.38M"]
    shares = [fragments["runs"][name]["val"]["split_share"] for name in names]
    labels = [label for label, vocab_name in ROWS if vocab_name in names]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    bars = axis.bar(labels, shares, color=["tab:gray", "tab:blue", "tab:gray"], width=0.55)
    for bar, share in zip(bars, shares, strict=True):
        axis.text(bar.get_x() + bar.get_width() / 2, share + 0.003, f"{share:.3f}", ha="center")
    axis.set_ylabel("깨진 글자의 비율")
    axis.set_ylim(0, 0.2)
    axis.set_title("학습에 쓰지 않은 리뷰 9.6만 자에서 깨진 글자의 비율", loc="left")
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
    axis.set_ylabel("깨진 글자의 비율")
    axis.set_ylim(bottom=0)
    axis.set_title("vocab size별, 학습에 쓰지 않은 리뷰 9.6만 자에서 깨진 글자의 비율", loc="left")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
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


if __name__ == "__main__":
    main()
