"""Do models trained with more dropout raise the probability of repeating a sentence faster?
(experiments/logs/2026-12-10-dropout-randomness.md, self-reinforcement)

Self-reinforcement (Xu et al., NeurIPS 2022, "Learning to Break the Loop"): once a sentence is
in the context, a language model gives a higher probability to writing it again, and the more
times it is repeated, the higher that probability gets.

For each of 100 short val reviews (6 to 12 tokens, a newline included), the review's tokens are
repeated 5 times, back to back, and fed to the model in one pass (no sampling). For each
repetition k = 1..5 the measure is the mean probability the model gives to the review's own
tokens, the first token of each repetition left out. k = 1 is the first time the model sees
the sentence; a rise from k = 1 to k = 5 is self-reinforcement.

Models: A setting (100,000 chars, 20 epochs) at dropout 0, 0.05, 0.1, 0.2, 0.3, training seeds
42, 1, 2, 3 (20 checkpoints). Trains nothing.

    python experiments/self_reinforcement.py

Writes experiments/results/self_reinforcement.json and
experiments/figures/self_reinforcement.png.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from light_more_training import LIGHT_CONFIG, LIGHT_DATA, RESULTS_DIR, ROOT, BPETokenizer  # noqa: E402
from problem3_repetition import load_model, mean  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]

FIGURES_DIR = ROOT / "experiments" / "figures"
SENTENCES = 100
MIN_TOKENS = 6
MAX_TOKENS = 12
REPEATS = 5
SEEDS = [42, 1, 2, 3]
RATES = [0.0, 0.05, 0.1, 0.2, 0.3]
RATE_NAMES = {
    0.0: "dropout_0",
    0.05: "dropout_0.05",
    0.1: "A",
    0.2: "dropout_0.2",
    0.3: "dropout_0.3",
}

state = {}


def checkpoint_name(rate, seed):
    name = RATE_NAMES[rate]
    if seed == 42:
        return f"exp_light_{name}.pth"
    else:
        return f"exp_light_{name}_seed{seed}.pth"


def sentence_units(tokenizer):
    """Token ids of the first SENTENCES val reviews whose review + newline has 6 to 12 tokens."""
    units = []
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    for line in val_text.splitlines():
        ids = tokenizer.encode(line + "\n")
        if MIN_TOKENS <= len(ids) <= MAX_TOKENS:
            units.append(ids)
        if len(units) == SENTENCES:
            break
    return units


def setup():
    torch.set_num_threads(1)
    tokenizer = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(
        ROOT / LIGHT_DATA["vocab_path"]
    )
    state["units"] = sentence_units(tokenizer)


def probability_per_repeat(model, unit):
    """Mean probability of the unit's tokens (first token left out) at each repetition."""
    length = len(unit)
    sequence = torch.tensor([unit * REPEATS])
    assert sequence.shape[1] <= LIGHT_CONFIG["context_length"]
    with torch.no_grad():
        probabilities = torch.softmax(model(sequence[:, :-1]), dim=-1)[0]
    # probabilities[j - 1] is the distribution for the token at position j.
    token_probabilities = probabilities.gather(1, sequence[0, 1:].unsqueeze(1)).squeeze(1)
    per_repeat = []
    for repeat in range(REPEATS):
        positions = range(repeat * length + 1, (repeat + 1) * length)
        per_repeat.append(mean([token_probabilities[j - 1].item() for j in positions]))
    return per_repeat


def measure(job):
    (rate, seed) = job
    model = load_model(checkpoint_name(rate, seed))
    rows = [probability_per_repeat(model, unit) for unit in state["units"]]
    return (rate, seed, [mean([row[k] for row in rows]) for k in range(REPEATS)])


def plot(results, path):
    figure, axis = plt.subplots(figsize=(8, 4.6))
    colors = plt.get_cmap("viridis")
    repeats = list(range(1, REPEATS + 1))
    for index, rate in enumerate(RATES):
        by_seed = list(results[str(rate)].values())
        means = [mean([curve[k] for curve in by_seed]) for k in range(REPEATS)]
        low = [min(curve[k] for curve in by_seed) for k in range(REPEATS)]
        high = [max(curve[k] for curve in by_seed) for k in range(REPEATS)]
        color = colors(index / (len(RATES) - 1))
        label = "dropout 0.1 (기준 A)" if rate == 0.1 else f"dropout {rate:g}"
        axis.fill_between(repeats, low, high, color=color, alpha=0.2, linewidth=0)
        axis.plot(repeats, means, color=color, marker="o", label=label)
    axis.set_xticks(repeats, ["처음", "2번째", "3번째", "4번째", "5번째"])
    axis.set_xlabel("같은 리뷰가 몇 번째로 나오는가")
    axis.set_ylabel("그 리뷰의 token에 준 확률 (평균)")
    axis.set_ylim(0, 1)
    axis.grid(alpha=0.3)
    axis.legend(fontsize=9, loc="upper left")
    axis.set_title("같은 리뷰를 다시 쓸 확률, 리뷰 100개, A 설정 seed 4개", loc="left", fontsize=11)
    figure.text(
        0.01, 0.01, "선 = seed 4개 평균, 띠 = seed 4개가 나온 범위.", fontsize=9, color="gray"
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    jobs = [(rate, seed) for rate in RATES for seed in SEEDS]
    results = {}
    with Pool(10, initializer=setup) as pool:
        for rate, seed, curve in pool.imap_unordered(measure, jobs):
            results.setdefault(str(rate), {})[str(seed)] = curve
    results = {
        str(rate): {str(seed): results[str(rate)][str(seed)] for seed in SEEDS} for rate in RATES
    }
    (RESULTS_DIR / "self_reinforcement.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot(results, FIGURES_DIR / "self_reinforcement.png")


if __name__ == "__main__":
    main()
