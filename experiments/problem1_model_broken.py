"""Does more training make the model print fewer broken characters? (Problem 1, model side)

experiments/logs/2026-12-09-problem1-v1.md, section "모델 쪽". All models share the Light
tokenizer (1,000 entries), so only the amount of model training changes:

    base  first 100,000 chars, 5 epochs
    A     first 100,000 chars, 20 epochs
    B     all 1,378,687 chars, 5 epochs
    C     all 1,378,687 chars, stopped at A's tokens seen (equal_tokens.py)

Each setting has four training seeds (42, 1, 2, 3). Uses the saved checkpoints only; it trains
nothing. For each model: greedy, 40 new tokens, the first 200 val review prompts (the same
prompts as epoch_seeds.py). Measure: the share of U+FFFD among the new characters, per prompt,
then the mean over prompts.

Run from the repository root (one process per model, about 5 minutes on CPU):

    python experiments/problem1_model_broken.py

Writes experiments/results/problem1_model_broken.json and .md.
"""

import json
from multiprocessing import Pool
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from problem3_repetition import (  # noqa: E402
    LIGHT_DATA,
    RESULTS_DIR,
    ROOT,
    SEED_CHECKPOINTS,
    BPETokenizer,
    broken_share,
    greedy_with_top1,
    load_model,
    mean,
)
from repetition_noise import many_review_prompts  # noqa: E402

PROMPT_COUNT = 200
CHECKPOINTS = {
    "base": {str(seed): name for seed, name in SEED_CHECKPOINTS.items()},
    "A": {"42": "exp_light_A.pth", **{str(s): f"exp_light_A_seed{s}.pth" for s in [1, 2, 3]}},
    "B": {"42": "exp_light_B.pth", **{str(s): f"exp_light_B_seed{s}.pth" for s in [1, 2, 3]}},
    "C": {str(s): f"exp_light_C_seed{s}.pth" for s in [42, 1, 2, 3]},
}


def write_markdown(results, path):
    lines = [
        "# tokens seen에 따른 출력의 broken character 비율 (Problem 1, 모델 쪽)",
        "",
        "`experiments/problem1_model_broken.py`가 잰 값이다. 모두 Light tokenizer(vocab size 1,000).",
        "greedy, 새 token 40개, 학습에 쓰지 않은 리뷰(val) 첫머리 prompt 200개.",
        "broken character 비율: 새로 나온 글자 중 `�`의 비율, prompt별로 잰 뒤 평균.",
        "base: 10만 자 5 epoch, A: 10만 자 20 epoch, B: 138만 자 5 epoch, C: 138만 자, tokens seen은 A와 같음.",
        "",
        "fragment token 비율: 새로 나온 token 중 fragment token의 비율.",
        "",
        "| 설정 | seed | broken character 비율 | `�`가 하나라도 나온 prompt | fragment token 비율 |",
        "|---|---|---:|---:|---:|",
    ]
    for group, seeds in results.items():
        for seed, row in seeds.items():
            lines.append(
                f"| {group} | {seed} | {row['broken_share']:.3f} "
                f"| {row['prompts_with_broken']}/{PROMPT_COUNT} | {row['fragment_token_share']:.3f} |"
            )
    lines.extend(
        [
            "",
            "| 설정 | broken character 범위 | 평균 | fragment token 범위 | 평균 |",
            "|---|---|---:|---|---:|",
        ]
    )
    for group, seeds in results.items():
        broken = [row["broken_share"] for row in seeds.values()]
        fragments = [row["fragment_token_share"] for row in seeds.values()]
        lines.append(
            f"| {group} | {min(broken):.3f}–{max(broken):.3f} | {mean(broken):.3f} "
            f"| {min(fragments):.3f}–{max(fragments):.3f} | {mean(fragments):.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def is_fragment(token_bytes):
    """True if the token alone is not valid UTF-8 (it holds part of a character)."""
    try:
        token_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def measure_one(job):
    """One model in its own process, single-threaded so 12 processes share the CPU."""
    group, seed, checkpoint = job
    torch.set_num_threads(1)
    tokenizer = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(
        ROOT / LIGHT_DATA["vocab_path"]
    )
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    model = load_model(checkpoint)
    shares = []
    fragment_shares = []
    for prompt in many_review_prompts(val_text, PROMPT_COUNT):
        new_ids, _ = greedy_with_top1(model, tokenizer.encode(prompt))
        shares.append(broken_share(tokenizer.decode(new_ids)))
        fragments = sum(1 for i in new_ids if is_fragment(tokenizer.id_to_token[i]))
        fragment_shares.append(fragments / len(new_ids))
    print(f"{group} seed {seed}: {mean(shares):.3f}", flush=True)
    return (
        group,
        seed,
        {
            "broken_share": mean(shares),
            "prompts_with_broken": sum(1 for share in shares if share > 0),
            "fragment_token_share": mean(fragment_shares),
            "per_prompt": shares,
        },
    )


def main():
    jobs = [
        (group, seed, checkpoint)
        for group, seeds in CHECKPOINTS.items()
        for seed, checkpoint in seeds.items()
    ]
    with Pool(len(jobs)) as pool:
        measured = pool.map(measure_one, jobs)
    results = {group: {} for group in CHECKPOINTS}
    for group, seed, row in measured:
        results[group][seed] = row
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "problem1_model_broken.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_markdown(results, RESULTS_DIR / "problem1_model_broken.md")


if __name__ == "__main__":
    main()
