"""Is the seed noise of the repetition rate caused by too few prompts?
(experiments/logs/2026-12-09-problem3-v3.md, "새 질문")

Uses the saved checkpoints only. It trains nothing. Greedy, 40 new tokens per prompt.
Prompts are the first 8 characters of val review lines that have at least 16 characters.
The first 20 of these are the 20 review prompts of problem3_repetition.py.

    20 prompts   the review prompts of the earlier measurement
    200 prompts  the first 200 review prompts

If the spread across the four base seeds shrinks a lot with 200 prompts, the earlier spread
came from the small prompt count. If it stays, the seeds really give different models.

Run from the repository root (about two minutes on CPU):

    python experiments/repetition_noise.py

Writes experiments/results/repetition_noise.json and experiments/results/repetition_noise.md.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from light_more_training import REVIEW_PROMPT_CHARS, ROOT, repetition_rate  # noqa: E402
from problem3_repetition import (  # noqa: E402
    LIGHT_DATA,
    RESULTS_DIR,
    RUN_CHECKPOINTS,
    SEED_CHECKPOINTS,
    BPETokenizer,
    greedy_with_top1,
    load_model,
    mean,
    spread,
)

PROMPT_COUNTS = [20, 200]


def many_review_prompts(val_text, count):
    prompts = []
    for line in val_text.splitlines():
        if len(line) >= 2 * REVIEW_PROMPT_CHARS:
            prompts.append(line[:REVIEW_PROMPT_CHARS])
        if len(prompts) == count:
            break
    return prompts


def repetition_per_prompt(model, tokenizer, prompts):
    rates = []
    for prompt in prompts:
        (new_ids, _) = greedy_with_top1(model, tokenizer.encode(prompt))
        rates.append(repetition_rate(new_ids))
    return rates


def write_markdown(results, path):
    lines = [
        "# 반복률의 seed 흔들림: prompt 20개 대 200개",
        "",
        "`experiments/repetition_noise.py`가 저장된 checkpoint로 잰 값이다. greedy, 새 token 40개.",
        "예측과 질문: `experiments/logs/2026-12-09-problem3-v3.md`.",
        "prompt는 val 리뷰 첫머리만 쓴다(질문 4개는 뺐다). 20개는 200개의 앞 20개다.",
        "",
        "| 모델 | 반복률 (prompt 20개) | 반복률 (prompt 200개) |",
        "|---|---:|---:|",
    ]
    for name, row in results["models"].items():
        lines.append(f"| {name} | {row['20']:.3f} | {row['200']:.3f} |")
    for count in PROMPT_COUNTS:
        key = str(count)
        seed_values = []
        for name, row in results["models"].items():
            if name.startswith("base seed"):
                seed_values.append(row[key])
        results["spread"][key] = spread(seed_values)
    lines.append(
        f"| base seed 4개의 흔들림 폭 (최대 − 최소) | {results['spread']['20']:.3f} | "
        f"{results['spread']['200']:.3f} |"
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    tokenizer = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(
        ROOT / LIGHT_DATA["vocab_path"]
    )
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    prompts = many_review_prompts(val_text, max(PROMPT_COUNTS))

    checkpoints = {}
    for seed, checkpoint_name in SEED_CHECKPOINTS.items():
        checkpoints[f"base seed {seed}"] = checkpoint_name
    checkpoints["A (epoch 20, seed 42)"] = RUN_CHECKPOINTS["A"]
    checkpoints["B (138만 자, seed 42)"] = RUN_CHECKPOINTS["B"]

    results = {"models": {}, "per_prompt": {}, "spread": {}}
    for name, checkpoint_name in checkpoints.items():
        rates = repetition_per_prompt(load_model(checkpoint_name), tokenizer, prompts)
        results["per_prompt"][name] = rates
        row = {}
        for count in PROMPT_COUNTS:
            row[str(count)] = mean(rates[:count])
        results["models"][name] = row

    write_markdown(results, RESULTS_DIR / "repetition_noise.md")
    json_path = RESULTS_DIR / "repetition_noise.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
