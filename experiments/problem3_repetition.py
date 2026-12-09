"""Measurements for Problem 3, repetition (experiments/logs/2026-12-08-problem3-v2.md).

Uses the saved checkpoints only. It trains nothing. The vocabulary is fixed at 1,000 tokens.

    seed noise    greedy repetition of base trained with seeds 42, 1, 2, 3
    epoch, data   greedy repetition and mean top-1 probability of base, A, B
    temperature   base with temperature 0, 0.5, 1.0, 1.5 (no top-k), sampling seeds 0, 1, 2:
                  repetition and the share of broken characters (U+FFFD) in the new text

Run from the repository root (under a minute on CPU):

    python experiments/problem3_repetition.py

Writes experiments/results/problem3_repetition.json and experiments/results/problem3_repetition.md.
"""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bpe import BPETokenizer  # noqa: E402
from configs import LIGHT_CONFIG, LIGHT_DATA  # noqa: E402
from light_more_training import (  # noqa: E402
    NEW_TOKENS,
    QUESTIONS,
    RESULTS_DIR,
    repetition_rate,
    review_prompts,
)
from model import GPTModel  # noqa: E402
from train import generate, load_checkpoint  # noqa: E402

SEED_CHECKPOINTS = {
    42: "exp_light_base_seed42.pth",
    1: "exp_light_base_seed1.pth",
    2: "exp_light_base_seed2.pth",
    3: "exp_light_base_seed3.pth",
}
RUN_CHECKPOINTS = {"base": "exp_light_base.pth", "A": "exp_light_A.pth", "B": "exp_light_B.pth"}
TEMPERATURES = [0.0, 0.5, 1.0, 1.5]
SAMPLE_SEEDS = [0, 1, 2]
BROKEN_CHAR = "\ufffd"


def load_model(checkpoint_name):
    model = GPTModel(LIGHT_CONFIG)
    load_checkpoint(model, None, ROOT / "data" / checkpoint_name, "cpu")
    model.eval()
    return model


def greedy_with_top1(model, prompt_ids):
    """Greedy continuation, and the probability the model gave its top-1 token at each step."""
    context_length = LIGHT_CONFIG["context_length"]
    token_ids = torch.tensor([prompt_ids])
    top1_probabilities = []
    for _ in range(NEW_TOKENS):
        with torch.no_grad():
            logits = model(token_ids[:, -context_length:])
        last_logits = logits[:, -1, :]
        probabilities = torch.softmax(last_logits, dim=-1)
        (top1_probability, top1_id) = torch.max(probabilities, dim=-1, keepdim=True)
        top1_probabilities.append(top1_probability.item())
        token_ids = torch.cat((token_ids, top1_id), dim=1)
    new_ids = token_ids[0].tolist()[len(prompt_ids) :]
    return (new_ids, top1_probabilities)


def sampled(model, prompt_ids, temperature, sample_seed):
    torch.manual_seed(sample_seed)
    output_ids = generate(
        model,
        torch.tensor([prompt_ids]),
        NEW_TOKENS,
        LIGHT_CONFIG["context_length"],
        temperature=temperature,
        top_k=None,
    )
    return output_ids[0].tolist()[len(prompt_ids) :]


def broken_share(text):
    if len(text) == 0:
        return 0.0
    else:
        return text.count(BROKEN_CHAR) / len(text)


def mean(values):
    return sum(values) / len(values)


def measure_greedy(model, tokenizer, prompts):
    repetitions = []
    top1_means = []
    for prompt in prompts:
        (new_ids, top1_probabilities) = greedy_with_top1(model, tokenizer.encode(prompt))
        repetitions.append(repetition_rate(new_ids))
        top1_means.append(mean(top1_probabilities))
    return {"repetition": mean(repetitions), "top1_probability": mean(top1_means)}


def measure_temperature(model, tokenizer, prompts, temperature, sample_seed):
    repetitions = []
    broken_shares = []
    question_outputs = {}
    for prompt in prompts:
        prompt_ids = tokenizer.encode(prompt)
        if temperature == 0.0:
            (new_ids, _) = greedy_with_top1(model, prompt_ids)
        else:
            new_ids = sampled(model, prompt_ids, temperature, sample_seed)
        text = tokenizer.decode(new_ids)
        repetitions.append(repetition_rate(new_ids))
        broken_shares.append(broken_share(text))
        if prompt in QUESTIONS:
            question_outputs[prompt] = text
    return {
        "repetition": mean(repetitions),
        "broken_share": mean(broken_shares),
        "question_outputs": question_outputs,
    }


def spread(values):
    return max(values) - min(values)


def write_markdown(results, path):
    seed_rows = results["seed_noise"]
    lines = [
        "# Problem 3 반복률 측정 (사전 1,000개 고정)",
        "",
        "`experiments/problem3_repetition.py`가 저장된 checkpoint로 잰 값이다. 학습은 다시 하지 않았다.",
        "예측: `experiments/logs/2026-12-08-problem3-v2.md`. prompt 24개(질문 4개 + val 리뷰 첫머리 20개), 새 token 40개.",
        "",
        "- 반복률: 새 token을 3개씩 묶었을 때 앞에서 이미 나온 묶음의 비율, prompt 24개의 평균.",
        "- 1등 확률: greedy로 한 token씩 고를 때 1등 token에 준 확률, 40 step × 24 prompt의 평균.",
        "- 깨진 글자 비율: 새로 쓴 글에서 `�`의 비율. 40번째 token에서 끊긴 글자도 `�`로 센다.",
        "",
        "## 판정 기준: base를 seed만 바꿔 학습한 4개 (greedy)",
        "",
        "| 학습 seed | 반복률 | 1등 확률 |",
        "|---|---:|---:|",
    ]
    for seed, row in seed_rows.items():
        lines.append(f"| {seed} | {row['repetition']:.3f} | {row['top1_probability']:.3f} |")
    repetition_spread = spread([row["repetition"] for row in seed_rows.values()])
    top1_spread = spread([row["top1_probability"] for row in seed_rows.values()])
    lines.append(f"| 흔들림 폭 (최대 − 최소) | {repetition_spread:.3f} | {top1_spread:.3f} |")
    lines.extend(
        [
            "",
            "## 요인 1, 2: epoch와 dataset 크기 (greedy)",
            "",
            "| run | 학습 데이터 | epoch | 반복률 | 1등 확률 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    run_settings = {"base": ("10만 자", 5), "A": ("10만 자", 20), "B": ("138만 자", 5)}
    for name, row in results["runs"].items():
        (data_label, epochs) = run_settings[name]
        lines.append(
            f"| {name} | {data_label} | {epochs} | {row['repetition']:.3f} | "
            f"{row['top1_probability']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## 요인 3: temperature (base 모델, top-k 없음)",
            "",
            "temperature 0은 greedy라서 sampling seed와 상관없이 같다.",
            "",
            "| temperature | sampling seed | 반복률 | 깨진 글자 비율 |",
            "|---:|---|---:|---:|",
        ]
    )
    for temperature_label, seed_results in results["temperature"].items():
        for sample_seed, row in seed_results.items():
            lines.append(
                f"| {temperature_label} | {sample_seed} | {row['repetition']:.3f} | "
                f"{row['broken_share']:.3f} |"
            )
    lines.extend(["", "## 직접 읽을 출력 (base, sampling seed 0, 질문 4개)", ""])
    for question in QUESTIONS:
        lines.extend([f"### {question}", "", "| temperature | 출력 |", "|---:|---|"])
        for temperature_label, seed_results in results["temperature"].items():
            text = seed_results["0"]["question_outputs"][question]
            cell = text.replace("\n", " ⏎ ").replace("|", "\\|")
            lines.append(f"| {temperature_label} | {cell} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    tokenizer = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(
        ROOT / LIGHT_DATA["vocab_path"]
    )
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    prompts = QUESTIONS + review_prompts(val_text)

    seed_noise = {}
    for seed, checkpoint_name in SEED_CHECKPOINTS.items():
        seed_noise[str(seed)] = measure_greedy(load_model(checkpoint_name), tokenizer, prompts)

    runs = {}
    for name, checkpoint_name in RUN_CHECKPOINTS.items():
        runs[name] = measure_greedy(load_model(checkpoint_name), tokenizer, prompts)

    base_model = load_model(RUN_CHECKPOINTS["base"])
    temperature_results = {}
    for temperature in TEMPERATURES:
        seed_results = {}
        for sample_seed in SAMPLE_SEEDS:
            seed_results[str(sample_seed)] = measure_temperature(
                base_model, tokenizer, prompts, temperature, sample_seed
            )
        temperature_results[f"{temperature:.1f}"] = seed_results

    results = {"seed_noise": seed_noise, "runs": runs, "temperature": temperature_results}
    json_path = RESULTS_DIR / "problem3_repetition.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(results, RESULTS_DIR / "problem3_repetition.md")


if __name__ == "__main__":
    main()
