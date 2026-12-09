"""Problem 2 on the Chatbot_data models: what the 200 answers say, not only how they repeat.

Loads the 8 checkpoints of experiments/chatbot_eos.py and answers the same 200 held-out
questions (greedy, stop at eos). For each model it counts how many different first answers
(text before the first newline) there are, and lists the most common ones.

    python experiments/chatbot_answers.py

Writes experiments/results/chatbot_answers.json (every answer) and .md.
"""

import json
from collections import Counter
from multiprocessing import Pool

import torch

from chatbot_eos import (
    CHECKPOINT_DIR,
    PROMPT_COUNT,
    RESULTS_DIR,
    SEEDS,
    VARIANT_LABELS,
    VARIANTS,
    answer,
    split_pairs,
)
from light_more_training import GPTModel

from basic_run import load_tokenizer
from configs import BASIC_CONFIG, BASIC_DATA
from train import load_checkpoint

TOP_COUNT = 5
GENERIC_START = "그럴"


def first_answers(variant_and_seed):
    (variant, seed) = variant_and_seed
    torch.set_num_threads(1)
    tokenizer = load_tokenizer(BASIC_DATA["vocab_path"])
    model = GPTModel(BASIC_CONFIG)
    load_checkpoint(model, None, CHECKPOINT_DIR / f"exp_{variant}_{seed}.pth", "cpu")
    model.eval()
    (_, val_pairs) = split_pairs()
    answers = []
    for question, data_answer in val_pairs[:PROMPT_COUNT]:
        text = tokenizer.decode(answer(model, tokenizer, question))
        first = text.split("\n")[0].strip()
        answers.append({"question": question, "answer": first, "data_answer": data_answer})
    return {"variant": variant, "seed": seed, "answers": answers}


def main():
    jobs = [(variant, seed) for variant in VARIANTS for seed in SEEDS]
    with Pool(len(jobs)) as pool:
        results = pool.map(first_answers, jobs)

    (RESULTS_DIR / "chatbot_answers.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    (train_pairs, val_pairs) = split_pairs()
    train_counts = Counter(data_answer for (_, data_answer) in train_pairs)
    train_starts = sum(
        1 for (_, data_answer) in train_pairs if data_answer.startswith(GENERIC_START)
    )
    val_answers = [data_answer for (_, data_answer) in val_pairs[:PROMPT_COUNT]]
    lines = [
        "# Chatbot_data 모델의 첫 답: 몇 가지 답을 하나",
        "",
        "숫자만 적는다. 해석은 로그에 적는다. 스크립트: `experiments/chatbot_answers.py`.",
        f"떼어 둔 질문 {PROMPT_COUNT}개, greedy, eos에서 멈춤. 첫 답 = 첫 줄바꿈 앞까지(앞뒤 공백 제거).",
        "데이터의 답과 글자까지 같은 첫 답의 수도 센다.",
        f"비교: 같은 {PROMPT_COUNT}개 질문의 데이터 답은 서로 다른 것이 {len(set(val_answers))}개다. "
        f"학습 pair {len(train_pairs):,}개의 답은 서로 다른 것이 {len(train_counts):,}개이고, "
        f'"{GENERIC_START}"로 시작하는 답은 {train_starts}개({train_starts / len(train_pairs):.2%})다.',
        "",
        f'| eos | seed | 서로 다른 첫 답 | "{GENERIC_START}"로 시작하는 첫 답 '
        "| 가장 흔한 첫 답 (개수) | 데이터의 답과 같음 |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for result in results:
        counts = Counter(item["answer"] for item in result["answers"])
        top = ", ".join(f"{text} ({count})" for (text, count) in counts.most_common(TOP_COUNT))
        exact = sum(1 for item in result["answers"] if item["answer"] == item["data_answer"])
        generic = sum(1 for item in result["answers"] if item["answer"].startswith(GENERIC_START))
        lines.append(
            f"| {VARIANT_LABELS[result['variant']]} | {result['seed']} | {len(counts)} "
            f"| {generic} | {top} | {exact} |"
        )
    (RESULTS_DIR / "chatbot_answers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
