"""Stage 3: fine-tune Basic on Chatbot_data question-answer pairs, with and without eos.

Question (experiments/logs/2026-12-10-stage2-v1.md, eos experiment): does an eos token after
each answer lower the repetition rate? Both sides stop generation at eos_id; the only
difference is the separator after each answer in the training text.

    eos      "Q: {question}\\nA: {answer}" + <eos>
    no_eos   "Q: {question}\\nA: {answer}\\n"

Data: data/chatbot/ChatbotData.csv from https://github.com/songys/Chatbot_data (MIT,
11,823 pairs; never committed). The pairs are shuffled once (SPLIT_SEED) and 10% are held out:
their text is the val text for early stopping, and their questions are the generation prompts.

Start: data/exp_basic.pth (experiments/basic_run.py) with its vocabulary, BASIC_TRAIN settings.
Early stopping as in basic_run.py: val loss every EVAL_EVERY training steps, keep the parameters
at the lowest val loss, stop after PATIENCE measurements without a new lowest or MAX_EPOCHS.
Seeds 42, 1, 2, 3 change the batch order and dropout; the start parameters are the same.

Measure, greedy, NEW_TOKENS new tokens at most, prompt "Q: {question}\\nA:":
  repetition rate (whole output), repetition rate of the first answer (text before the first
  newline), mean new token count, share of outputs that stopped at eos.
  Repetition rate is the mean over outputs with at least 3 tokens; shorter ones are counted.

    python experiments/chatbot_eos.py            # 8 runs in parallel, about 40 min
    python experiments/chatbot_eos.py markdown   # rewrite the .md from the saved .json

Writes experiments/results/chatbot_eos.json and .md, and data/chatbot/exp_<variant>_<seed>.pth.
"""

import copy
import csv
import json
import random
import sys
import time
from multiprocessing import Pool

import torch

from basic_run import CHECKPOINT_PATH as BASIC_CHECKPOINT_PATH
from basic_run import load_tokenizer, train_step
from light_more_training import (
    RESULTS_DIR,
    ROOT,
    GPTModel,
    calc_loss_loader,
    create_dataloader_v1,
    generate,
    repetition_rate,
    save_checkpoint,
)
from problem1_fragments import encode_bpe

from configs import BASIC_CONFIG, BASIC_DATA, BASIC_TRAIN
from train import load_checkpoint
from utils import set_seed

DATA_PATH = ROOT / "data" / "chatbot" / "ChatbotData.csv"
CHECKPOINT_DIR = ROOT / "data" / "chatbot"
SPLIT_SEED = 0
VAL_SHARE = 0.1
SEEDS = [42, 1, 2, 3]
VARIANTS = ["eos", "no_eos"]
VARIANT_LABELS = {"eos": "있음", "no_eos": "없음"}
MAX_EPOCHS = 30
EVAL_EVERY = 20
PATIENCE = 8
VAL_BATCH_SIZE = 64
NEW_TOKENS = 40
PROMPT_COUNT = 200
EXAMPLE_COUNT = 5
THREADS_PER_RUN = 2
PROBLEM2_QUESTIONS = ["안녕?", "옹알이를 할 줄 아니..?", "너는 어떤 걸로 학습된 모델이니?"]


class PrecomputedIds:
    """Gives GPTDatasetV1 a token ID list that was built pair by pair."""

    def __init__(self, ids):
        self.ids = ids

    def encode(self, _text):
        return self.ids


def split_pairs():
    with open(DATA_PATH, encoding="utf-8") as file:
        pairs = [(row["Q"], row["A"]) for row in csv.DictReader(file)]
    random.Random(SPLIT_SEED).shuffle(pairs)
    val_count = round(len(pairs) * VAL_SHARE)
    return (pairs[val_count:], pairs[:val_count])


def pair_ids(tokenizer, question, answer, variant):
    if variant == "eos":
        return encode_bpe(tokenizer, f"Q: {question}\nA: {answer}") + [tokenizer.get_eos_id()]
    else:
        return encode_bpe(tokenizer, f"Q: {question}\nA: {answer}\n")


def make_loader(tokenizer, pairs, variant, batch_size, shuffle, drop_last):
    ids = []
    for question, answer in pairs:
        ids.extend(pair_ids(tokenizer, question, answer, variant))
    return create_dataloader_v1(
        None,
        PrecomputedIds(ids),
        batch_size=batch_size,
        max_length=BASIC_CONFIG["context_length"],
        stride=BASIC_CONFIG["context_length"],
        shuffle=shuffle,
        drop_last=drop_last,
    )


def val_loss_of(model, val_loader):
    model.eval()
    with torch.no_grad():
        loss = calc_loss_loader(val_loader, model, "cpu")
    model.train()
    return loss


def answer(model, tokenizer, question):
    """New token IDs after "Q: {question}\\nA:", greedy, stopping at eos."""
    prompt_ids = encode_bpe(tokenizer, f"Q: {question}\nA:")
    output_ids = generate(
        model,
        torch.tensor([prompt_ids]),
        NEW_TOKENS,
        BASIC_CONFIG["context_length"],
        temperature=0.0,
        top_k=None,
        eos_id=tokenizer.get_eos_id(),
    )
    return output_ids[0].tolist()[len(prompt_ids) :]


def rate_or_none(ids):
    if len(ids) >= 3:
        return repetition_rate(ids)
    else:
        return None


def mean_of_present(values):
    present = [value for value in values if value is not None]
    return sum(present) / len(present)


def measure(model, tokenizer, val_pairs):
    whole_rates = []
    first_answer_rates = []
    lengths = []
    stopped_at_eos = 0
    for question, _ in val_pairs[:PROMPT_COUNT]:
        new_ids = answer(model, tokenizer, question)
        first_answer_text = tokenizer.decode(new_ids).split("\n")[0]
        first_answer_ids = encode_bpe(tokenizer, first_answer_text)
        whole_rates.append(rate_or_none(new_ids))
        first_answer_rates.append(rate_or_none(first_answer_ids))
        lengths.append(len(new_ids))
        if len(new_ids) < NEW_TOKENS:
            stopped_at_eos += 1

    examples = []
    example_questions = PROBLEM2_QUESTIONS + [q for (q, _) in val_pairs[:EXAMPLE_COUNT]]
    answers_in_data = dict(val_pairs)
    for question in example_questions:
        text = tokenizer.decode(answer(model, tokenizer, question))
        examples.append(
            {"question": question, "output": text, "data_answer": answers_in_data.get(question)}
        )

    return {
        "repetition_rate": mean_of_present(whole_rates),
        "first_answer_repetition_rate": mean_of_present(first_answer_rates),
        "mean_new_tokens": sum(lengths) / len(lengths),
        "eos_stop_share": stopped_at_eos / len(lengths),
        "short_outputs": sum(1 for rate in whole_rates if rate is None),
        "prompts": len(lengths),
        "examples": examples,
    }


def run(variant_and_seed):
    (variant, seed) = variant_and_seed
    torch.set_num_threads(THREADS_PER_RUN)
    tokenizer = load_tokenizer(BASIC_DATA["vocab_path"])
    (train_pairs, val_pairs) = split_pairs()
    set_seed(seed)
    train_loader = make_loader(
        tokenizer, train_pairs, variant, BASIC_TRAIN["batch_size"], True, True
    )
    val_loader = make_loader(tokenizer, val_pairs, variant, VAL_BATCH_SIZE, False, False)

    model = GPTModel(BASIC_CONFIG)
    load_checkpoint(model, None, BASIC_CHECKPOINT_PATH, "cpu")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=BASIC_TRAIN["learning_rate"],
        weight_decay=BASIC_TRAIN["weight_decay"],
    )
    model.train()

    start_val_loss = val_loss_of(model, val_loader)
    lowest = {"val_loss": start_val_loss, "step": 0, "epoch": 0.0}
    best_state = copy.deepcopy(model.state_dict())
    measurements_since_lowest = 0
    history = []
    step = 0
    stop_reason = f"reached {MAX_EPOCHS} epochs"
    started = time.time()
    for _ in range(MAX_EPOCHS):
        for input_batch, target_batch in train_loader:
            train_step(model, optimizer, input_batch, target_batch)
            step += 1
            if step % EVAL_EVERY != 0:
                continue
            val_loss = val_loss_of(model, val_loader)
            history.append({"step": step, "val_loss": val_loss})
            if val_loss < lowest["val_loss"]:
                lowest = {"val_loss": val_loss, "step": step, "epoch": step / len(train_loader)}
                best_state = copy.deepcopy(model.state_dict())
                measurements_since_lowest = 0
            else:
                measurements_since_lowest += 1
            if measurements_since_lowest == PATIENCE:
                stop_reason = f"{PATIENCE} measurements without a new lowest val loss"
                break
        else:
            continue
        break
    train_seconds = time.time() - started

    model.load_state_dict(best_state)
    model.eval()
    save_checkpoint(model, None, CHECKPOINT_DIR / f"exp_{variant}_{seed}.pth")
    result = {
        "variant": variant,
        "seed": seed,
        "steps_per_epoch": len(train_loader),
        "start_val_loss": start_val_loss,
        "lowest": lowest,
        "stopped_at_step": step,
        "stop_reason": stop_reason,
        "train_seconds": train_seconds,
        "history": history,
    }
    result.update(measure(model, tokenizer, val_pairs))
    print(
        f"{variant} seed {seed}: lowest val {lowest['val_loss']:.3f} at step {lowest['step']}, "
        f"repetition {result['repetition_rate']:.3f}, first answer "
        f"{result['first_answer_repetition_rate']:.3f}, tokens {result['mean_new_tokens']:.1f}, "
        f"eos stop {result['eos_stop_share']:.2f}",
        flush=True,
    )
    return result


def write_markdown(results, train_pairs, val_pairs):
    lines = [
        "# Chatbot_data로 Basic을 fine-tuning: eos 있음과 없음",
        "",
        "숫자만 적는다. 해석은 로그에 적는다. 스크립트: `experiments/chatbot_eos.py`.",
        f"질문-답변 pair: 학습 {len(train_pairs):,}개, 떼어 둔 것 {len(val_pairs):,}개"
        f"(split seed {SPLIT_SEED}). 출발: Basic(data/exp_basic.pth).",
        "eos 있음: `Q: 질문\\nA: 답` 뒤에 eos. eos 없음: 같은 글 뒤에 줄바꿈. 두 쪽 모두 생성은 eos에서 멈춘다.",
        f"생성: 떼어 둔 질문 {PROMPT_COUNT}개, greedy, 새 token 최대 {NEW_TOKENS}개, 입력 `Q: 질문\\nA:`.",
        "repetition rate는 token 3개 이상인 출력의 평균이다. 첫 답 = 첫 줄바꿈 앞까지의 글.",
        "val loss는 두 쪽이 맞히는 글이 다르므로(eos와 줄바꿈) 두 쪽끼리 비교하지 않는다.",
        "",
        "| eos | seed | 멈춘 step (epoch) | 가장 낮은 val loss (step) | repetition rate (출력 전체) "
        "| repetition rate (첫 답) | 평균 새 token 수 | eos에서 멈춘 비율 | token 3개 미만 출력 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        label = VARIANT_LABELS[result["variant"]]
        lines.append(
            f"| {label} | {result['seed']} "
            f"| {result['stopped_at_step']} ({result['stopped_at_step'] / result['steps_per_epoch']:.1f}) "
            f"| {result['lowest']['val_loss']:.3f} ({result['lowest']['step']}) "
            f"| {result['repetition_rate']:.3f} | {result['first_answer_repetition_rate']:.3f} "
            f"| {result['mean_new_tokens']:.1f} | {result['eos_stop_share']:.2f} "
            f"| {result['short_outputs']} |"
        )

    for result in results:
        if result["seed"] != SEEDS[0]:
            continue
        heading = f"## 출력 예시: eos {VARIANT_LABELS[result['variant']]}, seed {result['seed']}"
        lines += ["", heading, "", "```text"]
        for example in result["examples"]:
            lines.append(f"Q: {example['question']}")
            lines.append(f"A:{example['output']}")
            if example["data_answer"] is not None:
                lines.append(f"(데이터의 답: {example['data_answer']})")
            lines.append("")
        lines.append("```")
    (RESULTS_DIR / "chatbot_eos.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    json_path = RESULTS_DIR / "chatbot_eos.json"
    if sys.argv[1:] == ["markdown"]:
        results = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        jobs = [(variant, seed) for variant in VARIANTS for seed in SEEDS]
        with Pool(len(jobs)) as pool:
            results = pool.map(run, jobs)
        json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (train_pairs, val_pairs) = split_pairs()
    write_markdown(results, train_pairs, val_pairs)


if __name__ == "__main__":
    main()
