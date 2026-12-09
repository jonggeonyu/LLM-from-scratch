"""Experiments A and B for hypotheses 3 and 4 (experiments/logs/2026-12-08-hypotheses.md).

Trains three Light models that differ from base in one setting each, then measures all three
the same way:

    base  first 100,000 chars of nsmc_lm_train.txt, 5 epochs   (the notebook's Light setting)
    A     first 100,000 chars, 20 epochs                        (only the epochs change)
    B     all 1,378,687 chars, 5 epochs                         (only the data changes)

Measures:
    val loss         all of nsmc_lm_val.txt, after training and every EVAL_EVERY steps
    repetition rate  greedy, 40 new tokens, 24 prompts (4 questions + 20 val review openings)
    outputs to read  4 questions x (greedy + temperature 0.8, top-k 20, seeds 0, 1, 2)

Run from the repository root (about 15 minutes on CPU):

    python experiments/light_more_training.py

Writes experiments/results/light_more_training.json, experiments/results/light_more_training.md,
experiments/figures/light_more_training_loss.png, and data/exp_light_<run>.pth.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bpe import BPETokenizer  # noqa: E402
from configs import LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN  # noqa: E402
from dataset import create_dataloader_v1  # noqa: E402
from model import GPTModel  # noqa: E402
from train import calc_loss_batch, calc_loss_loader, generate, save_checkpoint  # noqa: E402
from utils import set_seed  # noqa: E402

RUNS = {
    "base": {"train_chars": 100_000, "epochs": 5},
    "A": {"train_chars": 100_000, "epochs": 20},
    "B": {"train_chars": None, "epochs": 5},
}
QUESTIONS = ["안녕?", "이 영화 진짜", "옹알이를 할 줄 아니..?", "너는 어떤 걸로 학습된 모델이니?"]
REVIEW_PROMPT_COUNT = 20
REVIEW_PROMPT_CHARS = 8
SAMPLE_SEEDS = [0, 1, 2]
NEW_TOKENS = 40
EVAL_EVERY = 200
TRAIN_EVAL_BATCHES = 20

RESULTS_DIR = ROOT / "experiments" / "results"
FIGURES_DIR = ROOT / "experiments" / "figures"


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def review_prompts(val_text):
    prompts = []
    for line in val_text.splitlines():
        if len(line) >= 2 * REVIEW_PROMPT_CHARS:
            prompts.append(line[:REVIEW_PROMPT_CHARS])
        if len(prompts) == REVIEW_PROMPT_COUNT:
            break
    return prompts


def repetition_rate(token_ids):
    """Share of 3-token groups that already appeared earlier in the same output."""
    triples = [tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2)]
    seen = set()
    repeated = 0
    for triple in triples:
        if triple in seen:
            repeated += 1
        seen.add(triple)
    return repeated / len(triples)


def continue_text(model, tokenizer, prompt, temperature, top_k):
    prompt_ids = tokenizer.encode(prompt)
    output_ids = generate(
        model,
        torch.tensor([prompt_ids]),
        NEW_TOKENS,
        LIGHT_CONFIG["context_length"],
        temperature=temperature,
        top_k=top_k,
    )
    new_ids = output_ids[0].tolist()[len(prompt_ids) :]
    return (new_ids, tokenizer.decode(new_ids))


def evaluate(model, train_loader, val_loader):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, "cpu", num_batches=TRAIN_EVAL_BATCHES)
        val_loss = calc_loss_loader(val_loader, model, "cpu")
    model.train()
    return (train_loss, val_loss)


def train_run(name, settings, train_loader, val_loader, seed=42, build_model=None):
    """build_model, if given, returns the model to train; it runs right after set_seed."""
    set_seed(seed)
    if build_model is None:
        model = GPTModel(LIGHT_CONFIG)
    else:
        model = build_model()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LIGHT_TRAIN["learning_rate"],
        weight_decay=LIGHT_TRAIN["weight_decay"],
    )
    history = {"tokens_seen": [], "train_loss": [], "val_loss": []}
    tokens_seen = 0
    step = 0
    start_time = time.time()

    for epoch in range(settings["epochs"]):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, "cpu")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=LIGHT_TRAIN["grad_clip"])
            optimizer.step()
            tokens_seen += input_batch.numel()
            step += 1

            if step % EVAL_EVERY == 0:
                (train_loss, val_loss) = evaluate(model, train_loader, val_loader)
                history["tokens_seen"].append(tokens_seen)
                history["train_loss"].append(train_loss)
                history["val_loss"].append(val_loss)
        log(f"{name}: epoch {epoch + 1}/{settings['epochs']} done, step {step}")

    (train_loss, val_loss) = evaluate(model, train_loader, val_loader)
    already_recorded = len(history["tokens_seen"]) > 0 and history["tokens_seen"][-1] == tokens_seen
    if already_recorded:
        history["train_loss"][-1] = train_loss
        history["val_loss"][-1] = val_loss
    else:
        history["tokens_seen"].append(tokens_seen)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
    train_seconds = time.time() - start_time
    log(f"{name}: final train loss {train_loss:.3f}, val loss {val_loss:.3f}, {train_seconds:.0f}s")

    save_checkpoint(model, None, ROOT / "data" / f"exp_light_{name}.pth")
    model.eval()
    return (model, history, train_seconds)


def measure_outputs(model, tokenizer, prompts):
    repetition = {}
    for prompt in prompts:
        (new_ids, _) = continue_text(model, tokenizer, prompt, temperature=0.0, top_k=None)
        repetition[prompt] = repetition_rate(new_ids)

    outputs = {}
    for question in QUESTIONS:
        (_, greedy_text) = continue_text(model, tokenizer, question, temperature=0.0, top_k=None)
        samples = []
        for seed in SAMPLE_SEEDS:
            torch.manual_seed(seed)
            (_, sample_text) = continue_text(model, tokenizer, question, temperature=0.8, top_k=20)
            samples.append(sample_text)
        outputs[question] = {"greedy": greedy_text, "samples": samples}
    return (repetition, outputs)


def write_markdown(results, path):
    lines = ["# Light 추가 학습 결과 (실험 A, B)", ""]
    lines.append("| run | 학습 데이터 | epoch | 본 token 수 | 학습 시간 | val loss | 반복률 평균 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, run in results.items():
        lines.append(
            f"| {name} | {run['train_chars']:,}자 | {run['epochs']} | "
            f"{run['history']['tokens_seen'][-1]:,} | {run['train_seconds']:.0f}초 | "
            f"{run['history']['val_loss'][-1]:.3f} | {run['repetition_mean']:.2f} |"
        )
    lines.append("")
    lines.append("## 읽고 판정할 출력 (질문에 답했으면 ○, 아니면 ×)")
    for question in QUESTIONS:
        lines.append("")
        lines.append(f"### {question}")
        lines.append("")
        lines.append("| run | 생성 | 출력 | 답했나 |")
        lines.append("|---|---|---|---|")
        for name, run in results.items():
            output = run["outputs"][question]
            rows = [("greedy", output["greedy"])]
            for seed, sample in zip(SAMPLE_SEEDS, output["samples"], strict=True):
                rows.append((f"t=0.8 seed {seed}", sample))
            for label, text in rows:
                cell = text.replace("\n", " ⏎ ").replace("|", "\\|")
                lines.append(f"| {name} | {label} | {cell} | |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_losses(results, path):
    (figure, axis) = plt.subplots(figsize=(8, 4.5))
    for name, run in results.items():
        history = run["history"]
        line = axis.plot(history["tokens_seen"], history["val_loss"], label=f"{name} val")
        axis.plot(
            history["tokens_seen"],
            history["train_loss"],
            linestyle="--",
            color=line[0].get_color(),
            alpha=0.6,
            label=f"{name} train",
        )
    axis.set_xscale("log")
    axis.set_xlabel("tokens seen (log scale)")
    axis.set_ylabel("loss")
    axis.set_title("Light: more epochs (A) vs more data (B)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(
        ROOT / LIGHT_DATA["vocab_path"]
    )
    corpus = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    context_length = LIGHT_CONFIG["context_length"]

    log(f"encoding val ({len(val_text):,} chars)")
    val_loader = create_dataloader_v1(
        val_text,
        tokenizer,
        batch_size=64,
        max_length=context_length,
        stride=context_length,
        shuffle=False,
        drop_last=False,
    )
    prompts = QUESTIONS + review_prompts(val_text)

    train_loaders = {}
    results = {}
    for name, settings in RUNS.items():
        train_chars = settings["train_chars"]
        if train_chars is None:
            train_chars = len(corpus)
        if train_chars not in train_loaders:
            log(f"encoding train ({train_chars:,} chars)")
            train_loaders[train_chars] = create_dataloader_v1(
                corpus[:train_chars],
                tokenizer,
                batch_size=LIGHT_TRAIN["batch_size"],
                max_length=context_length,
                stride=context_length,
                shuffle=True,
                drop_last=True,
            )
        train_loader = train_loaders[train_chars]

        log(f"{name}: training, {len(train_loader)} steps per epoch")
        (model, history, train_seconds) = train_run(name, settings, train_loader, val_loader)
        (repetition, outputs) = measure_outputs(model, tokenizer, prompts)
        repetition_mean = sum(repetition.values()) / len(repetition)
        log(f"{name}: greedy repetition mean {repetition_mean:.2f}")
        results[name] = {
            "train_chars": train_chars,
            "epochs": settings["epochs"],
            "train_seconds": train_seconds,
            "history": history,
            "repetition": repetition,
            "repetition_mean": repetition_mean,
            "outputs": outputs,
        }

    json_path = RESULTS_DIR / "light_more_training.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(results, RESULTS_DIR / "light_more_training.md")
    plot_losses(results, FIGURES_DIR / "light_more_training_loss.png")
    log("done")


if __name__ == "__main__":
    main()
