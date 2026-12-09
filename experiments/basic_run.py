"""One Basic model that uses the stage 1 findings, and its outputs (experiments/logs/, Basic run).

The run shows how far a model gets after all of stage 1. It is not an experiment: it changes
several settings at once with one seed (42), so it cannot tell which finding helped.

Settings (src/configs.py BASIC_CONFIG, BASIC_TRAIN) and the stage 1 finding each one comes from:
    vocab_size 3,000, built on all 1,378,687 chars   Problem 1, tokenizer side
    emb_dim 192, n_heads 6, n_layers 4              ablation study: only a larger parameter count
                                                    lowered val loss further
    all 1,378,687 train chars                       Problem 4: dataset size helps more than epochs
    early stopping (below)                          Problem 4: train while val loss falls
    dropout 0.1, LayerNorm and shortcut on          ablation study (4 seeds each)
    context 128                                     no stage 1 finding (Basic default)

Early stopping: val loss on all of nsmc_lm_val.txt every 100 training steps; the parameters at
the lowest val loss are saved; training stops after 8 measurements in a row without a new lowest,
or after 20 epochs. The same val text is used to choose the checkpoint and to report val loss.

Steps, run from the repository root:

    python experiments/basic_run.py tokenizer        # data/nsmc_bpe_vocab_basic.json, ~30 min
    python experiments/basic_run.py time --steps 200 # seconds per training step and per val pass
    python experiments/basic_run.py train            # data/exp_basic.pth, up to ~45 min
    python experiments/basic_run.py measure          # the three models, a few minutes
    python experiments/basic_run.py char-repetition  # repetition rate on characters, a few min

measure lines up three models on the same val text: data/light_ckpt.pth (Day 8 Light),
data/exp_light_bigger.pth (stage 1 "bigger"), and data/exp_basic.pth. val loss is per token and
the tokenizers differ, so it also reports bits per byte:
(val tokens / val UTF-8 bytes) x val loss / ln 2. Repetition rate counts repeated 3-token groups,
so it shifts with the tokenizer too; broken character share is per character.

Writes experiments/results/basic_run_train.json (train) and basic_run.json and .md (measure).

Encoding uses str.replace over byte characters (problem1_fragments.encode_bpe), which gives the
same token IDs as BPETokenizer.encode; the time step checks that on the val text.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from light_more_training import (  # noqa: E402
    LIGHT_CONFIG,
    LIGHT_DATA,
    QUESTIONS,
    RESULTS_DIR,
    ROOT,
    SAMPLE_SEEDS,
    TRAIN_EVAL_BATCHES,
    BPETokenizer,
    GPTModel,
    calc_loss_batch,
    calc_loss_loader,
    create_dataloader_v1,
    generate,
    log,
    repetition_rate,
    save_checkpoint,
)
from parts_and_size import config_with  # noqa: E402
from problem1_fragments import encode_bpe, train_bpe  # noqa: E402
from problem3_repetition import broken_share, mean  # noqa: E402
from repetition_noise import many_review_prompts  # noqa: E402

from configs import BASIC_CONFIG, BASIC_DATA, BASIC_TRAIN  # noqa: E402
from train import load_checkpoint  # noqa: E402
from utils import set_seed  # noqa: E402

VOCAB_PATH = ROOT / BASIC_DATA["vocab_path"]
CHECKPOINT_PATH = ROOT / "data" / "exp_basic.pth"
VAL_BATCH_SIZE = 64
SEED = 42
MAX_EPOCHS = 20
EVAL_EVERY = 100
PATIENCE = 8
PROMPT_COUNT = 200
NEW_TOKENS = 40
TEMPERATURE = 0.5
CHAR_TOKENS = 60
CHAR_LENGTH = 40
CHAR_GROUPS = [3, 4, 5]
MODELS = {
    "Day 8 Light": ("light_ckpt.pth", LIGHT_CONFIG, LIGHT_DATA["vocab_path"]),
    "stage 1 bigger": (
        "exp_light_bigger.pth",
        config_with(emb_dim=192, n_heads=6, n_layers=4),
        LIGHT_DATA["vocab_path"],
    ),
    "Basic": ("exp_basic.pth", BASIC_CONFIG, BASIC_DATA["vocab_path"]),
}


class FastEncoder:
    """BPETokenizer with a faster encode; the dataset only calls encode."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def encode(self, text):
        return encode_bpe(self.tokenizer, text)


def read_data(name):
    return (ROOT / "data" / name).read_text(encoding="utf-8")


def load_tokenizer(vocab_path):
    return BPETokenizer().load(ROOT / vocab_path)


def make_loader(text, encoder, config, batch_size, shuffle, drop_last):
    return create_dataloader_v1(
        text,
        encoder,
        batch_size=batch_size,
        max_length=config["context_length"],
        stride=config["context_length"],
        shuffle=shuffle,
        drop_last=drop_last,
    )


def new_basic_model():
    set_seed(SEED)
    model = GPTModel(BASIC_CONFIG)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=BASIC_TRAIN["learning_rate"],
        weight_decay=BASIC_TRAIN["weight_decay"],
    )
    return (model, optimizer)


def train_step(model, optimizer, input_batch, target_batch):
    optimizer.zero_grad()
    loss = calc_loss_batch(input_batch, target_batch, model, "cpu")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=BASIC_TRAIN["grad_clip"])
    optimizer.step()
    return loss.item()


def build_tokenizer():
    corpus = read_data("nsmc_lm_train.txt")
    log(f"train BPE: vocab {BASIC_CONFIG['vocab_size']}, {len(corpus):,} chars")
    tokenizer = train_bpe(corpus, BASIC_CONFIG["vocab_size"])
    tokenizer.save(VOCAB_PATH)
    log(f"saved {VOCAB_PATH.name}: {len(tokenizer)} entries")


def basic_loaders():
    encoder = FastEncoder(load_tokenizer(BASIC_DATA["vocab_path"]))
    log("encoding train and val")
    train_loader = make_loader(
        read_data("nsmc_lm_train.txt"), encoder, BASIC_CONFIG, BASIC_TRAIN["batch_size"], True, True
    )
    val_loader = make_loader(
        read_data("nsmc_lm_val.txt"), encoder, BASIC_CONFIG, VAL_BATCH_SIZE, False, False
    )
    log(f"train batches per epoch {len(train_loader):,}, val batches {len(val_loader):,}")
    return (train_loader, val_loader)


def time_steps(step_count):
    tokenizer = load_tokenizer(BASIC_DATA["vocab_path"])
    sample = read_data("nsmc_lm_val.txt")[:2_000]
    same_ids = FastEncoder(tokenizer).encode(sample) == tokenizer.encode(sample)
    log(f"fast encode equals BPETokenizer.encode on 2,000 val chars: {same_ids}")
    (train_loader, val_loader) = basic_loaders()
    (model, optimizer) = new_basic_model()
    parameter_count = sum(p.numel() for p in model.parameters())
    log(f"parameters {parameter_count:,}, torch threads {torch.get_num_threads()}")
    model.train()
    start = time.time()
    batches = iter(train_loader)
    for _ in range(step_count):
        (input_batch, target_batch) = next(batches)
        loss = train_step(model, optimizer, input_batch, target_batch)
    step_seconds = (time.time() - start) / step_count
    log(f"{step_count} steps: {step_seconds:.3f} s/step, loss {loss:.3f}")
    log(f"one epoch at that rate: {step_seconds * len(train_loader) / 60:.1f} min")
    model.eval()
    start = time.time()
    with torch.no_grad():
        val_loss = calc_loss_loader(val_loader, model, "cpu")
    log(f"one val loss pass: {time.time() - start:.1f} s, val loss {val_loss:.3f}")


def evaluate(model, train_loader, val_loader):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, "cpu", num_batches=TRAIN_EVAL_BATCHES)
        val_loss = calc_loss_loader(val_loader, model, "cpu")
    model.train()
    return (train_loss, val_loss)


def train_with_early_stopping():
    (train_loader, val_loader) = basic_loaders()
    (model, optimizer) = new_basic_model()
    history = {"step": [], "tokens_seen": [], "train_loss": [], "val_loss": []}
    lowest = {"val_loss": math.inf, "step": 0, "epoch": 0.0}
    measurements_since_lowest = 0
    tokens_seen = 0
    step = 0
    stop_reason = f"reached {MAX_EPOCHS} epochs"
    start_time = time.time()
    model.train()
    for epoch in range(MAX_EPOCHS):
        for input_batch, target_batch in train_loader:
            train_step(model, optimizer, input_batch, target_batch)
            tokens_seen += input_batch.numel()
            step += 1
            if step % EVAL_EVERY != 0:
                continue
            (train_loss, val_loss) = evaluate(model, train_loader, val_loader)
            history["step"].append(step)
            history["tokens_seen"].append(tokens_seen)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            if val_loss < lowest["val_loss"]:
                lowest = {"val_loss": val_loss, "step": step, "epoch": step / len(train_loader)}
                measurements_since_lowest = 0
                save_checkpoint(model, None, CHECKPOINT_PATH)
            else:
                measurements_since_lowest += 1
            log(
                f"step {step} (epoch {step / len(train_loader):.2f}): train {train_loss:.3f}, "
                f"val {val_loss:.3f}, lowest {lowest['val_loss']:.3f} at step {lowest['step']}"
            )
            if measurements_since_lowest == PATIENCE:
                stop_reason = f"{PATIENCE} measurements without a new lowest val loss"
                break
        else:
            log(f"epoch {epoch + 1}/{MAX_EPOCHS} done")
            continue
        break
    train_seconds = time.time() - start_time
    log(f"stopped at step {step}: {stop_reason}, {train_seconds:.0f}s")
    result = {
        "seed": SEED,
        "steps_per_epoch": len(train_loader),
        "stopped_at_step": step,
        "stop_reason": stop_reason,
        "lowest": lowest,
        "train_seconds": train_seconds,
        "torch_threads": torch.get_num_threads(),
        "history": history,
    }
    (RESULTS_DIR / "basic_run_train.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def continue_ids(model, config, prompt_ids, temperature, new_tokens=NEW_TOKENS):
    output_ids = generate(
        model,
        torch.tensor([prompt_ids]),
        new_tokens,
        config["context_length"],
        temperature=temperature,
        top_k=None,
    )
    return output_ids[0].tolist()[len(prompt_ids) :]


def measure_model(checkpoint_name, config, vocab_path, val_text, prompts):
    tokenizer = load_tokenizer(vocab_path)
    model = GPTModel(config)
    load_checkpoint(model, None, ROOT / "data" / checkpoint_name, "cpu")
    model.eval()
    encoder = FastEncoder(tokenizer)
    val_loader = make_loader(val_text, encoder, config, VAL_BATCH_SIZE, False, False)
    with torch.no_grad():
        val_loss = calc_loss_loader(val_loader, model, "cpu")
    val_tokens = len(encoder.encode(val_text))
    val_bytes = len(val_text.encode("utf-8"))
    repetition = []
    broken = []
    for prompt in prompts:
        new_ids = continue_ids(model, config, tokenizer.encode(prompt), 0.0)
        repetition.append(repetition_rate(new_ids))
        broken.append(broken_share(tokenizer.decode(new_ids)))
    outputs = {}
    for question in QUESTIONS:
        prompt_ids = tokenizer.encode(question)
        greedy_text = tokenizer.decode(continue_ids(model, config, prompt_ids, 0.0))
        samples = []
        for seed in SAMPLE_SEEDS:
            torch.manual_seed(seed)
            samples.append(tokenizer.decode(continue_ids(model, config, prompt_ids, TEMPERATURE)))
        outputs[question] = {"greedy": greedy_text, "temperature_0.5": samples}
    return {
        "checkpoint": checkpoint_name,
        "vocab_size": len(tokenizer),
        "context_length": config["context_length"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "val_loss": val_loss,
        "val_tokens": val_tokens,
        "val_bytes": val_bytes,
        "bits_per_byte": val_tokens / val_bytes * val_loss / math.log(2),
        "repetition_rate": mean(repetition),
        "broken_share": mean(broken),
        "outputs": outputs,
    }


def write_markdown(results, train_result, path):
    lowest = train_result["lowest"]
    lines = [
        "# Basic run: 세 모델을 같은 val 글로 잼",
        "",
        "숫자만 적는다. 해석은 로그에 적는다. 학습 seed는 세 모델 모두 1개다"
        "(Day 8 Light: 노트북 run, stage 1 bigger: 42, Basic: 42).",
        f"Basic은 early stopping으로 step {lowest['step']} (epoch {lowest['epoch']:.2f})의 "
        f"checkpoint를 썼다. 멈춘 이유: {train_result['stop_reason']}, "
        f"step {train_result['stopped_at_step']}, 학습 {train_result['train_seconds']:.0f}초.",
        "Basic의 val loss는 checkpoint를 고를 때 쓴 글과 같은 글(nsmc_lm_val.txt 전체)로 잰 값이다.",
        "val loss는 token당 값이라 vocab_size가 다르면 직접 비교할 수 없다. bits per byte = "
        "(val token 수 / val UTF-8 byte 수) x val loss / ln 2.",
        "repetition rate는 3-token 묶음을 세므로 tokenizer에 따라 달라진다. "
        "broken character share는 글자 단위다. 둘 다 greedy, val review prompt 200개의 평균이다.",
        "",
        "| 모델 | seed 수 | vocab_size | context | parameter | val loss | val token 수 "
        "| bits per byte | repetition rate | broken character share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in results.items():
        lines.append(
            f"| {name} | 1 | {r['vocab_size']:,} | {r['context_length']} | {r['parameters']:,} "
            f"| {r['val_loss']:.3f} | {r['val_tokens']:,} | {r['bits_per_byte']:.3f} "
            f"| {r['repetition_rate']:.3f} | {r['broken_share']:.3f} |"
        )
    for question in QUESTIONS:
        lines += ["", f"## {question}", ""]
        for name, r in results.items():
            output = r["outputs"][question]
            lines += [f"**{name}, greedy**", "", "```text", output["greedy"], "```", ""]
            for seed, text in zip(SAMPLE_SEEDS, output["temperature_0.5"], strict=True):
                lines += [
                    f"**{name}, temperature 0.5, seed {seed}**",
                    "",
                    "```text",
                    text,
                    "```",
                    "",
                ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def measure_all():
    val_text = read_data("nsmc_lm_val.txt")
    prompts = many_review_prompts(val_text, PROMPT_COUNT)
    results = {}
    for name, (checkpoint_name, config, vocab_path) in MODELS.items():
        log(f"{name}: {checkpoint_name}")
        results[name] = measure_model(checkpoint_name, config, vocab_path, val_text, prompts)
        log(
            f"{name}: val loss {results[name]['val_loss']:.3f}, bpb {results[name]['bits_per_byte']:.3f}"
        )
    (RESULTS_DIR / "basic_run.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    train_result = json.loads((RESULTS_DIR / "basic_run_train.json").read_text(encoding="utf-8"))
    write_markdown(results, train_result, RESULTS_DIR / "basic_run.md")


def char_repetition_rate(text, n):
    """Share of n-character groups that already appeared earlier in the same text."""
    groups = [text[i : i + n] for i in range(len(text) - n + 1)]
    seen = set()
    repeated = 0
    for group in groups:
        if group in seen:
            repeated += 1
        seen.add(group)
    return repeated / len(groups)


def measure_char_repetition():
    """Repetition rate on characters, so the tokenizer does not change the ruler.

    Each model writes CHAR_TOKENS greedy tokens per prompt; every output is cut to its first
    CHAR_LENGTH characters, so all models are measured on text of the same length.
    """
    val_text = read_data("nsmc_lm_val.txt")
    prompts = many_review_prompts(val_text, PROMPT_COUNT)
    results = {}
    for name, (checkpoint_name, config, vocab_path) in MODELS.items():
        tokenizer = load_tokenizer(vocab_path)
        model = GPTModel(config)
        load_checkpoint(model, None, ROOT / "data" / checkpoint_name, "cpu")
        model.eval()
        texts = []
        for prompt in prompts:
            prompt_ids = tokenizer.encode(prompt)
            new_ids = continue_ids(model, config, prompt_ids, 0.0, CHAR_TOKENS)
            texts.append(tokenizer.decode(new_ids)[:CHAR_LENGTH])
        short = sum(1 for text in texts if len(text) < CHAR_LENGTH)
        rates = {}
        for n in CHAR_GROUPS:
            rates[str(n)] = mean([char_repetition_rate(text, n) for text in texts])
        results[name] = {"outputs_shorter_than_cut": short, "rates": rates}
        log(f"{name}: {results[name]}")
    (RESULTS_DIR / "basic_run_char_repetition.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tokenizer")
    time_parser = commands.add_parser("time")
    time_parser.add_argument("--steps", type=int, default=200)
    commands.add_parser("train")
    commands.add_parser("measure")
    commands.add_parser("char-repetition")
    arguments = parser.parse_args()
    if arguments.command == "tokenizer":
        build_tokenizer()
    elif arguments.command == "time":
        time_steps(arguments.steps)
    elif arguments.command == "train":
        train_with_early_stopping()
    elif arguments.command == "measure":
        measure_all()
    else:
        measure_char_repetition()


if __name__ == "__main__":
    main()
