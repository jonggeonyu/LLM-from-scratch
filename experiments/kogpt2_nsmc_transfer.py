"""Transfer learning: train KoGPT2 further on the NSMC train reviews, and watch val bits per byte.

    python experiments/kogpt2_nsmc_transfer.py

Question: KoGPT2 (bits per byte 1.656 at context 128) was only a little better than Basic (1.910).
If the reason is that KoGPT2 rarely read review text, a short training on reviews should lower it.

Same measure as kogpt2_bits_per_byte.py, at context 128 (Basic's context), on the whole val text.
Training stops after TRAIN_SECONDS of training time (CPU budget); the last val measure follows it.
Writes experiments/results/kogpt2_nsmc_transfer.md and .json. No checkpoint is saved.
"""

import json
import math
import time

import torch
from torch import nn

from basic_run import make_loader, read_data
from kogpt2_load import ROOT, load_kogpt2
from train import calc_loss_batch, calc_loss_loader
from utils import set_seed

SEED = 42
CONTEXT = 128
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
DROP_RATE = 0.1  # KoGPT2 config.json: embd_pdrop, attn_pdrop, resid_pdrop
EVAL_EVERY = 100
EVAL_BATCH_SIZE = 4
TRAIN_SECONDS = 30 * 60
RESULTS_DIR = ROOT / "experiments" / "results"


def set_drop_rate(model, drop_rate):
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = drop_rate


def measure_val(model, val_loader, val_tokens, val_bytes):
    model.eval()
    with torch.no_grad():
        val_loss = calc_loss_loader(val_loader, model, "cpu")
    model.train()
    bits_per_byte = val_tokens / val_bytes * val_loss / math.log(2)
    return (val_loss, bits_per_byte)


def write_markdown(rows, summary):
    lines = [
        "# KoGPT2를 NSMC 리뷰로 더 학습 (transfer learning)",
        "",
        "숫자만 적는다. 해석은 로그에 적는다. 스크립트: `experiments/kogpt2_nsmc_transfer.py`.",
        f"학습 글: nsmc_lm_train.txt, context {CONTEXT}, batch {BATCH_SIZE}, learning rate {LEARNING_RATE}, "
        f"weight decay {WEIGHT_DECAY}, dropout {DROP_RATE}, seed {SEED} 하나. "
        f"학습 시간 {TRAIN_SECONDS // 60}분에서 멈췄다.",
        f"1 epoch = {summary['steps_per_epoch']} training step. "
        f"val: nsmc_lm_val.txt 전체, context {CONTEXT}. "
        "bits per byte = (val token 수 / val UTF-8 byte 수) x val loss / ln 2.",
        "비교: Basic 1.910, 더 학습하기 전 KoGPT2(context 128) 1.656 "
        "([kogpt2_bits_per_byte.md](kogpt2_bits_per_byte.md)).",
        "",
        "| training step | epoch | tokens seen | train loss (최근 평균) | val loss | bits per byte | 학습 시간(초) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['step']} | {row['epoch']:.3f} | {row['tokens_seen']:,} | {row['train_loss']} "
            f"| {row['val_loss']:.3f} | {row['bits_per_byte']:.3f} | {row['train_seconds']:.0f} |"
        )
    (RESULTS_DIR / "kogpt2_nsmc_transfer.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    torch.set_num_threads(20)
    set_seed(SEED)
    (model, tokenizer, config) = load_kogpt2()
    set_drop_rate(model, DROP_RATE)
    model.train()

    window_config = dict(config)
    window_config["context_length"] = CONTEXT
    train_text = read_data("nsmc_lm_train.txt")
    val_text = read_data("nsmc_lm_val.txt")
    train_loader = make_loader(train_text, tokenizer, window_config, BATCH_SIZE, True, True)
    val_loader = make_loader(val_text, tokenizer, window_config, EVAL_BATCH_SIZE, False, False)
    val_tokens = len(tokenizer.encode(val_text))
    val_bytes = len(val_text.encode("utf-8"))
    steps_per_epoch = len(train_loader)
    print(f"steps per epoch {steps_per_epoch}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    (val_loss, bits_per_byte) = measure_val(model, val_loader, val_tokens, val_bytes)
    rows = [
        {
            "step": 0,
            "epoch": 0.0,
            "tokens_seen": 0,
            "train_loss": "",
            "val_loss": val_loss,
            "bits_per_byte": bits_per_byte,
            "train_seconds": 0.0,
        }
    ]
    print(rows[-1])

    step = 0
    train_seconds = 0.0
    recent_losses = []
    finished = False
    while not finished:
        for (input_batch, target_batch) in train_loader:
            started = time.time()
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, "cpu")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            train_seconds += time.time() - started

            step += 1
            recent_losses.append(loss.item())
            out_of_time = train_seconds >= TRAIN_SECONDS
            if step % EVAL_EVERY == 0 or out_of_time:
                (val_loss, bits_per_byte) = measure_val(model, val_loader, val_tokens, val_bytes)
                rows.append(
                    {
                        "step": step,
                        "epoch": step / steps_per_epoch,
                        "tokens_seen": step * BATCH_SIZE * CONTEXT,
                        "train_loss": f"{sum(recent_losses) / len(recent_losses):.3f}",
                        "val_loss": val_loss,
                        "bits_per_byte": bits_per_byte,
                        "train_seconds": train_seconds,
                    }
                )
                recent_losses = []
                print(rows[-1], flush=True)
                summary = {"steps_per_epoch": steps_per_epoch}
                (RESULTS_DIR / "kogpt2_nsmc_transfer.json").write_text(
                    json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8"
                )
                write_markdown(rows, summary)
            if out_of_time:
                finished = True
                break


if __name__ == "__main__":
    main()
