"""Bits per byte of KoGPT2 on the NSMC val reviews, measured like basic_run.py measures Basic.

    python experiments/kogpt2_bits_per_byte.py

Same method as basic_run.measure_model: the val text cut into windows of context_length
tokens (stride = context_length), val loss = mean cross entropy over every window,
bits per byte = (val token count / val UTF-8 byte count) x val loss / ln 2.

KoGPT2 runs twice: with its own context (1,024 tokens) and with Basic's context (128 tokens).
Writes experiments/results/kogpt2_bits_per_byte.md and .json.
"""

import json
import math
import time

import torch

from basic_run import make_loader, read_data
from kogpt2_load import ROOT, load_kogpt2
from train import calc_loss_loader

BATCH_SIZE = 4  # 4 x 1024 x 51,200 logits is about 840 MB
CONTEXTS = [1024, 128]
RESULTS_DIR = ROOT / "experiments" / "results"


def measure(model, tokenizer, config, val_text, context_length):
    window_config = dict(config)
    window_config["context_length"] = context_length
    val_loader = make_loader(val_text, tokenizer, window_config, BATCH_SIZE, False, False)

    started = time.time()
    with torch.no_grad():
        val_loss = calc_loss_loader(val_loader, model, "cpu")
    seconds = time.time() - started

    val_tokens = len(tokenizer.encode(val_text))
    val_bytes = len(val_text.encode("utf-8"))
    bits_per_byte = val_tokens / val_bytes * val_loss / math.log(2)
    return {
        "context": context_length,
        "val_loss": val_loss,
        "val_tokens": val_tokens,
        "val_bytes": val_bytes,
        "bits_per_byte": bits_per_byte,
        "seconds": round(seconds, 1),
    }


def write_markdown(runs):
    lines = [
        "# KoGPT2의 bits per byte (NSMC val 리뷰)",
        "",
        "숫자만 적는다. 해석은 로그에 적는다. 스크립트: `experiments/kogpt2_bits_per_byte.py`.",
        "잰 방법은 [basic_run.md](basic_run.md)와 같다: val 글 전체(nsmc_lm_val.txt)를 context 길이의 "
        "window로 자르고, bits per byte = (val token 수 / val UTF-8 byte 수) x val loss / ln 2.",
        "KoGPT2는 fine-tuning 없이 공개된 parameter 그대로다. "
        "KoGPT2가 이 val 리뷰를 pretraining에서 봤는지는 알 수 없다(학습 데이터 목록이 공개되지 않음).",
        "KoGPT2 vocab에 없는 글자는 `<unk>` 하나로 바뀐다. 그 글자들은 모델이 원래 글자를 맞히지 않아도 된다.",
        "위 세 줄은 [basic_run.md](basic_run.md)에서 옮겼다(seed 1개씩).",
        "",
        "| 모델 | vocab_size | context | parameter | val loss | val token 수 | bits per byte |",
        "|---|---:|---:|---:|---:|---:|---:|",
        "| Day 8 Light | 1,000 | 64 | 660,224 | 5.411 | 100,615 | 2.673 |",
        "| stage 1 bigger | 1,000 | 64 | 2,173,824 | 3.841 | 100,615 | 1.897 |",
        "| Basic | 3,000 | 128 | 2,954,112 | 5.452 | 71,350 | 1.910 |",
    ]
    for run in runs:
        lines.append(
            f"| KoGPT2 | 51,200 | {run['context']:,} | 125,164,032 | {run['val_loss']:.3f} "
            f"| {run['val_tokens']:,} | {run['bits_per_byte']:.3f} |"
        )
    lines.append("")
    lines.append("parameter 125,164,032는 KoGPT2 원본의 수다(out_head가 tok_emb와 같은 표를 씀).")
    (RESULTS_DIR / "kogpt2_bits_per_byte.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    torch.set_num_threads(16)
    (model, tokenizer, config) = load_kogpt2()
    val_text = read_data("nsmc_lm_val.txt")

    runs = []
    for context_length in CONTEXTS:
        run = measure(model, tokenizer, config, val_text, context_length)
        print(run)
        runs.append(run)

    json_path = RESULTS_DIR / "kogpt2_bits_per_byte.json"
    json_path.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    write_markdown(runs)


if __name__ == "__main__":
    main()
