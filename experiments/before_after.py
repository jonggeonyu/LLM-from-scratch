"""Day 8 Light next to the best stage 1 model, measured the same way (stage 1 story, before/after).

    before  data/light_ckpt.pth         the notebook's Light run: Day 8 code, 100,000 chars, 5 epochs
    after   data/exp_light_bigger.pth   parts_and_size.py "bigger": all 1,378,687 chars, 5 epochs,
                                        emb_dim 192, n_heads 6, n_layers 4, dropout 0.1,
                                        LayerNorm and shortcut on (seed 42, one training seed)

Both use the Light tokenizer (1,000 entries) and context 64. Trains nothing. Measures:
val loss on all of nsmc_lm_val.txt; greedy repetition rate and broken character share over the
first 200 val review prompts (the stage 1 prompts); and the text each model writes for the four
questions, greedy and at temperature 0.5 (sampling seeds 0, 1, 2).

Run from the repository root (a few minutes on CPU):

    python experiments/before_after.py

Writes experiments/results/before_after.json and .md.
"""

import json
import sys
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
    BPETokenizer,
    GPTModel,
    calc_loss_loader,
    continue_text,
    create_dataloader_v1,
    log,
    repetition_rate,
)
from parts_and_size import config_with  # noqa: E402
from problem3_repetition import broken_share, greedy_with_top1, mean  # noqa: E402
from repetition_noise import many_review_prompts  # noqa: E402
from train import load_checkpoint  # noqa: E402

PROMPT_COUNT = 200
TEMPERATURE = 0.5
MODELS = {
    "before": ("light_ckpt.pth", LIGHT_CONFIG),
    "after": ("exp_light_bigger.pth", config_with(emb_dim=192, n_heads=6, n_layers=4)),
}


def load(checkpoint_name, config):
    model = GPTModel(config)
    load_checkpoint(model, None, ROOT / "data" / checkpoint_name, "cpu")
    model.eval()
    return model


def measure(model, tokenizer, val_loader, prompts):
    with torch.no_grad():
        val_loss = calc_loss_loader(val_loader, model, "cpu")
    repetition = []
    broken = []
    for prompt in prompts:
        (new_ids, _) = greedy_with_top1(model, tokenizer.encode(prompt))
        repetition.append(repetition_rate(new_ids))
        broken.append(broken_share(tokenizer.decode(new_ids)))
    outputs = {}
    for question in QUESTIONS:
        (_, greedy_text) = continue_text(model, tokenizer, question, temperature=0.0, top_k=None)
        samples = []
        for seed in SAMPLE_SEEDS:
            torch.manual_seed(seed)
            (_, text) = continue_text(
                model, tokenizer, question, temperature=TEMPERATURE, top_k=None
            )
            samples.append(text)
        outputs[question] = {"greedy": greedy_text, "temperature_0.5": samples}
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "val_loss": val_loss,
        "repetition_rate": mean(repetition),
        "broken_share": mean(broken),
        "outputs": outputs,
    }


def write_markdown(results, path):
    lines = [
        "# Day 8 Light와 stage 1 최선 모델 (before/after)",
        "",
        "숫자만 적는다. 해석은 로그에 적는다. 학습 seed는 둘 다 1개다(before: 노트북 run, after: 42).",
        "repetition rate와 broken character share는 greedy, val review prompt 200개의 평균이다.",
        "",
        "| 모델 | parameter | val loss | repetition rate | broken character share |",
        "|---|---|---|---|---|",
    ]
    for name, result in results.items():
        lines.append(
            f"| {name} | {result['parameters']:,} | {result['val_loss']:.3f} "
            f"| {result['repetition_rate']:.3f} | {result['broken_share']:.3f} |"
        )
    for question in QUESTIONS:
        lines += ["", f"## {question}", ""]
        for name, result in results.items():
            output = result["outputs"][question]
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


def main():
    tokenizer = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(
        ROOT / LIGHT_DATA["vocab_path"]
    )
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    context_length = LIGHT_CONFIG["context_length"]
    val_loader = create_dataloader_v1(
        val_text,
        tokenizer,
        batch_size=64,
        max_length=context_length,
        stride=context_length,
        shuffle=False,
        drop_last=False,
    )
    prompts = many_review_prompts(val_text, PROMPT_COUNT)
    results = {}
    for name, (checkpoint_name, config) in MODELS.items():
        log(f"{name}: {checkpoint_name}")
        results[name] = measure(load(checkpoint_name, config), tokenizer, val_loader, prompts)
        log(f"{name}: val loss {results[name]['val_loss']:.3f}")
    (RESULTS_DIR / "before_after.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_markdown(results, RESULTS_DIR / "before_after.md")


if __name__ == "__main__":
    main()
