"""Measurements behind the explanations in docs/ablation-study.md.

On the first 25,600 val tokens (400 windows of 64), per checkpoint of the A setting (100,000
chars, 20 epochs), training seeds 42, 1, 2, 3:

    top1            mean probability of the top-1 token
    top1_correct    share of positions where the top-1 token is the next token
    loss_right      mean cross entropy where the top-1 token is right
    loss_wrong      mean cross entropy where the top-1 token is wrong

Settings: A (dropout 0.1), dropout 0, dropout 0.3, LayerNorm off. Also greedy outputs of A and
shortcut off (seed 42) for the first three val review prompts. Trains nothing.

    python experiments/ablation_explain.py

Writes experiments/results/ablation_explain.json.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from light_more_training import LIGHT_CONFIG, LIGHT_DATA, RESULTS_DIR, ROOT, BPETokenizer  # noqa: E402
from parts_and_size import without_layernorm, without_shortcut  # noqa: E402
from problem3_repetition import greedy_with_top1, load_model  # noqa: E402
from repetition_noise import many_review_prompts  # noqa: E402

from train import load_checkpoint  # noqa: E402

VAL_WINDOWS = 400
SEEDS = [42, 1, 2, 3]
SETTINGS = {
    "A": ("exp_light_A", None),
    "dropout_0": ("exp_light_dropout_0", None),
    "dropout_0.3": ("exp_light_dropout_0.3", None),
    "no_layernorm": ("exp_light_no_layernorm", without_layernorm),
}
EXAMPLE_PROMPTS = 3

state = {}


def checkpoint(stem, seed, build_model):
    name = f"{stem}.pth" if seed == 42 else f"{stem}_seed{seed}.pth"
    if build_model is None:
        return load_model(name)
    model = build_model()
    load_checkpoint(model, None, ROOT / "data" / name, "cpu")
    model.eval()
    return model


def tokenizer():
    return BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])


def setup():
    torch.set_num_threads(1)
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    context_length = LIGHT_CONFIG["context_length"]
    ids = tokenizer().encode(val_text)[: VAL_WINDOWS * context_length + 1]
    state["inputs"] = torch.tensor(ids[:-1]).view(-1, context_length)
    state["targets"] = torch.tensor(ids[1:]).view(-1, context_length)


def measure(job):
    (setting, seed) = job
    (stem, build_model) = SETTINGS[setting]
    model = checkpoint(stem, seed, build_model)
    with torch.no_grad():
        probabilities = torch.softmax(model(state["inputs"]), dim=-1)
    top1 = probabilities.max(dim=-1).values
    right = probabilities.argmax(dim=-1) == state["targets"]
    losses = -probabilities.gather(-1, state["targets"].unsqueeze(-1)).squeeze(-1).log()
    row = {
        "top1": top1.mean().item(),
        "top1_correct": right.float().mean().item(),
        "loss_right": losses[right].mean().item(),
        "loss_wrong": losses[~right].mean().item(),
    }
    return (setting, seed, row)


def shortcut_examples():
    tok = tokenizer()
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    models = {
        "A": checkpoint("exp_light_A", 42, None),
        "no_shortcut": checkpoint("exp_light_no_shortcut", 42, without_shortcut),
    }
    examples = []
    for prompt in many_review_prompts(val_text, EXAMPLE_PROMPTS):
        row = {"prompt": prompt}
        for name, model in models.items():
            (new_ids, _) = greedy_with_top1(model, tok.encode(prompt))
            row[name] = tok.decode(new_ids)
        examples.append(row)
    return examples


def main():
    jobs = [(setting, seed) for setting in SETTINGS for seed in SEEDS]
    by_setting = {}
    with Pool(8, initializer=setup) as pool:
        for setting, seed, row in pool.imap_unordered(measure, jobs):
            by_setting.setdefault(setting, {})[str(seed)] = row
    output = {
        "settings": {
            setting: {str(seed): by_setting[setting][str(seed)] for seed in SEEDS}
            for setting in SETTINGS
        },
        "shortcut_examples": shortcut_examples(),
    }
    (RESULTS_DIR / "ablation_explain.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
