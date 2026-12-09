"""Broken-character share for several vocabulary sizes and two texts (Problem 1, figure 3).

Same measure as problem1_fragments.py: the share of non-space val characters whose bytes are
split across two or more tokens. Vocabulary sizes 500, 1,000, 2,000, 3,000, 5,000, each built
from the first 100,000 train chars and from all 1,378,687 train chars.

BPE adds one merge at a time and never looks at the target size until it stops, so the
vocabulary of size N is the first N - 260 merges of the largest one. The script trains the
largest size once per text and cuts it.

Run from the repository root (about 30 minutes on CPU):

    python experiments/problem1_vocab_sweep.py

Writes experiments/results/problem1_vocab_sweep.json and .md, and the largest vocabularies as
data/nsmc_bpe_vocab_5k_<100k|1.38M>.json (problem1_figures.py cuts the 100k one).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from problem1_fragments import (  # noqa: E402
    RESULTS_DIR,
    ROOT,
    BPETokenizer,
    bpe_token_spans,
    log,
    measure,
    train_bpe,
)
from src.bpe import BYTE_OFFSET, NUM_BYTES  # noqa: E402

SIZES = [500, 1000, 2000, 3000, 5000]
TEXTS = [("100k", 100_000), ("1.38M", None)]


def cut(tokenizer, vocab_size):
    """The vocabulary of size vocab_size: the first vocab_size - 260 merges."""
    small = BPETokenizer(vocab_size=vocab_size)
    small.merges = tokenizer.merges[: vocab_size - BYTE_OFFSET - NUM_BYTES]
    for rank in range(len(small.merges)):
        token_id = BYTE_OFFSET + NUM_BYTES + rank
        small.id_to_token[token_id] = tokenizer.id_to_token[token_id]
    return small


def main():
    train_text = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    results = {}
    for text_name, chars in TEXTS:
        corpus = train_text if chars is None else train_text[:chars]
        log(f"train {text_name}: vocab {max(SIZES)}, {len(corpus):,} chars")
        largest = train_bpe(corpus, max(SIZES))
        largest.save(ROOT / "data" / f"nsmc_bpe_vocab_5k_{text_name}.json")
        results[text_name] = {}
        for size in SIZES:
            tokenizer = cut(largest, size)
            m = measure(val_text, bpe_token_spans(tokenizer, val_text))
            results[text_name][size] = {
                "vocab_size": len(tokenizer),
                "share": m["split_share"],
                "tokens": m["tokens"],
            }
            log(f"  {text_name} {size}: share {m['split_share']:.3f}, vocab {len(tokenizer)}")
        (RESULTS_DIR / "problem1_vocab_sweep.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    lines = [
        "# vocab size별 multi-token character 비율 (tokenizer만)",
        "",
        "`experiments/problem1_vocab_sweep.py`가 잰 값이다. val 리뷰 전체, 공백을 뺀 글자.",
        "",
        "| vocab size | 10만 자로 만든 vocab | 138만 자로 만든 vocab |",
        "|---:|---:|---:|",
    ]
    for size in SIZES:
        a, b = results["100k"][size], results["1.38M"][size]
        lines.append(f"| {size:,} | {a['share']:.3f} | {b['share']:.3f} |")
    (RESULTS_DIR / "problem1_vocab_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
