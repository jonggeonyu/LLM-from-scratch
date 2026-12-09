"""Which characters does each tokenizer keep whole? (experiments/logs/2026-12-09-problem1-v1.md)

Measures, on the val reviews (data/nsmc_lm_val.txt), the share of non-space characters that are
not kept whole: their UTF-8 bytes are split across two or more tokens, or they become <unk>.
No model is involved; this is the tokenizer layer only.

Tokenizers:
  - light 1k / 100k : the provided Light vocabulary (1,000 entries, first 100,000 train chars)
  - 3k / 100k        : 3,000 entries, same 100,000 chars
  - 1k / 1.38M       : 1,000 entries, all 1,378,687 train chars
  - KoGPT2           : skt/kogpt2-base-v2 tokenizer.json (51,200 entries)

Training and encoding use the same rules as src/bpe.py (most frequent pair, ties to the smaller
IDs, left-to-right merges without overlap). They run on a string with one character per token
ID, because str.replace merges left to right without overlap, like merge_pair. The script first
checks that this reproduces the provided Light vocabulary.

KoGPT2 needs the tokenizers package (experiments/requirements-kogpt2.txt) and
data/kogpt2/tokenizer.json from https://huggingface.co/skt/kogpt2-base-v2.

Run from the repository root (about 10 minutes on CPU):

    python experiments/problem1_fragments.py

Writes experiments/results/problem1_fragments.json, experiments/results/problem1_fragments.md,
and data/nsmc_bpe_vocab_<name>.json.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bpe import BYTE_OFFSET, NUM_BYTES, BPETokenizer  # noqa: E402
from src.configs import LIGHT_DATA  # noqa: E402

RESULTS_DIR = ROOT / "experiments" / "results"
KOGPT2_PATH = ROOT / "data" / "kogpt2" / "tokenizer.json"
QUESTION = "너는 어떤 걸로 학습된 모델이니?"
# One str character per token ID. 0x10000 keeps every ID clear of the surrogate range.
CHAR_BASE = 0x10000
OWN_RUNS = [
    # (name, vocab_size, train chars or None for all)
    ("1k_100k", 1000, 100_000),
    ("3k_100k", 3000, 100_000),
    ("1k_1.38M", 1000, None),
]


def log(message):
    print(message, flush=True)


def to_chars(ids):
    return "".join(chr(CHAR_BASE + i) for i in ids)


def byte_chars(text):
    return to_chars(b + BYTE_OFFSET for b in text.encode("utf-8"))


def train_bpe(corpus, vocab_size):
    tokenizer = BPETokenizer(vocab_size=vocab_size)
    s = byte_chars(corpus)
    while len(tokenizer.id_to_token) < vocab_size:
        counts = Counter(zip(s, s[1:], strict=False))
        if not counts:
            break
        pair = max(counts, key=lambda p: (counts[p], -ord(p[0]), -ord(p[1])))
        if counts[pair] < 2:
            break
        a, b = ord(pair[0]) - CHAR_BASE, ord(pair[1]) - CHAR_BASE
        new_id = len(tokenizer.id_to_token)
        new_token = tokenizer.id_to_token[a] + tokenizer.id_to_token[b]
        tokenizer.id_to_token[new_id] = new_token
        tokenizer.token_to_id[new_token] = new_id
        tokenizer.merges.append((a, b))
        s = s.replace(pair[0] + pair[1], chr(CHAR_BASE + new_id))
        if len(tokenizer.merges) % 200 == 0:
            log(f"  {len(tokenizer.merges)} merges")
    return tokenizer


def encode_bpe(tokenizer, text):
    s = byte_chars(text)
    for rank, (a, b) in enumerate(tokenizer.merges):
        s = s.replace(
            chr(CHAR_BASE + a) + chr(CHAR_BASE + b), chr(CHAR_BASE + BYTE_OFFSET + NUM_BYTES + rank)
        )
    return [ord(c) - CHAR_BASE for c in s]


def bpe_token_spans(tokenizer, text):
    """(start, end) character offsets of each token; a split character appears in two spans."""
    char_of_byte = []
    for i, ch in enumerate(text):
        char_of_byte.extend([i] * len(ch.encode("utf-8")))
    spans, pos = [], 0
    for token_id in encode_bpe(tokenizer, text):
        n = len(tokenizer.id_to_token[token_id])
        spans.append((char_of_byte[pos], char_of_byte[pos + n - 1] + 1, False))
        pos += n
    return spans


def kogpt2_token_spans(tokenizer, text):
    encoding = tokenizer.encode(text)
    return [
        (s, e, tok == "<unk>")
        for (s, e), tok in zip(encoding.offsets, encoding.tokens, strict=True)
    ]


def char_status(text, spans):
    """For each non-space character: 'whole', 'split', or 'unk'."""
    token_count = [0] * len(text)
    unk = [False] * len(text)
    for start, end, is_unk in spans:
        for i in range(start, end):
            token_count[i] += 1
            unk[i] = unk[i] or is_unk
    status = {}
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        status[i] = "unk" if unk[i] else ("split" if token_count[i] > 1 else "whole")
    return status


def measure(text, spans):
    status = char_status(text, spans)
    counts = Counter(status.values())
    total = len(status)
    split_chars = Counter(text[i] for i, s in status.items() if s == "split")
    unk_chars = Counter(text[i] for i, s in status.items() if s == "unk")
    return {
        "chars": total,
        "tokens": len(spans),
        "split": counts["split"],
        "unk": counts["unk"],
        "not_whole_share": (counts["split"] + counts["unk"]) / total,
        "split_share": counts["split"] / total,
        "unk_share": counts["unk"] / total,
        "distinct_split_chars": len(split_chars),
        "top_split_chars": split_chars.most_common(10),
        "top_unk_chars": unk_chars.most_common(10),
    }


def question_view(text, spans):
    status = char_status(text, spans)
    marked = "".join(
        ch if i not in status or status[i] == "whole" else f"[{ch}]" for i, ch in enumerate(text)
    )
    return {"marked": marked, "tokens": len(spans)}


def write_markdown(results, path):
    lines = [
        "# Problem 1: 글자째 남지 않은 글자의 비율 (tokenizer만)",
        "",
        "`experiments/problem1_fragments.py`가 잰 값이다. 모델은 쓰지 않았다.",
        "글: val 리뷰 전체(`data/nsmc_lm_val.txt`), 공백을 뺀 글자.",
        "조각: 한 글자의 byte가 token 두 개 이상에 나뉘어 들어감. unk: 글자가 `<unk>`가 됨.",
        "예측: `experiments/logs/2026-12-09-problem1-v1.md`.",
        "",
        "| tokenizer | vocab size | vocab을 만든 글 | 글자째 남지 않은 비율 | 조각 | unk | 조각난 글자 종류 | token 수 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in results["runs"].items():
        m = row["val"]
        lines.append(
            f"| {name} | {row['vocab_size']:,} | {row['source']} | {m['not_whole_share']:.3f} "
            f"| {m['split']:,} | {m['unk']:,} | {m['distinct_split_chars']:,} | {m['tokens']:,} |"
        )
    lines.extend(["", f"## 질문 한 문장: {QUESTION}", "", "`[ ]`는 글자째 남지 않은 글자다.", ""])
    lines.extend(["| tokenizer | 표시 | token 수 |", "|---|---|---:|"])
    for name, row in results["runs"].items():
        q = row["question"]
        lines.append(f"| {name} | {q['marked']} | {q['tokens']} |")
    lines.extend(["", "## 가장 많이 조각난 글자 (상위 10)", ""])
    for name, row in results["runs"].items():
        top = ", ".join(f"{c} {n}" for c, n in row["val"]["top_split_chars"]) or "없음"
        unk = ", ".join(f"{c} {n}" for c, n in row["val"]["top_unk_chars"]) or "없음"
        lines.append(f"- **{name}** 조각: {top}. unk: {unk}.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    train_text = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")
    val_text = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")
    provided = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(
        ROOT / LIGHT_DATA["vocab_path"]
    )

    results = {"runs": {}}
    for name, vocab_size, chars in OWN_RUNS:
        corpus = train_text if chars is None else train_text[:chars]
        log(f"train {name}: vocab {vocab_size}, {len(corpus):,} chars")
        tokenizer = train_bpe(corpus, vocab_size)
        if name == "1k_100k":
            if tokenizer.merges != provided.merges:
                raise SystemExit("fast BPE does not reproduce the provided Light vocabulary")
            log("  same merges as the provided Light vocabulary")
        tokenizer.save(ROOT / "data" / f"nsmc_bpe_vocab_{name}.json")
        results["runs"][name] = {
            "vocab_size": len(tokenizer),
            "source": f"train 앞 {len(corpus):,}자",
            "val": measure(val_text, bpe_token_spans(tokenizer, val_text)),
            "question": question_view(QUESTION, bpe_token_spans(tokenizer, QUESTION)),
        }

    log("KoGPT2")
    kogpt2 = Tokenizer.from_file(str(KOGPT2_PATH))
    results["runs"]["KoGPT2"] = {
        "vocab_size": kogpt2.get_vocab_size(),
        "source": "KoGPT2 학습 글",
        "val": measure(val_text, kogpt2_token_spans(kogpt2, val_text)),
        "question": question_view(QUESTION, kogpt2_token_spans(kogpt2, QUESTION)),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "problem1_fragments.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_markdown(results, RESULTS_DIR / "problem1_fragments.md")
    for name, row in results["runs"].items():
        log(f"{name}: not whole {row['val']['not_whole_share']:.3f}  {row['question']['marked']}")


if __name__ == "__main__":
    main()
