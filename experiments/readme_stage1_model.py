"""The README's "stage 1을 거친 모델" picture: the Basic model's try_model.py output.

Same window as experiments/readme_opening.py and the same two questions. The text is what
try_model.py prints for the two questions (COMMAND; "…" stands for them), captured while this
script runs, not typed by hand. As in the opening picture, each output line drops the question
that the "> " line above already shows. The four Problem spots get the same tint and circled
numbers as the opening picture.

    python experiments/readme_stage1_model.py

Writes experiments/figures/readme_stage1_model.png.
"""

import contextlib
import io
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from readme_opening import draw_window  # noqa: E402
from try_model import load_model, run_sentences  # noqa: E402

SENTENCES = ["너는 어떤 걸로 학습된 모델이니?", "옹알이를 할 줄 아니..?"]
SEED = 0
TEMPERATURES = [0.0, 0.5]
COMMAND = "python experiments/try_model.py … --scale basic --seed 0 --temperatures 0 0.5"
MODEL_NOTE = "Basic · parameter 2,954,112 · NSMC 리뷰 138만 자 · 12 epoch (early stopping)"
OUTPUT_LABELS = ("  (greedy) ", "  (t=0.5) ")

# (sentence, text to tint, Problem number, which occurrences carry the number)
MARKS = [
    (SENTENCES[0], "'�' (bytes eb 8d), '�' (bytes b8)", 1, "all"),
    (SENTENCES[0], "3.4%  ')'", 4, "all"),
    (SENTENCES[0], ")을 다행을 준다.", 2, "all"),
    (SENTENCES[1], "'�' (bytes ec 98), '�' (bytes b9)", 1, "all"),
    (SENTENCES[1], "정말 재미있어요", 3, "last"),
]


def captured_output(scale):
    # One token at a time gains nothing from more threads, and one thread leaves the other
    # cores to any training that runs at the same time.
    torch.set_num_threads(1)
    (model, tokenizer, config) = load_model(scale)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        run_sentences(model, tokenizer, config["context_length"], SENTENCES, TEMPERATURES, SEED)
    return buffer.getvalue()


def window_lines(output):
    """Plain text lines per sentence, outputs without the question, continuations indented."""
    blocks = {}
    sentence = None
    indent = None
    for line in output.splitlines():
        if line.startswith("> "):
            sentence = line[2:]
            blocks[sentence] = [line]
            indent = None
        elif sentence is None:
            continue
        elif line.startswith(OUTPUT_LABELS):
            label = next(label for label in OUTPUT_LABELS if line.startswith(label))
            text = line[len(label) :]
            assert text.startswith(sentence), line
            blocks[sentence].append((label + text[len(sentence) :]).rstrip())
            indent = " " * len(label)
        elif indent is None:
            blocks[sentence].append(line)
        else:
            blocks[sentence].append((indent + line).rstrip())
    for lines in blocks.values():
        while lines[-1] == "":
            lines.pop()
    return blocks


def marked(line, marks):
    """Split one line into (text, number, show_number) pieces at the marks it contains."""
    pieces = [(line, None)]
    for text, number, show_number in marks:
        split = []
        for piece in pieces:
            if piece[1] is not None or text not in piece[0]:
                split.append(piece)
                continue
            (before, _, after) = piece[0].partition(text)
            if before:
                split.append((before, None))
            split.append((text, number, show_number))
            if after:
                split.append((after, None))
        pieces = split
    return pieces


def mark_block(sentence, lines, all_marks):
    marks = [mark for mark in all_marks if mark[0] == sentence]
    last_line = {}
    for _, text, _, where in marks:
        if where == "last":
            last_line[text] = max(i for i, line in enumerate(lines) if text in line)
    result = []
    for i, line in enumerate(lines):
        line_marks = []
        for _, text, number, where in marks:
            if text in line:
                line_marks.append((text, number, where == "all" or i == last_line[text]))
        result.append(marked(line, line_marks))
    return result


def draw_model_window(scale, marks, note, command, path):
    """The terminal window of try_model.py for SENTENCES, with the Problem marks, saved at path."""
    blocks = window_lines(captured_output(scale))
    for _, text, _, _ in marks:
        assert any(text in line for lines in blocks.values() for line in lines), text
    lines = []
    for sentence in SENTENCES:
        if lines:
            lines.append([("", None)])
        lines.extend(mark_block(sentence, blocks[sentence], marks))
    draw_window(lines, note, command, path)


def main():
    draw_model_window(
        "basic", MARKS, MODEL_NOTE, COMMAND, HERE / "figures" / "readme_stage1_model.png"
    )


if __name__ == "__main__":
    main()
