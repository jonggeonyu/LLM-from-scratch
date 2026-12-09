"""The README's "Basic: epoch와 temperature, dataset size를 조정한 모델" picture: try_model.py output.

Same window as experiments/readme_opening.py and the same question. The text is what
try_model.py prints for the question (COMMAND; "…" stands for it), captured while this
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
from try_model import CHAT_SCALES, load_model, run_sentences  # noqa: E402

SENTENCES = ["너는 어떤 걸로 학습된 모델이니?"]
SEED = 0
TEMPERATURES = [0.0, 0.5]
COMMAND = "python experiments/try_model.py … --scale basic --seed 0 --temperatures 0 0.5"
MODEL_NOTE = "Basic · parameter 2,954,112 · NSMC 리뷰 138만 자 · 12 epoch (early stopping)"
OUTPUT_LABELS = ("  (greedy) ", "  (t=0.5) ")

# (sentence, text to tint, Problem number, which lines). Lines: "all" tints and numbers every
# line with the text; "last" tints them all and numbers the last; "first" tints and numbers
# only the first; "after_first" tints the lines after the first and numbers the last.
MARKS = [
    (SENTENCES[0], "'�' (bytes eb 8d), '�' (bytes b8)", 1, "all"),
    (SENTENCES[0], "3.4%  ')'", 2, "all"),
    (SENTENCES[0], ")을 다행을 준다.", 4, "all"),
    (SENTENCES[0], "어설픈", 3, "last"),
]


def captured_output(scale, chat):
    # One token at a time gains nothing from more threads, and one thread leaves the other
    # cores to any training that runs at the same time.
    torch.set_num_threads(1)
    (model, tokenizer, config) = load_model(scale)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        run_sentences(
            model, tokenizer, config["context_length"], SENTENCES, TEMPERATURES, SEED, chat
        )
    return buffer.getvalue()


def without_question(text, sentence, chat):
    """An output line's text after its question. A chat model prints the answer alone."""
    if chat:
        return text.lstrip()
    else:
        assert text.startswith(sentence), text
        return text[len(sentence) :]


def window_lines(output, chat):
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
            text = without_question(line[len(label) :], sentence, chat)
            blocks[sentence].append((label + text).rstrip())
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


def show_number_on(where, i, first_line, last_line):
    """Whether line i of a mark shows the number, or None when the line is not tinted."""
    if where == "all":
        return True
    elif where == "last":
        return i == last_line
    elif where == "first":
        if i == first_line:
            return True
        else:
            return None
    elif where == "after_first":
        if i != first_line:
            return i == last_line
        else:
            return None
    else:
        raise ValueError(where)


def mark_block(sentence, lines, all_marks):
    marks = [mark for mark in all_marks if mark[0] == sentence]
    result = []
    for i, line in enumerate(lines):
        line_marks = []
        for _, text, number, where in marks:
            if text not in line:
                continue
            lines_with_text = [j for j, other in enumerate(lines) if text in other]
            show_number = show_number_on(where, i, lines_with_text[0], lines_with_text[-1])
            if show_number is not None:
                line_marks.append((text, number, show_number))
        result.append(marked(line, line_marks))
    return result


def draw_model_window(scale, marks, note, command, path):
    """The terminal window of try_model.py for SENTENCES, with the Problem marks, saved at path."""
    chat = scale in CHAT_SCALES
    blocks = window_lines(captured_output(scale, chat), chat)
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
