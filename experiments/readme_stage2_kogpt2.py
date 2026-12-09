"""The README's stage 2 picture: KoGPT2's try_model.py output, as it was published.

Same window, question, seed, and temperatures as experiments/readme_stage1_model.py, so the
three pictures (opening, stage 1 model, KoGPT2) line up. The text is captured while this
script runs, not typed by hand.

    python experiments/readme_stage2_kogpt2.py

Writes experiments/figures/readme_stage2_kogpt2.png.
"""

from readme_stage1_model import HERE, SENTENCES, draw_model_window

COMMAND = "python experiments/try_model.py … --scale kogpt2 --seed 0 --temperatures 0 0.5"
MODEL_NOTE = "KoGPT2 · parameter 125,164,032 · 한국어 글 40 GB 이상 · fine-tuning 없음"

# (sentence, text to tint, Problem number, which lines; see readme_stage1_model.MARKS).
# The greedy output first asks a question back (2), then repeats it (3).
MARKS = [
    (SENTENCES[0], "'▁학습', '된', '▁모델'", 1, "all"),
    (SENTENCES[0], "29.6%  '\"\\n'", 4, "all"),
    (SENTENCES[0], "그럼, 그건 뭐지?", 2, "first"),
    (SENTENCES[0], "그럼, 그건 뭐지?", 3, "after_first"),
]


def main():
    draw_model_window(
        "kogpt2", MARKS, MODEL_NOTE, COMMAND, HERE / "figures" / "readme_stage2_kogpt2.png"
    )


if __name__ == "__main__":
    main()
