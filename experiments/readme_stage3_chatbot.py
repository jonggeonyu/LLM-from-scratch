"""The README's Chatbot_data pictures: Basic fine-tuned on Chatbot_data, without and with eos.

Same window, question, seed, and temperatures as experiments/readme_stage1_model.py. The
models are seed 42 of experiments/chatbot_eos.py. try_model.py asks each question as
"Q: {question}\\nA:" and prints the answer alone; the text is captured while this script runs.

    python experiments/readme_stage3_chatbot.py

Writes experiments/figures/readme_stage3_no_eos.png and readme_stage3_eos.png.
"""

from readme_stage1_model import HERE, SENTENCES, draw_model_window

FRAGMENTS = "'�' (bytes eb 8d), '�' (bytes b8)"

# scale -> (marks, note, picture). A mark: (sentence, text to tint, Problem number, which
# occurrences carry the number).
WINDOWS = {
    "chatbot_no_eos": (
        [
            (SENTENCES[0], FRAGMENTS, 1, "all"),
            (SENTENCES[0], "2.9%  ' 그'", 2, "all"),
            (SENTENCES[0], "그럴 때가 있죠.", 4, "all"),
            (SENTENCES[0], "Q: 짝녀한테 연락해줘.", 3, "all"),
        ],
        "Basic + Chatbot_data fine-tuning · eos 없음 · seed 42 · 질문은 \"Q: 질문\\nA:\"로 넣음",
        "readme_stage3_no_eos.png",
    ),
    "chatbot_eos": (
        [
            (SENTENCES[0], FRAGMENTS, 1, "all"),
            (SENTENCES[0], "4.9%  ' 그'", 2, "all"),
            (SENTENCES[0], "그럴 수도 있어요.", 4, "all"),
        ],
        "Basic + Chatbot_data fine-tuning · eos 있음 · seed 42 · 질문은 \"Q: 질문\\nA:\"로 넣음",
        "readme_stage3_eos.png",
    ),
}


def main():
    for (scale, (marks, note, picture)) in WINDOWS.items():
        command = f"python experiments/try_model.py … --scale {scale} --seed 0 --temperatures 0 0.5"
        draw_model_window(scale, marks, note, command, HERE / "figures" / picture)


if __name__ == "__main__":
    main()
