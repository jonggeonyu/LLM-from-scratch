"""PROTOTYPE (throwaway): chat-bubble picture for README opening variant C.

Draws the Day 8 Light model's two answers as chat bubbles, with the broken parts in red.
Run from the repository root:

    python experiments/prototype/readme_opening_chat.py

Writes experiments/prototype/readme-opening-C.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

FONT = ["Noto Sans CJK KR", "DejaVu Sans"]
OUT = Path(__file__).resolve().parent / "readme-opening-C.png"
RED = "#d1242f"

# Each answer line is a list of (text, broken) segments.
CHATS = [
    (
        "너는 어떤 걸로 학습된 모델이니?",
        [
            [("이거리는 ㅌ이 ", False), ("없는건가 있는건가 있는건는건", True), ("....", False)],
            [("이 있는건는 ", False), ("OOO�", True), ("이다. 이영화가 있는건", False)],
        ],
        "다음 token 1등 후보의 확률: 1.5%",
    ),
    (
        "옹알이를 할 줄 아니..?",
        [
            [("이 ", False), ("없는건는건는건는건는건가 있는건가", True)],
            [("있는건가 있는건가 있는건는건가 있는건는건는건가는", True)],
        ],
        None,
    ),
]


def main():
    width = 900
    height = 470
    figure = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    axis = figure.add_axes((0, 0, 1, 1))
    axis.set_xlim(0, width)
    axis.set_ylim(height, 0)
    axis.axis("off")
    renderer = figure.canvas.get_renderer()  # pyright: ignore[reportAttributeAccessIssue]

    def text_width(artist):
        box = artist.get_window_extent(renderer)
        return box.width

    y = 30
    for question, answer_lines, note in CHATS:
        q = axis.text(0, 0, question, fontsize=17, family=FONT, color="white", va="top")
        q_width = text_width(q)
        q.set_position((width - 40 - q_width, y + 12))
        axis.add_patch(
            FancyBboxPatch(
                (width - 56 - q_width, y),
                q_width + 32,
                48,
                boxstyle="round,pad=0,rounding_size=18",
                color="#2f6feb",
            )
        )
        y += 78

        line_height = 40
        bubble_top = y
        widest = 0
        for line in answer_lines:
            x = 56
            for text, broken in line:
                artist = axis.text(
                    x,
                    y + 12,
                    text,
                    fontsize=20,
                    family=FONT,
                    va="top",
                    color=RED if broken else "#1f2328",
                    weight="bold" if broken else "normal",
                )
                x += text_width(artist)
            widest = max(widest, x - 56)
            y += line_height
        axis.add_patch(
            FancyBboxPatch(
                (40, bubble_top),
                widest + 32,
                y - bubble_top + 14,
                boxstyle="round,pad=0,rounding_size=18",
                color="#eaeef2",
                zorder=0,
            )
        )
        y += 22
        if note:
            axis.text(48, y, note, fontsize=13, family=FONT, color="#59636e", va="top")
            y += 30
        y += 24

    figure.savefig(OUT, dpi=100)


if __name__ == "__main__":
    main()
