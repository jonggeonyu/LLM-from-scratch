"""The README's opening picture: the Day 8 Light model's raw try_model.py output.

Both questions in one Carbon code window, in the study site's style (benjohnbill.github.io
assets/site.css and assets/code-window.css, Ayu Light). Same text as
experiments/logs/2026-12-08-light-first-try.md. Only the four Problem spots get the site's mark
tint and a circled number; the README's Problem grid repeats the numbers. Headless Chrome draws
the window; Pillow trims the white margin.

    python experiments/readme_opening.py

Writes experiments/figures/readme_opening.png.
"""

import html
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
SITE = HERE.parents[2] / "benjohnbill.github.io" / "assets"
MODEL_NOTE = "Day 8 Light · parameter 660,224 · NSMC 리뷰 10만 자 · 5 epoch"
WIDTH = 900

# Each line is a list of (text, problem number or None). Numbered pieces are tinted and tagged.
LINES = [
    [("> 너는 어떤 걸로 학습된 모델이니?", None)],
    [
        (
            "  20 tokens: ['�' (bytes eb 84), '�' (bytes 88), '는', ' 어', '�' (bytes eb 96),"
            " '�' (bytes a4), ' �' (bytes 20 ea b1), '�' (bytes b8), '로', ' ', '학', '습',"
            " '�' (bytes eb 90), '�' (bytes 9c), ' 모', '�' (bytes eb 8d), '�' (bytes b8),"
            " '이', '니', '?']",
            None,
        )
    ],
    [("  next-token top 5:", None)],
    [("      ", None), ("1.5%  '이'", 4)],
    [("      1.3%  '다.\\n'", None)],
    [("      1.3%  ' 영화'", None)],
    [("      1.3%  '거'", None)],
    [("      1.0%  ' '", None)],
    [("  (1) ", None), ("이거리는 ㅌ이 없는건가 있는건가 있는건는건....", 2)],
    [("      이 있는건는 ", None), ("OOO�", 1), ("이다. 이영화가 있는건", None)],
    [("", None)],
    [("> 옹알이를 할 줄 아니..?", None)],
    [
        (
            "  12 tokens: ['�' (bytes ec 98), '�' (bytes b9), '�' (bytes ec 95), '�' (bytes 8c),"
            " '이', '를', ' 할', ' �' (bytes 20 ec a4), '�' (bytes 84), ' 아니', '..', '?']",
            None,
        )
    ],
    [("  next-token top 5:", None)],
    [("      2.0%  '이'", None)],
    [("      1.6%  ' '", None)],
    [("      1.4%  ' 영화'", None)],
    [("      1.3%  '�' (bytes ec)", None)],
    [("      1.2%  '\\n'", None)],
    [
        ("  (1) 이 ", None),
        ("없는건는건는건는건는건가 있는건가 있는건가 있는건가 있는건는건가 있는건는건는건가", 3),
        ("는", None),
    ],
]
NUMBERS = {1: "①", 2: "②", 3: "③", 4: "④"}
DIM_PREFIXES = ("next-token", "20 tokens", "12 tokens")

PAGE = """<!doctype html><meta charset="utf-8">
<link rel="stylesheet" href="{site}/site.css">
<link rel="stylesheet" href="{site}/code-window.css">
<style>
@font-face {{ font-family: "SarasaMonoK Nerd Font"; src: url("{site}/fonts/sarasa-mono-k-latin.woff2"); }}
@font-face {{ font-family: "SarasaMonoK Nerd Font"; src: url("{site}/fonts/sarasa-mono-k-hangul.woff2");
  unicode-range: U+1100-11FF, U+3000-303F, U+3130-318F, U+AC00-D7A3, U+FF00-FFEF; }}
:root {{ color-scheme: light; }}
html, body {{ margin: 0; background: #fff; }}
body {{ padding: 4px 30px 40px; width: {width}px; box-sizing: border-box; }}
.win pre.hl {{ font-size: 16px; color: #5c6166; }}
.dim {{ color: #8a9199; }}
.prompt {{ color: #3f3f3f; font-weight: 700; }}
.num {{ color: var(--ayu-light-keyword); font-weight: 700; font-size: 17px; margin-left: 2px; }}
.foot {{ text-align: right; color: #8a9199; font: 13px/1.4 var(--font-block); padding: 0 1.2rem .8rem; }}
</style>
<div class="win"><div class="bar"><div class="lights"><i></i><i></i><i></i></div>
<div class="source">python experiments/try_model.py</div></div>
<pre class="hl"><code>{code}</code></pre><div class="foot">{note}</div></div>
"""


def render_line(pieces):
    whole = "".join(text for text, _ in pieces)
    if whole.startswith(">"):
        return f'<span class="prompt">{html.escape(whole)}</span>'
    if whole.strip().startswith(DIM_PREFIXES):
        return f'<span class="dim">{html.escape(whole)}</span>'
    parts = []
    for text, number in pieces:
        if number is None:
            parts.append(html.escape(text))
        else:
            parts.append(
                f'<mark>{html.escape(text)}</mark><span class="num">{NUMBERS[number]}</span>'
            )
    return "".join(parts)


def main():
    path = HERE / "figures" / "readme_opening.png"
    code = "\n".join(render_line(line) for line in LINES)
    page = PAGE.format(site=SITE.as_uri(), width=WIDTH, code=code, note=html.escape(MODEL_NOTE))
    with tempfile.TemporaryDirectory() as folder:
        page_path = Path(folder) / "window.html"
        page_path.write_text(page, encoding="utf-8")
        subprocess.run(
            ["google-chrome", "--headless=new", "--hide-scrollbars", "--force-device-scale-factor=3",
             f"--window-size={WIDTH},1400", f"--screenshot={path}", page_path.as_uri()],
            check=True, capture_output=True,
        )  # fmt: skip
    image = Image.open(path).convert("RGB")
    box = ImageChops.difference(image, Image.new("RGB", image.size, "white")).getbbox()
    assert box is not None, "the screenshot is blank"
    (left, top, right, bottom) = box
    margin = 12
    image.crop((max(0, left - margin), max(0, top - margin), right + margin, bottom + margin)).save(
        path
    )


if __name__ == "__main__":
    main()
