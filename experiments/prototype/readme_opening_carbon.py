"""PROTOTYPE (throwaway): the raw try_model.py output as a Carbon code window (variant F).

Uses the study site's own style: benjohnbill.github.io/assets/site.css (Ayu Light tokens,
SarasaMonoK font) and assets/code-window.css (Carbon frame). Same text as
experiments/logs/2026-12-08-light-first-try.md. Broken byte tokens and the top-1 probability
are red; the repeated phrases are marked. Headless Chrome draws each window; Pillow trims it.

    python experiments/prototype/readme_opening_carbon.py

Writes experiments/prototype/readme-opening-F-{1,2}.png.
"""

import html
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
SITE = HERE.parents[3] / "benjohnbill.github.io" / "assets"
CHROME = "google-chrome"
WIDTH = 1000

OUTPUTS = [
    [
        "> 너는 어떤 걸로 학습된 모델이니?",
        "  20 tokens: ['�' (bytes eb 84), '�' (bytes 88), '는', ' 어', '�' (bytes eb 96),"
        " '�' (bytes a4), ' �' (bytes 20 ea b1), '�' (bytes b8), '로', ' ', '학', '습',"
        " '�' (bytes eb 90), '�' (bytes 9c), ' 모', '�' (bytes eb 8d), '�' (bytes b8),"
        " '이', '니', '?']",
        "  next-token top 5:",
        "      1.5%  '이'",
        "      1.3%  '다.\\n'",
        "      1.3%  ' 영화'",
        "      1.3%  '거'",
        "      1.0%  ' '",
        "  (1) 이거리는 ㅌ이 없는건가 있는건가 있는건는건....",
        "      이 있는건는 OOO�이다. 이영화가 있는건",
    ],
    [
        "> 옹알이를 할 줄 아니..?",
        "  12 tokens: ['�' (bytes ec 98), '�' (bytes b9), '�' (bytes ec 95), '�' (bytes 8c),"
        " '이', '를', ' 할', ' �' (bytes 20 ec a4), '�' (bytes 84), ' 아니', '..', '?']",
        "  next-token top 5:",
        "      2.0%  '이'",
        "      1.6%  ' '",
        "      1.4%  ' 영화'",
        "      1.3%  '�' (bytes ec)",
        "      1.2%  '\\n'",
        "  (1) 이 없는건는건는건는건는건가 있는건가 있는건가 있는건가 있는건는건가 있는건는건는건가는",
    ],
]
BROKEN = re.compile(r"' ?�' \(bytes [0-9a-f ]+\)|OOO�")
TOP1 = re.compile(r"^(\s+)(\d\.\d%)")
REPEATED = re.compile(r"(?:[없있]는건(?:는건)*가?\s?){2,}")

PAGE = """<!doctype html><meta charset="utf-8">
<link rel="stylesheet" href="{site}/site.css">
<link rel="stylesheet" href="{site}/code-window.css">
<style>
@font-face {{ font-family: "SarasaMonoK Nerd Font"; src: url("{site}/fonts/sarasa-mono-k-latin.woff2"); }}
@font-face {{ font-family: "SarasaMonoK Nerd Font"; src: url("{site}/fonts/sarasa-mono-k-hangul.woff2");
  unicode-range: U+1100-11FF, U+3000-303F, U+3130-318F, U+AC00-D7A3, U+FF00-FFEF; }}
:root {{ color-scheme: light; }}
html, body {{ margin: 0; background: #fff; }}
body {{ padding: 8px 28px 36px; width: {width}px; box-sizing: border-box; }}
.broken {{ color: #e65050; font-weight: 700; }}
.dim {{ color: var(--ayu-light-comment); }}
.prompt {{ color: var(--ayu-light-keyword); font-weight: 700; }}
</style>
<div class="win"><div class="bar"><div class="lights"><i></i><i></i><i></i></div>
<div class="source">python experiments/try_model.py</div></div>
<pre class="hl"><code>{code}</code></pre></div>
"""


def color_line(line):
    if line.startswith(">"):
        return f'<span class="prompt">{html.escape(line)}</span>'
    escaped_parts = []
    position = 0
    for match in BROKEN.finditer(line):
        escaped_parts.append(color_rest(line[position : match.start()]))
        escaped_parts.append(f'<span class="broken">{html.escape(match.group())}</span>')
        position = match.end()
    escaped_parts.append(color_rest(line[position:]))
    colored = "".join(escaped_parts)
    if line.strip().startswith(("next-token", "20 tokens", "12 tokens")):
        colored = re.sub(r"^(\s*)([^\[]+)", r'\1<span class="dim">\2</span>', colored, count=1)
    return colored


def color_rest(text):
    text = html.escape(text)
    text = TOP1.sub(r'\1<span class="broken">\2</span>', text)
    return REPEATED.sub(lambda match: f"<mark>{match.group()}</mark>", text)


def draw(lines, path):
    code = "\n".join(color_line(line) for line in lines)
    page = PAGE.format(site=SITE.as_uri(), width=WIDTH, code=code)
    with tempfile.TemporaryDirectory() as folder:
        page_path = Path(folder) / "window.html"
        page_path.write_text(page, encoding="utf-8")
        subprocess.run(
            [CHROME, "--headless=new", "--hide-scrollbars", "--force-device-scale-factor=2",
             f"--window-size={WIDTH},900", f"--screenshot={path}", page_path.as_uri()],
            check=True, capture_output=True,
        )  # fmt: skip
    image = Image.open(path).convert("RGB")
    box = ImageChops.difference(image, Image.new("RGB", image.size, "white")).getbbox()
    assert box is not None, "the screenshot is blank"
    (_, top, _, bottom) = box
    image.crop((0, max(0, top - 40), image.width, min(image.height, bottom + 40))).save(path)


def main():
    for number, lines in enumerate(OUTPUTS, start=1):
        draw(lines, HERE / f"readme-opening-F-{number}.png")


if __name__ == "__main__":
    main()
