"""The README's eos picture: one Chatbot_data pair as training token IDs, without and with eos.

The first pair of ChatbotData.csv, encoded by pair_ids of experiments/chatbot_eos.py with the
Basic tokenizer, as the fine-tuning saw it, in the same code window as the README's other
pictures. The tokens both variants share are plain; the answer's last token is tinted. "다음 정답"
marks the correct next token after it: without eos, the first token of the next pair; with
eos, eos.

    python experiments/readme_stage3_eos_tokens.py

Writes experiments/figures/readme_stage3_eos_tokens.png.
"""

import csv
import html
from itertools import islice

from chatbot_eos import BASIC_DATA, DATA_PATH, load_tokenizer, pair_ids
from readme_opening import FONT_FACES, HERE, SITE, WIDTH, screenshot

SUBSCRIPTS = "₁₂₃₄"
SOURCE = "experiments/chatbot_eos.py · pair_ids(…)"
NOTE = "ChatbotData.csv 첫 pair · Basic tokenizer (vocab_size 3,000) · 위: token, 아래: token ID"

# variant -> (tag, how the pair was built, what the correct next token makes the model do, tone)
ROWS = {
    "no_eos": ("eos 없음", "tokenizing 뒤에 eos를 붙이지 않는다", "답 뒤에 질문을 지어낸다", "bad"),
    "eos": ("eos 있음", "tokenizing 뒤에 eos를 붙인다", "생성이 여기서 멈춘다", "good"),
}

PAGE = (
    """<!doctype html><meta charset="utf-8">
<link rel="stylesheet" href="{site}/site.css">
<link rel="stylesheet" href="{site}/code-window.css">
<style>
"""
    + FONT_FACES
    + """
:root {{ color-scheme: light; }}
html, body {{ margin: 0; background: #fff; }}
body {{ padding: 4px 30px 40px; width: {width}px; box-sizing: border-box; }}
.pairs {{ padding: .9rem 1.2rem 1rem; color: #5c6166; font: 15px/1.4 var(--font-block); }}
.row + .row {{ margin-top: 22px; padding-top: 18px; border-top: 1px dashed #e6e6e6; }}
.head {{ display: flex; align-items: baseline; gap: 10px; }}
.tag {{ padding: 1px 8px; border-radius: 4px; background: #f0f1f2; color: #3f3f3f; font-weight: 700; }}
.how {{ color: #8a9199; font-size: 14px; }}
.tokens {{ display: flex; align-items: flex-end; gap: 3px; margin-top: 30px; }}
.token {{ position: relative; display: flex; flex-direction: column; align-items: center; min-width: 32px;
  padding: 4px 5px 2px; border: 1px solid transparent; border-radius: 5px; background: #f3f4f5; white-space: pre; }}
.token small {{ color: #8a9199; font-size: 11px; }}
.token.last {{ background: #fff1c2; color: #3f3f3f; }}
.token.eos {{ background: #ffe8d6; border-color: var(--ayu-light-keyword); color: var(--ayu-light-keyword); font-weight: 700; }}
.token.ahead {{ margin-left: 14px; background: transparent; border: 1px dashed var(--ayu-light-property);
  color: var(--ayu-light-property); }}
.token.ahead::before {{ content: "다음 pair"; position: absolute; top: 100%; left: 50%; transform: translateX(-50%);
  margin-top: 3px; color: #8a9199; font-size: 11px; white-space: nowrap; }}
.token .answer {{ position: absolute; bottom: 100%; left: 50%; transform: translateX(-50%); margin-bottom: 4px;
  font-size: 12px; font-weight: 700; white-space: nowrap; }}
.effect {{ margin-top: 22px; font-size: 14px; }}
.bad {{ color: var(--ayu-light-property); }}
.good {{ color: var(--ayu-light-keyword); }}
.foot {{ text-align: right; color: #8a9199; font: 13px/1.4 var(--font-block); padding: 0 1.2rem .8rem; }}
</style>
<div class="win"><div class="bar"><div class="lights"><i></i><i></i><i></i></div>
<div class="source">{source}</div></div>
<div class="pairs">{rows}</div><div class="foot">{note}</div></div>
"""
)


def token_labels(tokenizer, ids):
    """One label per token. Fragment tokens get their character with a subscript."""
    eos_id = tokenizer.get_eos_id()
    labels = []
    i = 0
    while i < len(ids):
        if ids[i] == eos_id:
            labels.append("eos")
            i += 1
            continue
        text = tokenizer.decode([ids[i]])
        if "\ufffd" not in text:
            labels.append(text.replace(" ", "␣").replace("\n", "⏎"))
            i += 1
            continue
        end = i
        while end < len(ids) and "\ufffd" in tokenizer.decode([ids[end]]):
            end += 1
        character = tokenizer.decode(ids[i:end]).strip()
        labels.extend(f"{character}{SUBSCRIPTS[k]}" for k in range(end - i))
        i = end
    return labels


def render_row(tokenizer, ids, next_id, shared_count, variant):
    """One variant: its tokens, the next pair's first token if it is the answer, and the effect."""
    (tag, how, effect, tone) = ROWS[variant]
    eos_id = tokenizer.get_eos_id()
    sequence = ids + [next_id]
    labels = token_labels(tokenizer, sequence)
    last = len(ids) - 2 if ids[-1] == eos_id else len(ids) - 1
    shown = sequence if last + 1 == len(ids) else ids
    boxes = []
    for (k, token_id) in enumerate(shown):
        kind = (
            "ahead" if k == len(ids)
            else "eos" if token_id == eos_id
            else "last" if k >= shared_count
            else ""
        )  # fmt: skip
        answer = f'<span class="answer {tone}">다음 정답 ↓</span>' if k == last + 1 else ""
        boxes.append(
            f'<span class="token {kind}">{answer}{html.escape(labels[k])}<small>{token_id}</small></span>'
        )
    effect_line = f"'{labels[last]}' 다음 정답이 {labels[last + 1]} → {effect}"
    return (
        f'<div class="row"><div class="head"><span class="tag">{tag}</span>'
        f'<span class="how">{html.escape(how)}</span></div>'
        f'<div class="tokens">{"".join(boxes)}</div>'
        f'<div class="effect {tone}">{html.escape(effect_line)}</div></div>'
    )


def main():
    tokenizer = load_tokenizer(BASIC_DATA["vocab_path"])
    with open(DATA_PATH, encoding="utf-8") as file:
        ((question, answer), (next_question, next_answer)) = [
            (row["Q"], row["A"]) for row in islice(csv.DictReader(file), 2)
        ]
    ids = {variant: pair_ids(tokenizer, question, answer, variant) for variant in ROWS}
    shared_count = 0
    while ids["eos"][shared_count] == ids["no_eos"][shared_count]:
        shared_count += 1
    rows = [
        render_row(
            tokenizer,
            ids[variant],
            pair_ids(tokenizer, next_question, next_answer, variant)[0],
            shared_count,
            variant,
        )
        for variant in ROWS
    ]
    page = PAGE.format(
        site=SITE.as_uri(),
        width=WIDTH,
        source=html.escape(SOURCE),
        rows="\n".join(rows),
        note=html.escape(NOTE),
    )
    screenshot(page, HERE / "figures" / "readme_stage3_eos_tokens.png")


if __name__ == "__main__":
    main()
