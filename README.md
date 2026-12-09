# 처음 본 출력

<img src="experiments/figures/readme_opening.png" width="100%" alt="Day 8 Light 모델의 터미널 출력. ① 깨진 글자, ② 질문과 상관없는 리뷰, ③ 반복, ④ 1등 후보 1.5%에 번호가 붙어 있다">

<table>
<tr>
<td width="50%" valign="top"><h3>① 글자가 깨진다</h3><code>vocab_size</code>가 너무 작아서 글자가 fragment token으로 잘린 걸까?</td>
<td width="50%" valign="top"><h3>② 질문에 답하지 않는다</h3>다음 token 맞히기로만 학습했기 때문일까?</td>
</tr>
<tr>
<td valign="top"><h3>③ 같은 말을 반복한다</h3>greedy 때문일까, epoch나 dataset size가 모자라서일까?</td>
<td valign="top"><h3>④ 다음 token을 못 맞힌다</h3>epoch나 dataset size가 모자라서일까?</td>
</tr>
</table>

<br><br>

# stage 1: Light 모델 실험

independent variable을 하나씩 바꾸고, 같은 설정을 seed 4개로 학습했다. 두 설정의 seed 범위가 겹치지 않을 때만 "다르다"고 판단했다.

<br><br>

## Problem 4. 다음 token을 못 맞힌다

**가설:** 같은 text dataset으로 epoch를 늘려도, dataset size를 키워도 val loss가 내려간다.

<img src="experiments/figures/problem4_A_zoom.png" width="720" alt="A: 10만 자를 20 epoch 학습할 때 10 epoch 이후의 val loss">

<img src="experiments/figures/problem4_A_vs_B_val.png" width="720" alt="같은 글자 수를 읽었을 때 A(10만 자)와 B(138만 자)의 val loss">

**결론:** epoch를 늘리니 val loss는 예상대로 내려갔지만, 15 epoch부터는 seed spread 안에서만 움직였다. 같은 글자 수를 읽었을 때는 dataset size를 키운 B가 그 뒤로도 계속 내려갔다. epoch보다 dataset size의 효과가 컸다.

<br><br>

## Problem 3. 같은 말을 반복한다

<br><br>

## Problem 1. 글자가 깨진다

<br><br>

## Problem 2. 질문에 답하지 않는다

<br><br>

## ablation study: dropout, LayerNorm, shortcut, 모델 크기

<br><br>

# stage 1을 거친 모델

<br><br>

# stage 2: KoGPT2

<br><br>

# stage 3: 대화
