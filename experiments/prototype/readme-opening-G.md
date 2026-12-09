<!-- PROTOTYPE (throwaway): README opening, variant G "one window, numbered spots".
Below the picture: three ways to list the four Problems (G1 table, G2 2x2 grid, G3 definition list). Pick one. -->

# 처음 본 출력

Day 8까지 구현한 Light 모델(parameter 660,224, NSMC 리뷰 10만 자, 5 epoch)에게 직접 물었다.

<img src="readme-opening-G.png" width="100%" alt="한 터미널 화면의 두 질문과 답. ① 깨진 글자, ② 질문과 상관없는 리뷰, ③ 반복, ④ 1등 후보 1.5%에 번호가 붙어 있다">

<sub>G1. 표</sub>

| | Problem | 의심한 것 | |
|:-:|---|---|---|
| **①** | **글자가 깨진다** | `vocab_size`가 너무 작아서 글자가 fragment token으로 잘린 걸까? | [stage 1](../../README.md#problem-1-글자가-깨진다) |
| **②** | **질문에 답하지 않는다** | 다음 token 맞히기로만 학습했기 때문일까? | [stage 1](../../README.md#problem-2-질문에-답하지-않는다) |
| **③** | **같은 말을 반복한다** | greedy 때문일까, epoch나 dataset size가 모자라서일까? | [stage 1](../../README.md#problem-3-같은-말을-반복한다) |
| **④** | **다음 token을 못 맞힌다** | epoch나 dataset size가 모자라서일까? | [stage 1](../../README.md#problem-4-다음-token을-못-맞힌다) |

---

<sub>G2. 2×2 칸</sub>

<table>
<tr>
<td width="50%"><h3>① 글자가 깨진다</h3><code>vocab_size</code>가 너무 작아서 글자가 fragment token으로 잘린 걸까?<br><a href="../../README.md#problem-1-글자가-깨진다">stage 1에서 확인</a></td>
<td width="50%"><h3>② 질문에 답하지 않는다</h3>다음 token 맞히기로만 학습했기 때문일까?<br><a href="../../README.md#problem-2-질문에-답하지-않는다">stage 1에서 확인</a></td>
</tr>
<tr>
<td><h3>③ 같은 말을 반복한다</h3>greedy 때문일까, epoch나 dataset size가 모자라서일까?<br><a href="../../README.md#problem-3-같은-말을-반복한다">stage 1에서 확인</a></td>
<td><h3>④ 다음 token을 못 맞힌다</h3>epoch나 dataset size가 모자라서일까?<br><a href="../../README.md#problem-4-다음-token을-못-맞힌다">stage 1에서 확인</a></td>
</tr>
</table>

---

<sub>G3. 정의 목록</sub>

<dl>
<dt>① Problem 1. 글자가 깨진다</dt>
<dd><code>vocab_size</code>가 너무 작아서 글자가 fragment token으로 잘린 걸까? <a href="../../README.md#problem-1-글자가-깨진다">stage 1에서 확인</a></dd>
<dt>② Problem 2. 질문에 답하지 않는다</dt>
<dd>다음 token 맞히기로만 학습했기 때문일까? <a href="../../README.md#problem-2-질문에-답하지-않는다">stage 1에서 확인</a></dd>
<dt>③ Problem 3. 같은 말을 반복한다</dt>
<dd>greedy 때문일까, epoch나 dataset size가 모자라서일까? <a href="../../README.md#problem-3-같은-말을-반복한다">stage 1에서 확인</a></dd>
<dt>④ Problem 4. 다음 token을 못 맞힌다</dt>
<dd>epoch나 dataset size가 모자라서일까? <a href="../../README.md#problem-4-다음-token을-못-맞힌다">stage 1에서 확인</a></dd>
</dl>
