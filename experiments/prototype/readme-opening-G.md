<!-- PROTOTYPE (throwaway): README opening, variant G "one window, numbered spots". Delete after a variant wins. -->

# 처음 본 출력

Day 8까지 구현한 Light 모델(parameter 660,224, NSMC 리뷰 10만 자, 5 epoch)에게 직접 물었다.

<img src="readme-opening-G.png" width="100%" alt="한 터미널 화면의 두 질문과 답. ① 깨진 글자, ② 질문과 상관없는 리뷰, ③ 반복, ④ 1등 후보 1.5%에 번호가 붙어 있다">

### ① Problem 1. 글자가 깨진다
`vocab_size`가 너무 작아서 글자가 byte 조각으로 잘린 걸까? [stage 1에서 확인](../../README.md#problem-1-글자가-깨진다)

### ② Problem 2. 질문에 답하지 않는다
다음 token 맞히기로만 학습했기 때문일까? [stage 1에서 확인](../../README.md#problem-2-질문에-답하지-않는다)

### ③ Problem 3. 같은 말을 반복한다
greedy 때문일까, epoch나 dataset size가 모자라서일까? [stage 1에서 확인](../../README.md#problem-3-같은-말을-반복한다)

### ④ Problem 4. 다음 token을 못 맞힌다
epoch나 dataset size가 모자라서일까? [stage 1에서 확인](../../README.md#problem-4-다음-token을-못-맞힌다)
