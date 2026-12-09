<!-- PROTOTYPE (throwaway): README opening, variant A "big text". Delete after a variant wins. -->

# 처음 본 출력

Day 8까지 구현한 Light 모델(parameter 660,224, NSMC 리뷰 10만 자, 5 epoch)에게 직접 물었다.

> **Q.** 너는 어떤 걸로 학습된 모델이니?

<h2>이거리는 ㅌ이 <mark>없는건가 있는건가 있는건는건</mark>....<br>이 있는건는 <mark>OOO�</mark>이다. 이영화가 있는건</h2>

<sub>다음 token 1등 후보의 확률 1.5% · greedy · 새 token 40개</sub>

> **Q.** 옹알이를 할 줄 아니..?

<h2>이 <mark>없는건는건는건는건는건가 있는건가 있는건가 있는건가 있는건는건가 있는건는건는건가는</mark></h2>

| Problem | 출력의 이 조각 | 그래서 의심한 것 | stage 1 |
|---|---|---|---|
| **1. 글자가 깨진다** | `OOO�` | `vocab_size`가 너무 작아 글자가 byte 조각으로 잘린다 | [Problem 1](../../README.md#problem-1-글자가-깨진다) |
| **2. 질문에 답하지 않는다** | 질문과 상관없는 영화 리뷰 | 다음 token 맞히기로만 학습했다 | [Problem 2](../../README.md#problem-2-질문에-답하지-않는다) |
| **3. 같은 말을 반복한다** | "있는건가 있는건가" | greedy, 모자란 epoch, 작은 dataset size | [Problem 3](../../README.md#problem-3-같은-말을-반복한다) |
| **4. 다음 token을 못 맞힌다** | 1등 후보 1.5% | 모자란 epoch, 작은 dataset size | [Problem 4](../../README.md#problem-4-다음-token을-못-맞힌다) |
