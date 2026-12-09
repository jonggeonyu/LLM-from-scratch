# mini GPT: Light 모델이 못 하는 네 가지를 따라간 기록

## 처음 본 출력

Day 8까지 구현한 Light 모델(parameter 660,224, NSMC 리뷰 10만 자, 5 epoch)에 직접 질문을 넣었다. greedy, 새 token 40개.

```text
> 너는 어떤 걸로 학습된 모델이니?
  next-token top 5:   1.5% '이'   1.3% '다.\n'   1.3% ' 영화'   1.3% '거'   1.0% ' '
  이거리는 ㅌ이 없는건가 있는건가 있는건는건....
  이 있는건는 OOO�이다. 이영화가 있는건

> 옹알이를 할 줄 아니..?
  옹알이를 할 줄 아니..?이 없는건는건는건는건는건가 있는건가 있는건가 있는건가 있는건는건가 있는건는건는건가는
```

| Problem | 출력에서 보인 것 |
|---|---|
| 1. 글자가 깨진다 | `OOO�` |
| 2. 질문에 답하지 않는다 | 질문과 상관없는 영화 리뷰를 이어 쓴다 |
| 3. 같은 말을 반복한다 | "있는건가 있는건가", "는건는건는건" |
| 4. 다음 token을 못 맞힌다 | 1등 후보의 확률이 1.5% |

## stage 1: Light 모델 실험

independent variable을 하나씩 바꾸고, 같은 설정을 seed 4개로 학습했다. 두 설정의 seed 범위가 겹치지 않을 때만 "다르다"고 판단했다.

### Problem 4. 다음 token을 못 맞힌다

**가설:** 같은 text dataset으로 epoch를 늘려도, dataset size를 키워도 val loss가 내려간다.

<img src="experiments/figures/problem4_A_zoom.png" width="720" alt="A: 10만 자를 20 epoch 학습할 때 10 epoch 이후의 val loss">

<img src="experiments/figures/problem4_A_vs_B_val.png" width="720" alt="같은 글자 수를 읽었을 때 A(10만 자)와 B(138만 자)의 val loss">

**결론:** epoch를 늘리니 val loss는 예상대로 내려갔지만, 15 epoch부터는 seed spread 안에서만 움직였다. 같은 글자 수를 읽었을 때는 dataset size를 키운 B가 그 뒤로도 계속 내려갔다. epoch보다 dataset size의 효과가 컸다.

### Problem 3. 같은 말을 반복한다

### Problem 1. 글자가 깨진다

### Problem 2. 질문에 답하지 않는다

### ablation study: dropout, LayerNorm, shortcut, 모델 크기

## stage 1을 거친 모델

## stage 2: KoGPT2

## stage 3: 대화
