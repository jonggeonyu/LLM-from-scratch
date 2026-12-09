# repetition rate는 왜 dropout을 따라 움직이나: 확인한 것과 모르는 것

발표에서 "왜 그런가요?"라는 질문이 나올 때 보는 문서다. 모든 숫자는 A 설정(10만 자, 20 epoch, vocabulary 1,000)에서 학습 seed 4개로 쟀고, 범위는 seed 4개의 최솟값–최댓값이다. 용어는 사이트 용어집 § "LLM (week14-15)"을 따른다.

## 보인 규칙

<img src="../experiments/figures/ablation_dropout.png" width="720" alt="dropout 0, 0.05, 0.1, 0.2, 0.3에 따른 val loss와 repetition rate">

| dropout | 0 | 0.05 | 0.1 (A) | 0.2 | 0.3 |
|---|---|---|---|---|---|
| repetition rate 평균 | 0.041 | 0.092 | 0.138 | 0.211 | 0.316 |
| repetition rate 범위 | 0.038–0.047 | 0.073–0.127 | 0.124–0.170 | 0.179–0.257 | 0.257–0.413 |
| val loss 평균 | 5.189 | 4.879 | 4.793 | 4.774 | 4.822 |

- dropout을 키울수록 repetition rate가 다섯 점 내내 올랐다.
- val loss는 그렇지 않았다. 0.2에서 가장 낮았고, 0은 학습 글을 외워서(overfitting), 0.3은 덜 배워서 나빠졌다.
- dropout이 지우는 위치만 바꾸고 처음 weight와 batch 순서를 고정해도, repetition rate의 seed spread는 0.028이었다. dropout을 끄면 0.009, 셋 다 바꾸면(A) 0.046이다.

## 재 본 원인 후보 여섯 가지

| 후보 | 맞다면 보여야 할 것 | A (dropout 0.1) | dropout 0 | 결과 |
|---|---|---|---|---|
| 학습 글 베끼기 | dropout 0이 학습 글을 더 길게 그대로 쓴다 (출력 중 학습 글에 그대로 있는 가장 긴 조각의 비율) | 0.163–0.180 | 0.144–0.156 | 반대: 오히려 덜 베꼈다 |
| 1등 확률 | dropout 0이 1등 token을 더 확신하며 고른다 (생성 중 1등 token의 평균 확률) | 0.180–0.222 | 0.186–0.195 | 범위가 겹친다 |
| 흔한 token | dropout 0이 흔한 token을 덜 쓴다 (학습 글에서 가장 흔한 token 50개의 비율) | 0.339–0.396 | 0.404–0.434 | 반대: 오히려 더 썼다 |
| 줄바꿈 | dropout 0이 줄을 더 자주 바꿔 새 리뷰를 시작한다 (출력 하나당 줄바꿈 수) | 1.95–2.79 | 1.83–2.20 | 범위가 겹친다 |

위 네 줄은 greedy, 새 token 40개, val 리뷰 첫머리 prompt 200개로 쟀다.

| 후보 | 맞다면 보여야 할 것 | 측정 | 결과 |
|---|---|---|---|
| 덜 배워서 | 더 잘 배운 모델일수록 덜 반복한다 | dropout 0.2는 0.1보다 val loss가 낮지만(4.765–4.780 대 4.785–4.797), repetition rate는 높다(0.179–0.257 대 0.124–0.170) | 반대 |
| 같은 리뷰를 다시 쓸 확률 (self-reinforcement) | dropout을 세게 건 모델일수록, 같은 리뷰가 반복될 때 그 리뷰를 다시 쓸 확률을 더 빨리 올린다 | 아래 그림. 처음에서 5번째까지 오른 폭: dropout 0 +0.008, 0.05 +0.006, 0.1 +0.004, 0.2 +0.003, 0.3 +0.003 | 반대, 오른 폭 자체도 작다 |

self-reinforcement는 Xu et al.(NeurIPS 2022, [Learning to Break the Loop](https://proceedings.neurips.cc/paper_files/paper/2022/hash/148c0aeea1c5da82f4fa86a09d4190da-Abstract-Conference.html))이 보고한 현상이다. val 리뷰 100개(리뷰와 줄바꿈이 6–12 token)를 5번씩 이어 붙여 checkpoint 20개(dropout 다섯 점 × seed 4개)에 넣었다.

<img src="../experiments/figures/self_reinforcement.png" width="720" alt="같은 리뷰를 다섯 번 반복할 때 그 리뷰를 다시 쓸 확률, dropout 다섯 점">

## 그래서 말할 수 있는 것

- dropout을 세게 걸수록 repetition rate가 올랐다. seed 4개씩, 다섯 점에서 한 방향이었다.
- 왜 그런지는 모른다. 원인 후보 여섯 가지를 재 봤지만 맞는 것이 없었다.
- repetition rate는 모델의 실력(val loss)과 따로 움직인다. 반복을 줄이는 손잡이는 학습 설정보다 decoding strategy다. 같은 모델에서 temperature만 0.5로 올려도 repetition rate가 0.209에서 0.004로 떨어졌다(Problem 3).

## 다시 재는 법

| 측정 | 스크립트 | 결과 파일 |
|---|---|---|
| dropout 다섯 점, 위치만 바꾼 run | `experiments/dropout_randomness.py` | `experiments/results/dropout_randomness.json` |
| 후보 1–4 | `experiments/repetition_causes.py` | `experiments/results/repetition_causes.json` |
| 후보 6 | `experiments/self_reinforcement.py` | `experiments/results/self_reinforcement.json` |
| 그림 | `experiments/dropout_figure.py` | `experiments/figures/ablation_dropout.png` |

기록: [../experiments/logs/2026-12-10-dropout-randomness.md](../experiments/logs/2026-12-10-dropout-randomness.md).
