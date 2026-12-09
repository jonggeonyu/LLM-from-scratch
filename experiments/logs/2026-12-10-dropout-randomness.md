# dropout의 무작위성과 repetition rate (2026-12-10)

출발점: [2026-12-09-parts-and-size.md](2026-12-09-parts-and-size.md). 용어는 사이트 용어집 § "LLM (week14-15)"을 따른다.

## 왜 하나 (돌리기 전에 적음, 02:10)

- **내 생각 (내 문장 그대로):** 뭔가 이 '반복률'에 대한 신비를, 내가 보기엔 dropout이나 seed로 인해 변하는 것들로 인한 변화 정도로 내가 말을 할 수 있지 않을까 싶은 생각이 드네.
- **가설을 한 줄로:** repetition rate의 높이와 seed spread는 학습 중의 무작위성이 만든다.
- **이미 있는 단서:** A 설정(10만 자, 20 epoch)에서 repetition rate의 seed spread는 dropout 0이 0.009, 0.1(A)이 0.046, 0.3이 0.156이다.
- **seed가 한꺼번에 바꾸는 것:** 처음 weight, batch 순서, dropout이 지우는 위치. 지금 코드에서는 셋이 torch 난수 하나에서 나온다.

## 설계

스크립트: `experiments/dropout_randomness.py`. A 설정, vocabulary 1,000, prompt 200개, greedy.

| 묶음 | dropout | 처음 weight | batch 순서 | dropout이 지우는 위치 | run 수 |
|---|---|---|---|---|---:|
| mask | 0.1 | seed 42로 고정 | seed 42로 고정 | mask seed 42, 1, 2, 3 | 4 |
| rate | 0.05, 0.2 | 학습 seed 42, 1, 2, 3 | 같은 seed | 같은 seed | 8 |

- **mask 판정 기준:** mask 4개의 seed spread가 A(0.046)만큼 크면 "A의 seed spread는 dropout이 지우는 위치에서 온다". dropout 0(0.009) 근처로 작으면 "아니다".
- **rate:** dropout 0, 0.05, 0.1, 0.2, 0.3 다섯 점으로 repetition rate와 seed spread가 dropout을 따라 한 방향으로 움직이는지 본다.
- **예측:** 생략("예측은 생략할게").
- **학습 시간:** 6개씩 동시에, 각 2 thread로 돌린다. 다른 세션의 `kogpt2_nsmc_transfer.py`가 같은 CPU를 쓰고 있다(load average 약 20). 이번 학습 시간은 근거로 쓰지 않는다.

## 결과 (숫자만, 판정 전, 02:35)

원본: `experiments/results/dropout_randomness.json`. 0, 0.1, 0.3은 앞선 run이다(`parts_and_size*.json`, `epoch_seeds.json`).

### mask: dropout이 지우는 위치만 바꿈 (dropout 0.1, 처음 weight와 batch 순서는 seed 42로 고정)

| mask seed | 42 | 1 | 2 | 3 | 범위 | seed spread | 평균 |
|---|---:|---:|---:|---:|---|---:|---:|
| repetition rate | 0.098 | 0.120 | 0.108 | 0.126 | 0.098–0.126 | 0.028 | 0.113 |
| val loss | 4.786 | 4.792 | 4.791 | 4.783 | 4.783–4.792 | 0.009 | 4.788 |

비교: dropout 0(모든 무작위성 중 dropout만 없음)의 repetition rate seed spread는 0.009, A(셋 다 바뀜)는 0.046이다.

### rate: dropout 비율별, 학습 seed 4개

| dropout | 0 | 0.05 | 0.1 (A) | 0.2 | 0.3 |
|---|---|---|---|---|---|
| repetition rate 범위 | 0.038–0.047 | 0.073–0.127 | 0.124–0.170 | 0.179–0.257 | 0.257–0.413 |
| repetition rate 평균 | 0.041 | 0.092 | 0.138 | 0.211 | 0.316 |
| repetition rate seed spread | 0.009 | 0.055 | 0.046 | 0.078 | 0.156 |
| val loss 범위 | 5.182–5.206 | 4.874–4.884 | 4.785–4.797 | 4.765–4.780 | 4.812–4.832 |
| val loss 평균 | 5.189 | 4.879 | 4.793 | 4.774 | 4.822 |

- 그림: [../figures/ablation_dropout.png](../figures/ablation_dropout.png) (다섯 점).

## self-reinforcement: dropout을 세게 건 모델일수록 같은 말을 다시 쓸 확률을 더 빨리 올리나 (돌리기 전에 적음)

- **배경:** 원인 후보 다섯 가지(학습 글 베끼기, 1등 확률, 흔한 token, 줄바꿈, "덜 배워서")는 맞지 않았다. Xu et al.(NeurIPS 2022, "Learning to Break the Loop")은 문장이 context에 한 번 나오면 모델이 그 문장을 다시 쓸 확률을 올리고, 반복될수록 더 올린다고 보고했다(self-reinforcement).
- **확인 방법:** val 리뷰 100개(리뷰 + 줄바꿈이 6–12 token)를 5번 이어 붙여 모델에 한 번에 넣는다. 반복마다 그 리뷰의 token에 준 확률의 평균을 잰다(각 반복의 첫 token은 뺀다). dropout 0, 0.05, 0.1, 0.2, 0.3 × 학습 seed 4개 = checkpoint 20개. 학습은 하지 않는다. 스크립트: `experiments/self_reinforcement.py`.
- **예측:** 생략("예측은 생략할게").

### 결과 (숫자만, 판정 전)

원본: `experiments/results/self_reinforcement.json`, 그림: [../figures/self_reinforcement.png](../figures/self_reinforcement.png). 값은 리뷰 token에 준 확률의 평균, seed 4개 평균(괄호는 seed 4개 범위).

| dropout | 처음 | 2번째 | 3번째 | 4번째 | 5번째 |
|---|---|---|---|---|---|
| 0 | 0.063 (0.062–0.066) | 0.068 | 0.067 | 0.067 | 0.071 (0.067–0.073) |
| 0.05 | 0.071 (0.067–0.074) | 0.074 | 0.076 | 0.075 | 0.077 (0.075–0.079) |
| 0.1 (A) | 0.075 (0.072–0.076) | 0.077 | 0.078 | 0.076 | 0.079 (0.076–0.081) |
| 0.2 | 0.075 (0.072–0.076) | 0.077 | 0.077 | 0.075 | 0.078 (0.076–0.080) |
| 0.3 | 0.070 (0.069–0.072) | 0.073 | 0.073 | 0.071 | 0.073 (0.072–0.075) |

- 처음에서 5번째까지 오른 폭: dropout 0 +0.008, 0.05 +0.006, 0.1 +0.004, 0.2 +0.003, 0.3 +0.003.
