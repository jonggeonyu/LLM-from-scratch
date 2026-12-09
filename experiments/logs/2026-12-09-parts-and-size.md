# dropout, LayerNorm, shortcut과 모델 크기: 1단계의 한계 확인 (2026-12-09)

## 왜 하나

- **내 문장 그대로:** 해결을 단순히 "KoGPT2 썼습니다"나, "KoGPT2를 fine tuning 했습니다"가 맞나 싶은 거지. 좀 더 하이퍼파라미터를 조정하다가, 그 안에서 "한계를 느껴서, 더 좋을 수는 없을까 고민한 끝에" 2단계로 넘어가야 하지 않을까 싶은 느낌.
- **내 문장 그대로:** normalization, shortcut, dropout ... 그러한 하이퍼파라미터들의 효과나 4가지 문제들에 대한 상관관계를 조사해보고, 그것들로도 내가 제기한 4가지 문제가 해결되지 않으면 넘어가는 느낌 정도로.
- **한계 기준:** 나아지긴 하지만, 한 단계 더 키우는 데 드는 시간이 우리가 쓸 수 있는 CPU 시간을 넘으면 한계다.

## 설계

스크립트: `experiments/parts_and_size.py`. seed 42, 사전 1,000개, context 64. 바꾸는 코드는 `experiments/` 안에만 있다.

| run | 설정 | 바꾸는 것 | 비교 기준 (seed 4개 범위) |
|---|---|---|---|
| dropout 0 | A (10만 자, 20 epoch) | drop_rate 0.1 → 0 | A: val loss 4.785–4.797, 반복률 0.124–0.170 |
| dropout 0.3 | A | drop_rate 0.1 → 0.3 | 같음 |
| LayerNorm 끄기 | A | LayerNorm 3곳을 그대로 통과 | 같음 |
| shortcut 끄기 | A | 블록 안 "입력을 더함" 두 곳 제거 | 같음 |
| 모델 키우기 | B (138만 자, 5 epoch) | emb 128 → 192, 층 2 → 4 (파라미터 66만 → 217만) | B: val loss 4.120–4.158, 반복률 0.168–0.342, 학습 7–8분 |

Problem 1(사전)과 Problem 2(질문-답변 데이터)는 이 장치들로 건드릴 수 없다. 잴 것은 val loss(Problem 4)와 반복률(Problem 3)이다.

## 예측 (돌리기 전, 내 답 그대로)

- **마지막 val loss:** 다섯 run 모두 기준 범위 안.
- **반복률을 seed 범위 밖으로 움직일 run:** 모델 키우기.
- **이유:** 정규화나 dropout같은 것들은 편향을 지우려고 하는 것 아닌가? 사실, 내가 언급을 하긴 했지만, 거의 왠만해서 의미는 없을 것 같은데. 모델을 키우는 쪽은, layer와 가중치를 늘리는 쪽을 말하는 거라면, 사실상 학습총량이 올라가는 것과 비슷한 효과라서 반복률을 내리는 것과 비슷한 느낌이라고 생각했고. ... 아. 생각해보니까, 이전에 Problem 3에서 epoch하고 dataset이 반복률은 잡아주지 못했던 것을 보면, 이번에도 의미 없을지도 모르긴 하겠네.

## seed 추가 (돌리기 전에 적음)

- 처음 다섯 run은 seed 42로 한 번씩만 돌렸다. 비교 기준만 seed 4개 범위였다.
- 그래서 A 설정 run 4개(dropout 0, dropout 0.3, LayerNorm 끄기, shortcut 끄기)를 seed 1, 2, 3으로 더 돌린다. 결과: `experiments/results/parts_and_size_seeds.json`.
- 모델 키우기는 seed 1개로 둔다. seed 3개를 더 돌리면 약 2시간이 들어서, 그 시간 자체가 한계 기준(CPU 시간)의 근거다.
- 예측은 위의 것을 그대로 쓴다.

## 결과 (숫자만, 판정 전)

원본: `experiments/results/parts_and_size.json`(seed 42), `experiments/results/parts_and_size_seeds.json`(seed 1, 2, 3). 범위는 최소–최대다.

| run | seed 수 | 마지막 val loss | 마지막 train loss | 반복률 | 학습 시간 |
|---|---:|---|---|---|---|
| A 기준 | 4 | 4.785–4.797 | 3.728–3.749 | 0.124–0.170 | 약 130–160초 |
| dropout 0 | 4 | 5.182–5.206 | 3.106–3.154 | 0.038–0.047 | 108–122초 |
| dropout 0.3 | 4 | 4.812–4.832 | 4.216–4.237 | 0.257–0.413 | 147–164초 |
| LayerNorm 끄기 | 4 | 4.857–4.875 | 3.744–3.768 | 0.053–0.099 | 116–120초 |
| shortcut 끄기 | 4 | 5.399–5.501 | 5.133–5.219 | 0.518–0.627 | 127–145초 |
| B 기준 | 4 | 4.120–4.158 | 3.948–4.037 | 0.168–0.342 | 395–476초 |
| 모델 키우기 | 1 | 3.841 | 3.637 | 0.391 | 2,365초 |

- dropout 0은 네 seed 모두 val loss가 10 epoch 근처에서 가장 낮았다가 다시 올랐다(seed 42: 4.876 → 5.182).
- 모델 키우기 학습 중에는 다른 세션도 같은 CPU를 썼을 수 있다.

## 해석 (에이전트가 제안하고 내가 받은 문장)

용어는 사이트 용어집 § "LLM (week14-15)"을 따른다.

1. **seed와 변경의 크기:** val loss의 seed spread는 0.012로 작다. dropout 비율, LayerNorm 유무, shortcut 유무를 바꾸면 val loss가 seed spread보다 크게 바뀌었다(+0.03에서 +0.66). repetition rate의 seed spread는 크다(A 0.046, base 0.165, B 0.174). 그런데도 이 네 가지 변경은 repetition rate를 seed spread보다 크게 바꿨다(−0.10에서 +0.45). epoch와 학습 데이터 양은 그러지 못했다.
2. **repetition rate가 낮으면 좋은가:** 아니다. repetition rate가 가장 낮은 dropout 0(0.041)은 overfitting이 가장 심해서, val loss가 10 epoch 뒤 다시 올라 5.19가 됐다. repetition rate는 val loss와 함께 봐야 한다.
3. **1단계의 한계:** dropout 비율, LayerNorm 유무, shortcut 유무를 바꾸면 val loss가 모두 나빠졌다. dropout은 0.1이 0, 0.3보다 좋았다. val loss를 낮춘 것은 parameter 수를 키운 것뿐이고(B 평균 4.14 → 3.84, seed 1개), 학습 시간이 약 5배 들었다. 한 단계 더 키우는 비용이 CPU 시간 한계를 넘는다. 그래서 pretraining을 이미 마친 KoGPT2로 넘어간다.

## 모델 키우기도 seed 4개로 (2026-12-09 22:42, 돌리기 전에 적음)

- **이유 (내 판단):** ablation 그림의 repetition rate 쪽에서 모델 키우기 막대가 +0.13으로, dropout 0과 LayerNorm 끄기와 반대 방향으로 보인다. 모델 키우기만 seed 1개라서, 다른 막대와 같은 규칙으로 판정할 수 없다.
- **확인 방법:** 모델 키우기(B 설정, emb 192, 층 4)를 seed 1, 2, 3으로 더 학습한다. 세 seed를 동시에 돌린다(각 process `OMP_NUM_THREADS=7`, 22 core). 결과 파일은 seed마다 따로 쓴다: `experiments/results/parts_and_size_seeds_bigger<seed>.json`.
- **판정 기준 (Problem 3과 같은 규칙):** 모델 키우기 seed 4개의 범위가 B seed 4개 범위(val loss 4.120–4.158, repetition rate 0.168–0.342)와 겹치지 않으면 "모델 크기 때문"이라고 말한다. 겹치면 "이 측정으로는 가를 수 없다".
- **학습 시간:** 세 run이 CPU를 나눠 쓰므로, 이번 학습 시간은 B의 학습 시간과 비교하는 근거로 쓰지 않는다. 시작할 때 다른 학습 process는 없었다(`pgrep`, load average 0.81).
- **예측 (내 문장 그대로, 결과를 보기 전):** 모델 키우기를 seed 4개로 보면, 0에 수렴하지 않을까? seed가 많으면 많을수록 더. 왜냐하면, 배치 사이즈라던가 layer 수 혹은 embeddings를 늘린다고 해서, 어차피 학습하는 단어가 달라지는건 아니잖아. 음.. 아닌가? 혹은, 차이가 있더라도 "모른다"에 가까울 것 같은데. 해봤자 확률이 달라지는 건데, "반복되는 단어를 학습할 확률"은 정확히 알 수는 없는 거잖아.
- **예측을 한 줄로:** repetition rate에서 모델 키우기 seed 4개의 범위는 B 범위와 겹친다(차이 0 또는 "모른다"). val loss 예측은 적지 않았다.
- **사실 확인:** 모델 키우기는 batch size를 바꾸지 않았다. 바꾼 것은 emb 128 → 192, head 4 → 6, 층 2 → 4다.

### 결과 (숫자만, 판정 전, 2026-12-10 00:01)

원본: `experiments/results/parts_and_size.json`(seed 42), `experiments/results/parts_and_size_seeds_bigger<seed>.json`(seed 1, 2, 3).

| run | seed 42 | seed 1 | seed 2 | seed 3 | 범위 | 평균 |
|---|---:|---:|---:|---:|---|---:|
| B val loss | 4.158 | 4.138 | 4.132 | 4.120 | 4.120–4.158 | 4.137 |
| 모델 키우기 val loss | 3.841 | 3.839 | 3.835 | 3.836 | 3.835–3.841 | 3.838 |
| B repetition rate | 0.202 | 0.335 | 0.342 | 0.168 | 0.168–0.342 | 0.262 |
| 모델 키우기 repetition rate | 0.391 | 0.474 | 0.279 | 0.403 | 0.279–0.474 | 0.387 |

- 학습 시간: seed 1, 2, 3은 4,518초, 4,496초, 4,227초. 세 run이 CPU를 나눠 썼으므로 B와 비교하지 않는다.
- ablation 그림의 초록 막대는 평균의 차이다: val loss −0.30, repetition rate +0.13.
