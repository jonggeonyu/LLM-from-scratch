# Problem 4 가설 v2와 실험 설계 (2026-12-08)

v1: [2026-12-08-my-hypotheses-v1.md](2026-12-08-my-hypotheses-v1.md). 실험 A, B의 숫자를 판정하기 전에 Problem 4만 다시 생각해서 적었다. 본문은 내 문장 그대로이고, 사실이 틀린 두 곳만 고쳤다(아래 "고친 곳").

## Problem 4 : 다음 token도 애초에 잘 못 맞춤

- Requisite : 학습 데이터의 양이 모자라다. 학습량(epoch)이 모자라다.

- Prediction (데이터만 늘린 run) :

- 사전은 한정적인데 '단위 학습량 대비 학습한 것들의 종류'가 다양해져서, 잘 못 맞출 것 같다.
- 확실한 것은 `train loss`가 높을 것 같다.
- `train loss`하고 `val loss`가 그렇게 차이가 나지 않을 것 같다. 오히려 원본보다 둘 간의 차이는 더 좁되, loss 값 자체는 증가할지도 모른다.

- Prediction (epoch만 늘린 run) :

- epoch를 늘리면 두 loss의 차이가 벌어진다. 즉, "외워서 맞추는 비중"이 올라간다.
- 다만 epoch를 늘리는 게 어느 정도 수준까지는 `val loss`와 `train loss`를 둘 다 감소시키다가, 어느 지점부터 딱 차이가 나리라고 생각한다.
- 그 즈음이 우리 사전 크기와 데이터 양을 기준으로 할 때 그나마 괜찮은 epoch가 찍히는 지점일 것이다.

- 측정 지표 : '다음 token을 잘 맞춤'의 지표로는 `val loss`하고 `train loss`를 보는 게 가장 확실하다. 수치적으로 명확하다.

### 고친 곳

- "둘 다 증가시키다가" → "둘 다 감소시키다가": loss는 틀린 정도를 재는 값이라 학습이 잘될수록 작아진다.
- "`token_loss`" → "`train loss`": `token_loss`라는 지표는 없다.

## Problem 1로 옮긴 추측

- 사전 크기를 고정하고 학습 데이터 양을 늘리면, merge token이 되지 않은 채 byte token으로 잘리는 글자가 엄청 많아질 것 같다. (10만 자 글과 138만 자 글의 조각 비율을 세면 확인할 수 있다.)

## 실험 설계 (같이 정함)

| 칸 | 내용 |
|---|---|
| 바꾸는 것 | epoch(5 → 20), 학습 데이터 양(10만 자 → 138만 자). 한 run에 하나씩 |
| 고정하는 것 | 사전(1,000개), 모델 크기, val 글. 사전 크기가 다르면 token 하나가 담는 글이 달라져서 val loss끼리 비교할 수 없다 |
| 재는 것 | `val loss`, `train loss`, 외우기 신호 `val_loss - train_loss`. epoch마다 곡선으로 남긴다 |
| 비교 시점 | 두 지점 모두: 같은 tokens seen(409,600) 지점, 그리고 각 run의 학습 끝 |
| 판정 기준 | base 설정을 seed만 바꿔 다시 돌려서 val loss의 흔들림 폭을 잰다. 그 폭보다 큰 차이만 "바뀌었다"로 친다 |

run: base(10만 자, 5 epoch), A(10만 자, 20 epoch), B(138만 자, 5 epoch). 세 run은 이미 돌렸다(`experiments/results/light_more_training.json`). 흔들림 폭은 `experiments/seed_noise.py`로 잰다.
