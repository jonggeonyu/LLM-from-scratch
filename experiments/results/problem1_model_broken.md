# tokens seen에 따른 출력의 broken character 비율 (Problem 1, 모델 쪽)

`experiments/problem1_model_broken.py`가 잰 값이다. 모두 Light tokenizer(vocab size 1,000).
greedy, 새 token 40개, 학습에 쓰지 않은 리뷰(val) 첫머리 prompt 200개.
broken character 비율: 새로 나온 글자 중 `�`의 비율, prompt별로 잰 뒤 평균.
base: 10만 자 5 epoch, A: 10만 자 20 epoch, B: 138만 자 5 epoch.

fragment token 비율: 새로 나온 token 중 fragment token의 비율.

| 설정 | seed | broken character 비율 | `�`가 하나라도 나온 prompt | fragment token 비율 |
|---|---|---:|---:|---:|
| base | 42 | 0.036 | 163/200 | 0.065 |
| base | 1 | 0.028 | 145/200 | 0.180 |
| base | 2 | 0.015 | 112/200 | 0.187 |
| base | 3 | 0.027 | 149/200 | 0.185 |
| A | 42 | 0.008 | 48/200 | 0.272 |
| A | 1 | 0.009 | 61/200 | 0.164 |
| A | 2 | 0.006 | 43/200 | 0.132 |
| A | 3 | 0.008 | 54/200 | 0.248 |
| B | 42 | 0.001 | 12/200 | 0.078 |
| B | 1 | 0.004 | 34/200 | 0.250 |
| B | 2 | 0.004 | 32/200 | 0.219 |
| B | 3 | 0.000 | 2/200 | 0.032 |

| 설정 | broken character 범위 | 평균 | fragment token 범위 | 평균 |
|---|---|---:|---|---:|
| base | 0.015–0.036 | 0.026 | 0.065–0.187 | 0.154 |
| A | 0.006–0.009 | 0.008 | 0.132–0.272 | 0.204 |
| B | 0.000–0.004 | 0.002 | 0.032–0.250 | 0.145 |
