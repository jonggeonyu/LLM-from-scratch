# 반복률: 설정 3개 × 학습 seed 4개

greedy, 새 token 40개, val 리뷰 첫머리 prompt 200개, 사전 1,000개.
base와 A는 `epoch_seeds.json`, B seed 42는 `repetition_noise.json`,
B seed 1–3은 `seed_histories.json`에서 왔다.

| 설정 | seed 42 | seed 1 | seed 2 | seed 3 | 범위 | 평균 |
|---|---:|---:|---:|---:|---|---:|
| base | 0.221 | 0.123 | 0.288 | 0.209 | 0.123–0.288 | 0.210 |
| A | 0.124 | 0.125 | 0.170 | 0.131 | 0.124–0.170 | 0.138 |
| B | 0.202 | 0.335 | 0.342 | 0.168 | 0.168–0.342 | 0.262 |

![seed repetition](../figures/problem3_seed_repetition.png)
