# 반복률의 seed 흔들림: prompt 20개 대 200개

`experiments/repetition_noise.py`가 저장된 checkpoint로 잰 값이다. greedy, 새 token 40개.
예측과 질문: `experiments/logs/2026-12-09-problem3-v3.md`.
prompt는 val 리뷰 첫머리만 쓴다(질문 4개는 뺐다). 20개는 200개의 앞 20개다.

| 모델 | 반복률 (prompt 20개) | 반복률 (prompt 200개) |
|---|---:|---:|
| base seed 42 | 0.222 | 0.221 |
| base seed 1 | 0.113 | 0.123 |
| base seed 2 | 0.286 | 0.288 |
| base seed 3 | 0.208 | 0.209 |
| A (epoch 20, seed 42) | 0.107 | 0.124 |
| B (138만 자, seed 42) | 0.179 | 0.202 |
| base seed 4개의 흔들림 폭 (최대 − 최소) | 0.172 | 0.166 |
