# vocab size별 multi-token character 비율 (tokenizer만)

`experiments/problem1_vocab_sweep.py`가 잰 값이다. val 리뷰 전체, 공백을 뺀 글자.

| vocab size | 10만 자로 만든 vocab | 138만 자로 만든 vocab |
|---:|---:|---:|
| 500 | 0.383 | 0.382 |
| 1,000 | 0.164 | 0.164 |
| 2,000 | 0.072 | 0.071 |
| 3,000 | 0.048 | 0.043 |
| 5,000 | 0.032 | 0.024 |
