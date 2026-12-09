# KoGPT2를 NSMC 리뷰로 더 학습 (transfer learning)

숫자만 적는다. 해석은 로그에 적는다. 스크립트: `experiments/kogpt2_nsmc_transfer.py`.
학습 글: nsmc_lm_train.txt, context 128, batch 8, learning rate 5e-05, weight decay 0.1, dropout 0.1, seed 42 하나. 학습 시간 30분에서 멈췄다.
1 epoch = 721 training step. val: nsmc_lm_val.txt 전체, context 128. bits per byte = (val token 수 / val UTF-8 byte 수) x val loss / ln 2.
비교: Basic 1.910, 더 학습하기 전 KoGPT2(context 128) 1.656 ([kogpt2_bits_per_byte.md](kogpt2_bits_per_byte.md)).

| training step | epoch | tokens seen | train loss (최근 평균) | val loss | bits per byte | 학습 시간(초) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.000 | 0 |  | 5.159 | 1.656 | 0 |
| 89 | 0.123 | 91,136 | 4.884 | 4.698 | 1.508 | 1822 |

학습을 시작한 지 약 15분 뒤부터, 다른 세션이 띄운 `experiments/dropout_randomness.py`(process 6개)가 함께 돌았다(02:28 load average 32, 22 core). 그래서 학습 시간과 step당 시간은 증거로 쓰지 않는다. step 0의 val 값은 [kogpt2_bits_per_byte.md](kogpt2_bits_per_byte.md)의 context 128 값과 같다.
