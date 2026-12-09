# KoGPT2의 bits per byte (NSMC val 리뷰)

숫자만 적는다. 해석은 로그에 적는다. 스크립트: `experiments/kogpt2_bits_per_byte.py`.
잰 방법은 [basic_run.md](basic_run.md)와 같다: val 글 전체(nsmc_lm_val.txt)를 context 길이의 window로 자르고, bits per byte = (val token 수 / val UTF-8 byte 수) x val loss / ln 2.
KoGPT2는 fine-tuning 없이 공개된 parameter 그대로다. KoGPT2가 이 val 리뷰를 pretraining에서 봤는지는 알 수 없다(학습 데이터 목록이 공개되지 않음).
KoGPT2 vocab에 없는 글자는 `<unk>` 하나로 바뀐다. 그 글자들은 모델이 원래 글자를 맞히지 않아도 된다.
위 세 줄은 [basic_run.md](basic_run.md)에서 옮겼다(seed 1개씩).

| 모델 | vocab_size | context | parameter | val loss | val token 수 | bits per byte |
|---|---:|---:|---:|---:|---:|---:|
| Day 8 Light | 1,000 | 64 | 660,224 | 5.411 | 100,615 | 2.673 |
| stage 1 bigger | 1,000 | 64 | 2,173,824 | 3.841 | 100,615 | 1.897 |
| Basic | 3,000 | 128 | 2,954,112 | 5.452 | 71,350 | 1.910 |
| KoGPT2 | 51,200 | 1,024 | 125,164,032 | 5.000 | 65,398 | 1.605 |
| KoGPT2 | 51,200 | 128 | 125,164,032 | 5.159 | 65,398 | 1.656 |

parameter 125,164,032는 KoGPT2 원본의 수다(out_head가 tok_emb와 같은 표를 씀).
