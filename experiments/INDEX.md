# 발표 자료 목록 (작업 중)

발표에 쓸 만한 파일을 가리키는 목록이다. 완성된 설명이 아니다. 결론 문장은 각 로그에 있고, 이 파일은 위치만 적는다. 용어는 사이트 용어집 § "LLM (week14-15)"을 따른다.

## 출발점

- 처음 말을 걸어 본 기록(발표의 "왜 고치고 싶었나"): [logs/2026-12-08-light-first-try.md](logs/2026-12-08-light-first-try.md)
- 내 문제의식 v1 (Problem 1–4): [logs/2026-12-08-my-hypotheses-v1.md](logs/2026-12-08-my-hypotheses-v1.md)
- 판정 기준: seed spread. 처음 잰 곳: [results/problem4_loss.md](results/problem4_loss.md) § 판정 기준

## 1단계: Light 모델 실험

| Problem | 가설과 판정 (로그) | 숫자 | 그림 | 결론 문장 위치 |
|---|---|---|---|---|
| 4. 다음 token을 못 맞힘 | [v2](logs/2026-12-08-my-hypotheses-v2.md), [v3](logs/2026-12-08-my-hypotheses-v3.md) | [problem4_loss.md](results/problem4_loss.md) | [A_zoom](figures/problem4_A_zoom.png), [A_vs_B_val](figures/problem4_A_vs_B_val.png), [A_vs_B_gap](figures/problem4_A_vs_B_gap.png), [A_epochs](figures/problem4_A_epochs.png) | v3 § 고친 판정, § 그림 결론 |
| 3. 같은 말 반복 | [v2](logs/2026-12-08-problem3-v2.md), [v3](logs/2026-12-09-problem3-v3.md) | [problem3_repetition.md](results/problem3_repetition.md), [repetition_noise.md](results/repetition_noise.md), [epoch_seeds.md](results/epoch_seeds.md), [problem3_seed_repetition.md](results/problem3_seed_repetition.md) | [temperature](figures/problem3_temperature.png), [seed_repetition](figures/problem3_seed_repetition.png) | v3 § Requisite 첫 판정, § 그림 결론 |
| 1. byte 조각 | [v1](logs/2026-12-09-problem1-v1.md) (다른 세션에서 진행) | [fragments](results/problem1_fragments.md), [vocab_sweep](results/problem1_vocab_sweep.md), [model_broken](results/problem1_model_broken.md) | [broken_share](figures/problem1_broken_share.png), [sentence](figures/problem1_sentence.png), [vocab_sweep](figures/problem1_vocab_sweep.png), [model_broken](figures/problem1_model_broken.png) | v1 로그 |
| 2. 질문에 답하지 않음 | 아직 없음 | 판정할 출력: [light_more_training.md](results/light_more_training.md) | 없음 | 없음 |
| 1단계의 한계 (dropout, LayerNorm, shortcut, 모델 크기) | [parts-and-size](logs/2026-12-09-parts-and-size.md) | 같은 로그 § 결과 | 없음 | 같은 로그 § 해석 1–3 |

- [figures/light_more_training_loss.png](figures/light_more_training_loss.png)는 첫 실험의 그림이다. A_vs_B 두 장이 이 그림을 대신한다.
- 1단계를 다 거친 모델(발표 3번 자리, Basic): [logs/2026-12-09-basic-run.md](logs/2026-12-09-basic-run.md). 숫자와 출력: [basic_run.md](results/basic_run.md), [basic_run_char_repetition.json](results/basic_run_char_repetition.json).

## 2단계: KoGPT2 (진행 중)

- 1단계 § 해석 3번이 넘어가는 이유다: val loss를 더 낮추는 손잡이는 parameter 수를 키우는 것뿐이고, 그 비용이 CPU 시간 한계를 넘는다.
- 불러오기: `experiments/kogpt2_load.py`. Hugging Face와 logits 차이 1.05e-05: [results/kogpt2_problem2.md](results/kogpt2_problem2.md) § 불러오기 확인
- Problem 2 질문 3개의 출력(판정 전): [results/kogpt2_problem2.md](results/kogpt2_problem2.md) § 출력
- 왜 KoGPT2를 가져왔나, 이야기 초안과 eos 실험 설계: [logs/2026-12-10-stage2-v1.md](logs/2026-12-10-stage2-v1.md)
- NSMC val bits per byte, Light, Basic, KoGPT2: [results/kogpt2_bits_per_byte.md](results/kogpt2_bits_per_byte.md)
- KoGPT2를 NSMC 리뷰로 더 학습(transfer learning, 0.12 epoch): [results/kogpt2_nsmc_transfer.md](results/kogpt2_nsmc_transfer.md)

## 3단계: 대화가 되게 하기 (진행 중)

- 1단계에서 찾은 관계(epoch와 overfitting, temperature와 repetition rate, dropout과 val loss)로 가설을 먼저 세운 뒤 fine-tuning한다.
- eos 실험(Chatbot_data로 Basic fine-tuning, eos 있음과 없음, seed 4개씩, 판정 전): [results/chatbot_eos.md](results/chatbot_eos.md). 설계와 예측: [logs/2026-12-10-stage2-v1.md](logs/2026-12-10-stage2-v1.md) § eos 실험
