<!-- PROTOTYPE (throwaway): README opening, variant F "raw output in the site's Carbon window". Delete after a variant wins. -->

# 처음 본 출력

Day 8까지 구현한 Light 모델(parameter 660,224, NSMC 리뷰 10만 자, 5 epoch)에게 직접 물었다.

<img src="readme-opening-F-1.png" width="100%" alt="'너는 어떤 걸로 학습된 모델이니?'의 실제 출력: byte 조각 token, 1등 후보 1.5%, 반복되는 답">

<img src="readme-opening-F-2.png" width="100%" alt="'옹알이를 할 줄 아니..?'의 실제 출력: '있는건가'를 반복하는 답">

### Problem 1. 글자가 깨진다
`'�' (bytes eb 84)`, `OOO�` → `vocab_size`가 너무 작아서 글자가 byte 조각으로 잘린 걸까? [stage 1에서 확인](../../README.md#problem-1-글자가-깨진다)

### Problem 2. 질문에 답하지 않는다
질문과 상관없는 영화 리뷰 → 다음 token 맞히기로만 학습했기 때문일까? [stage 1에서 확인](../../README.md#problem-2-질문에-답하지-않는다)

### Problem 3. 같은 말을 반복한다
"있는건가 있는건가" → greedy 때문일까, epoch나 dataset size가 모자라서일까? [stage 1에서 확인](../../README.md#problem-3-같은-말을-반복한다)

### Problem 4. 다음 token을 못 맞힌다
1등 후보 1.5% → epoch나 dataset size가 모자라서일까? [stage 1에서 확인](../../README.md#problem-4-다음-token을-못-맞힌다)
