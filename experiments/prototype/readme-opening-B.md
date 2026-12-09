<!-- PROTOTYPE (throwaway): README opening, variant B "symptom boxes". Delete after a variant wins. -->

# 처음 본 출력

Day 8까지 구현한 Light 모델(parameter 660,224, NSMC 리뷰 10만 자, 5 epoch)에게 직접 물었다.

> **Q.** 너는 어떤 걸로 학습된 모델이니?
>
> <h2>이거리는 ㅌ이 없는건가 있는건가 있는건는건....<br>이 있는건는 OOO�이다. 이영화가 있는건</h2>
>
> **Q.** 옹알이를 할 줄 아니..?
>
> <h2>이 없는건는건는건는건는건가 있는건가 있는건가 있는건가 있는건는건가 있는건는건는건가는</h2>

> [!CAUTION]
> ### Problem 1. 글자가 깨진다 &nbsp; `OOO�`
> `vocab_size`가 너무 작아서 글자가 byte 조각으로 잘린 걸까? → [stage 1에서 확인](../../README.md#problem-1-글자가-깨진다)

> [!WARNING]
> ### Problem 2. 질문에 답하지 않는다 &nbsp; 질문과 상관없는 영화 리뷰
> 다음 token 맞히기로만 학습했기 때문일까? → [stage 1에서 확인](../../README.md#problem-2-질문에-답하지-않는다)

> [!IMPORTANT]
> ### Problem 3. 같은 말을 반복한다 &nbsp; "있는건가 있는건가"
> greedy 때문일까, epoch나 dataset size가 모자라서일까? → [stage 1에서 확인](../../README.md#problem-3-같은-말을-반복한다)

> [!NOTE]
> ### Problem 4. 다음 token을 못 맞힌다 &nbsp; 1등 후보 1.5%
> epoch나 dataset size가 모자라서일까? → [stage 1에서 확인](../../README.md#problem-4-다음-token을-못-맞힌다)
