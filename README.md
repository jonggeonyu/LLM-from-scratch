# 처음 본 출력

<img src="experiments/figures/readme_opening.png" width="100%" alt="Day 8 Light 모델의 터미널 출력. ① 깨진 글자, ② 질문과 상관없는 리뷰, ③ 반복, ④ 1등 후보 1.5%에 번호가 붙어 있다">

<table>
<tr>
<td width="50%" valign="top"><h3>① 글자가 깨진다</h3><code>vocab_size</code>가 너무 작아서 글자가 fragment token으로 잘린 걸까?</td>
<td width="50%" valign="top"><h3>② 질문에 답하지 않는다</h3>다음 token 맞히기로만 학습했기 때문일까?</td>
</tr>
<tr>
<td valign="top"><h3>③ 같은 말을 반복한다</h3>greedy 때문일까, epoch나 dataset size가 모자라서일까?</td>
<td valign="top"><h3>④ 다음 token을 못 맞힌다</h3>epoch나 dataset size가 모자라서일까?</td>
</tr>
</table>

<br>

# stage 1: Light 모델 실험

- independent variable을 하나씩 바꾸고, 같은 설정을 <ins>seed 4개</ins>로 학습했다.
- 한쪽 설정의 seed 4개가 **모두** 다른 쪽 seed 4개보다 좋을 때만 "달라졌다"고 판단했다.

## Problem 4. 다음 token을 못 맞힌다

**가설:** 같은 text dataset으로 epoch를 늘려도, dataset size를 키워도 val loss가 내려간다.

<img src="experiments/figures/problem4_A_zoom.png" width="720" alt="A: 10만 자를 20 epoch 학습할 때 10 epoch 이후의 val loss">

<img src="experiments/figures/problem4_A_vs_B_val.png" width="720" alt="같은 글자 수를 읽었을 때 A(10만 자)와 B(138만 자)의 val loss">

**결론:** epoch를 늘리니 val loss는 예상대로 내려갔지만, 15 epoch부터는 seed spread 안에서만 움직였다. 같은 글자 수를 읽었을 때는 dataset size를 키운 B가 그 뒤로도 계속 내려갔다. epoch보다 dataset size의 효과가 컸다.

## Problem 3. 같은 말을 반복한다

**가설:** greedy 대신 temperature로 뽑으면 repetition rate는 줄지만 글은 더 망가진다. epoch를 늘리면 repetition rate가 오르고, dataset size를 키우면 내려간다.

<img src="experiments/figures/problem3_temperature.png" width="720" alt="base 모델에서 temperature를 0에서 1.5로 올릴 때 repetition rate와 broken character 비율">

<img src="experiments/figures/problem3_seed_repetition.png" width="720" alt="학습 seed별 repetition rate. base, A, B 각 4개">

**결론:** temperature를 0.5로만 올려도 repetition rate가 0.209에서 0.004로 떨어졌고, 1.0부터는 broken character가 늘었다(base 모델 seed 42 하나로 잼). epoch와 dataset size는 seed 4개 범위가 base와 겹쳐서, repetition rate를 바꿨다고 말할 수 없다. seed만 바꿔도 repetition rate가 0.123에서 0.288까지 움직였다.

## Problem 1. 글자가 깨진다

**가설:** vocab size가 너무 작아서, 한 글자가 fragment token 여러 개로 잘린다.

<img src="experiments/figures/problem1_sentence.png" width="720" alt="vocab size별로 쪼갠 질문. 빨간 칸이 fragment token">

<img src="experiments/figures/problem1_vocab_sweep.png" width="720" alt="vocab size별 multi-token character 비율">

**결론:** vocab size를 1,000에서 5,000으로 키우니 multi-token character 비율이 0.164에서 0.032로 줄었다. vocabulary를 만드는 글을 10만 자에서 138만 자로 늘려도 비율은 그대로였다. vocabulary 칸 수가 정해져 있어서, 어떤 글자가 잘릴지만 바뀌었다.

**가설:** epoch나 dataset size를 늘리면 모델이 내는 broken character가 준다.

**결론:** vocab size는 1,000 그대로인데도 broken character가 줄었다. epoch를 늘린 A가 base보다, 같은 글자 수를 읽되 dataset size를 키운 C가 A보다 seed 4개 모두 낮았다. C와 B는 범위가 겹쳤다.

## Problem 2. 질문에 답하지 않는다

**가설:** 다음 token 맞히기로만 학습했으니, epoch나 dataset size를 늘려도 리뷰다워질 뿐 질문에 답하지는 않는다. 질문-답변 훈련 없이 답변다워지면 이 가설은 틀렸다.

**결론:** Light 모델로는 재지 않았다. base, A, B, C 모두 답이 0개로 나올 것이 거의 확실해서, 0 대 0으로는 independent variable의 효과를 보여 줄 수 없다. 이 가설은 stage 2에서, pretraining만 하고 fine-tuning은 하지 않은 KoGPT2로 시험한다.

## ablation study: dropout, LayerNorm, shortcut, 모델 크기

<details>
<summary>펼쳐 보기</summary>

**가설:** dropout, LayerNorm, shortcut을 바꿔도 val loss는 seed spread 안에 머문다. 모델을 키우면 repetition rate가 내려간다.

<img src="experiments/figures/ablation_dropout.png" width="720" alt="dropout 0, 0.05, 0.1, 0.2, 0.3에 따른 val loss와 repetition rate">

<img src="experiments/figures/ablation_vs_baseline.png" width="720" alt="기준을 0으로 놓고, LayerNorm 끄기, shortcut 끄기, 모델 키우기의 val loss와 repetition rate 차이를 막대로 그린 그림">

**결론:** dropout은 0.2에서 val loss가 가장 낮았지만, 0.1보다 0.02 낮은 데 그쳤다. dropout을 줄일수록 repetition rate가 내려갔지만, 가장 낮은 0은 학습 글을 외운 모델이었다(overfitting). LayerNorm과 shortcut은 끄면 val loss가 나빠졌다. val loss를 크게 낮춘 것은 모델을 키운 것(parameter 66만 → 217만, −0.30)뿐이고, 이때 repetition rate는 seed 범위가 B와 겹쳐서 달라졌다고 말할 수 없다.

자세히: [dropout](docs/ablation-study.md#dropout) · [LayerNorm 끄기](docs/ablation-study.md#layernorm-끄기) · [shortcut 끄기](docs/ablation-study.md#shortcut-끄기) · [모델 키우기](docs/ablation-study.md#모델-키우기)

</details>

<img src="experiments/figures/model_size.png" width="720" alt="parameter 수에 따른 val loss, 66만에서 217만까지 여섯 점">

<br>

# stage 1을 거친 모델

<img src="experiments/figures/readme_stage1_model.png" width="100%" alt="Basic 모델의 터미널 출력. 처음 본 출력과 같은 질문에 greedy와 temperature 0.5로 답한다. ① 질문의 fragment token, ② 질문과 상관없는 리뷰, ③ 두 번 나온 '어설픈', ④ 1등 후보 3.4%에 번호가 붙어 있다">

<table>
<tr>
<td width="50%" valign="top"><h3>① 글자가 깨진다</h3><code>vocab_size</code> 1,000 → 3,000. 질문의 fragment token이 10개 → 2개로 줄었고, 출력에 깨진 글자가 없다.</td>
<td width="50%" valign="top"><h3>② 질문에 답하지 않는다</h3>그대로다. 리뷰로만 학습했으니 리뷰를 이어 쓴다. stage 2, 3에서 다룬다.</td>
</tr>
<tr>
<td valign="top"><h3>③ 같은 말을 반복한다</h3>greedy에서 "어설픈"이 두 번 나온다(3-token 묶음 38개 중 1개). temperature 0.5에서는 되풀이가 없다.</td>
<td valign="top"><h3>④ 다음 token을 못 맞힌다</h3>1등 후보 1.5% → 3.4%. bits per byte 2.673 → 1.910. 같은 몸통의 stage 1 bigger(1.897)와 거의 같다.</td>
</tr>
</table>

<br>

# stage 2: KoGPT2

## KoGPT2 그대로

KoGPT2의 parameter를 우리 `GPTModel`에 그대로 넣었다(`experiments/kogpt2_load.py`). Hugging Face 원본과 logits 차이는 1.05e-05다.

<img src="experiments/figures/readme_stage2_kogpt2.png" width="100%" alt="KoGPT2의 터미널 출력. 앞 두 그림과 같은 질문에 greedy와 temperature 0.5로 답한다. ① 글자를 통째로 담은 token, ② 답 대신 되묻는 '그럼, 그건 뭐지?', ③ 그 문장의 되풀이, ④ 1등 후보 29.6%에 번호가 붙어 있다">

<table>
<tr>
<td width="50%" valign="top"><h3>① 글자가 깨진다</h3>깨진 글자가 없다. KoGPT2 vocabulary에는 byte token이 없어서, 글자를 byte로 쪼개지 않는다.</td>
<td width="50%" valign="top"><h3>② 질문에 답하지 않는다</h3>여전히 답하지 않는다. 질문을 따옴표 속 대사로 읽고(1등 후보 <code>"\n</code>) 다음 대사를 이어 쓴다. Problem 2의 가설은 틀리지 않았다.</td>
</tr>
<tr>
<td valign="top"><h3>③ 같은 말을 반복한다</h3>greedy는 같은 문장을 되풀이하고, 되풀이할수록 그 문장을 다시 고를 확률이 오른다(<code>▁뭐</code> 5% → 14% → 39%). parameter 수를 키워도 남는 이 현상이 neural text degeneration이다.</td>
<td valign="top"><h3>④ 다음 token을 못 맞힌다</h3>bits per byte 1.910(Basic) → 1.656. parameter 약 42배, 학습한 글 약 12,000배를 들인 것에 비하면 작다.</td>
</tr>
</table>

## KoGPT2 + 리뷰 transfer learning

**질문:** 40 GB를 읽은 모델이 왜 Basic보다 조금만 나을까? 학습한 글과 val 리뷰의 연관도 때문일까?

**결과:** KoGPT2를 NSMC 리뷰로 0.12 epoch(89 training step) 더 학습하니, bits per byte가 1.656에서 1.508로 내려갔다.

**결론:** 리뷰를 0.12 epoch만 더 읽혀도, 40 GB pretraining이 Basic보다 낮춘 폭(0.254)의 절반 넘게 움직였다. 학습한 글의 종류(연관도)가 큰 몫이라는 쪽을 가리킨다. 다만 리뷰가 아닌 글로 같은 양을 학습한 대조는 하지 않았다.

**stage 2가 남긴 것:** parameter 수와 dataset size를 끝까지 키워도 ②와 ③은 남았다. 그리고 모델은 목적에 맞는 글을 읽어야 그 글을 잘 맞힌다. 그래서 stage 3에서는 대화를 목적으로 정제된 dataset(Chatbot_data)으로 우리 모델을 학습한다.

<br>

# stage 3: 대화

Chatbot_data의 질문-답변 pair 10,641개로 Basic을 fine-tuning했다. 답 끝에 eos를 붙인 것과 붙이지 않은 것을 seed 4개씩 비교했다.

## eos 없음

<img src="experiments/figures/readme_stage3_no_eos.png" width="100%" alt="eos 없이 fine-tuning한 Basic의 터미널 출력. 같은 질문을 'Q: 질문, A:' 형식으로 넣었다. ① 질문의 fragment token, ② 무난한 답 '그럴 때가 있죠.', ③ 답 뒤에 지어낸 다음 질문, ④ 1등 후보 2.9%에 번호가 붙어 있다">

## eos 있음

<img src="experiments/figures/readme_stage3_eos.png" width="100%" alt="eos를 붙여 fine-tuning한 Basic의 터미널 출력. ① 질문의 fragment token, ② 무난한 답 '그럴 수도 있어요.', ④ 1등 후보 4.9%에 번호가 붙어 있다. 답 끝에서 멈춘다">

<table>
<tr>
<td width="50%" valign="top"><h3>① 글자가 깨진다</h3>Basic의 tokenizer를 그대로 써서, 질문의 fragment token 2개는 남는다. 출력에는 깨진 글자가 없다.</td>
<td width="50%" valign="top"><h3>② 질문에 답하지 않는다</h3>답 모양은 생겼다. 하지만 어느 질문에나 붙는 무난한 답이다. 학습하지 않은 질문 200개에 서로 다른 답이 28–68개뿐이었다.</td>
</tr>
<tr>
<td valign="top"><h3>③ 같은 말을 반복한다</h3>eos 없음은 답 뒤에 다음 "Q: … A: …"를 지어내며 이어 쓴다(repetition rate 0.096–0.161). eos 있음은 답 끝에서 멈춘다(0.000, seed 4개 모두).</td>
<td valign="top"><h3>④ 다음 token을 못 맞힌다</h3>1등 후보 3.4%(Basic) → 4.9%.</td>
</tr>
</table>
