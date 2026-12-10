<!-- readme: archetype=team -->
<p align="center">
  <img src="docs/images/LLM-from-scratch_README_banner.png" width="100%" alt="MINI GPT 배너. 나만의 작은 GPT는 질문에 답할 수 있을까? 같은 질문 '너는 어떤 걸로 학습된 모델이니?'에 Light(parameter 66만)는 broken character가 섞인 글을, KoGPT2(parameter 1억 2516만)는 되묻는 말 '그럼, 그건 뭐지?'를 되풀이하고, Chatbot_data로 fine-tuning한 Basic(parameter 295만)은 '그럴 수도 있어요.' 뒤에 eos로 멈춘다">
</p>

[![lint](https://github.com/jonggeonyu/LLM-from-scratch/actions/workflows/lint.yml/badge.svg?branch=main)](https://github.com/jonggeonyu/LLM-from-scratch/actions/workflows/lint.yml) ![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.15%20CPU%20only-EE4C2C?logo=pytorch&logoColor=white) [![NSMC](https://img.shields.io/badge/dataset-NSMC-555)](https://github.com/e9t/nsmc) [![Chatbot_data](https://img.shields.io/badge/dataset-Chatbot__data-555)](https://github.com/songys/Chatbot_data) [![KoGPT2](https://img.shields.io/badge/pretrained-KoGPT2-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/skt/kogpt2-base-v2)

[Mini-GPT와의 첫 만남](#mini-gpt와의-첫-만남) · [Problem 1](#problem-1-broken-character) · [Problem 2](#problem-2-val-loss) · [Problem 3](#problem-3-repetition-rate) · [ablation study](#ablation-study-dropout-layernorm-shortcut-모델-크기) · [Basic](#basic-epoch와-temperature-dataset-size를-조정한-모델) · [KoGPT2](#pretraining된-kogpt2의-weight를-우리-gptmodel에) · [Chatbot_data](#chatbot_data로-학습한-basic)

# Mini-GPT와의 첫 만남

<img src="experiments/figures/readme_opening.png" width="100%" alt="Day 8 Light 모델의 터미널 출력. ① broken character, ② 1등 후보 1.5%, ③ 반복, ④ 질문과 상관없는 리뷰에 번호가 붙어 있다">

<table>
<tr>
<td width="50%" valign="top"><h3>① broken character</h3><code>vocab_size</code>가 너무 작아서 글자가 fragment token으로 잘린 걸까?</td>
<td width="50%" valign="top"><h3>② val loss</h3>다음 token을 못 맞힌다. epoch나 dataset size가 모자라서일까?</td>
</tr>
<tr>
<td valign="top"><h3>③ repetition rate</h3>같은 말을 반복한다. greedy 때문일까, epoch나 dataset size가 모자라서일까?</td>
<td valign="top"><h3>④ no-answer</h3>질문에 답하지 않는다. 다음 token 맞히기로만 학습했기 때문일까?</td>
</tr>
</table>

Light 모델로 ①, ②, ③을 실험했다. ④는 뒤에서 KoGPT2로 다룬다.

- independent variable을 하나씩 바꾸고, 같은 설정을 <ins>seed 4개</ins>로 학습했다.
- 한쪽 설정의 seed 4개가 **모두** 다른 쪽 seed 4개보다 좋을 때만 "달라졌다"고 판단했다.
- base는 Light 설정 그대로(10만 자, 5 epoch)다. A는 epoch를 20으로, B는 dataset size를 138만 자로 키웠다. C는 B의 글을 A와 같은 token 수만큼(약 1.4 epoch) 읽었다.

## Problem 1. broken character

**가설:** vocab size가 너무 작아서, 한 글자가 fragment token 여러 개로 잘린다.

<img src="experiments/figures/problem1_sentence.png" width="720" alt="vocab size별로 쪼갠 질문. 빨간 칸이 fragment token">

<img src="experiments/figures/problem1_vocab_sweep.png" width="720" alt="vocab size별 multi-token character 비율">

**결론:** vocab size를 1,000에서 5,000으로 키우니 multi-token character 비율이 0.164에서 0.032로 줄었다. vocabulary를 만드는 글을 10만 자에서 138만 자로 늘려도 비율은 그대로였다. vocabulary 칸 수가 정해져 있어서, 어떤 글자가 잘릴지만 바뀌었다.

**가설:** epoch나 dataset size를 늘리면 모델이 내는 broken character가 준다.

**결론:** vocab size는 1,000 그대로인데도 broken character가 줄었다. epoch를 늘린 A가 base보다, 같은 글자 수를 읽되 dataset size를 키운 C가 A보다 seed 4개 모두 낮았다. C와 B는 범위가 겹쳤다.

## Problem 2. val loss

**가설:** 같은 text dataset으로 epoch를 늘려도, dataset size를 키워도 val loss가 내려간다.

<img src="experiments/figures/problem4_A_zoom.png" width="720" alt="A: 10만 자를 20 epoch 학습할 때 10 epoch 이후의 val loss">

<img src="experiments/figures/problem4_A_vs_B_val.png" width="720" alt="같은 글자 수를 읽었을 때 A(10만 자)와 B(138만 자)의 val loss">

**결론:** epoch를 늘리니 val loss는 예상대로 내려갔지만, 15 epoch부터는 seed spread 안에서만 움직였다. 같은 글자 수를 읽었을 때는 dataset size를 키운 B가 그 뒤로도 계속 내려갔다. epoch보다 dataset size의 효과가 컸다.

## Problem 3. repetition rate

**가설:** greedy 대신 temperature로 뽑으면 repetition rate는 줄지만 글은 더 망가진다. epoch를 늘리면 repetition rate가 오르고, dataset size를 키우면 내려간다.

<img src="experiments/figures/problem3_temperature.png" width="720" alt="base 모델에서 temperature를 0에서 1.5로 올릴 때 repetition rate와 broken character 비율">

<img src="experiments/figures/problem3_seed_repetition.png" width="720" alt="학습 seed별 repetition rate. base, A, B 각 4개">

**결론:** temperature를 0.5로만 올려도 repetition rate가 0.209에서 0.004로 떨어졌고, 1.0부터는 broken character가 늘었다(base 모델 seed 42 하나로 잼). epoch와 dataset size는 seed 4개 범위가 base와 겹쳐서, repetition rate를 바꿨다고 말할 수 없다. seed만 바꿔도 repetition rate가 0.123에서 0.288까지 움직였다.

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

# Basic: epoch와 temperature, dataset size를 조정한 모델

<img src="experiments/figures/readme_stage1_model.png" width="100%" alt="Basic 모델의 터미널 출력. Mini-GPT와의 첫 만남과 같은 질문에 greedy와 temperature 0.5로 답한다. ① 질문의 fragment token, ② 1등 후보 3.4%, ③ 두 번 나온 '어설픈', ④ 질문과 상관없는 리뷰에 번호가 붙어 있다">

<table>
<tr>
<td width="50%" valign="top"><h3>① broken character</h3><code>vocab_size</code> 1,000 → 3,000. 질문의 fragment token이 10개 → 2개로 줄었고, 출력에 broken character가 없다.</td>
<td width="50%" valign="top"><h3>② val loss</h3>1등 후보 1.5% → 3.4%. tokenizer가 달라 val loss 대신 bits per byte로 비교하면 2.673 → 1.910. 같은 몸통의 ablation study "모델 키우기"(1.897)와 거의 같다.</td>
</tr>
<tr>
<td valign="top"><h3>③ repetition rate</h3>greedy에서 "어설픈"이 두 번 나온다(3-token 묶음 38개 중 1개). temperature 0.5에서는 되풀이가 없다.</td>
<td valign="top"><h3>④ no-answer</h3>그대로다. 리뷰로만 학습했으니 리뷰를 이어 쓴다.</td>
</tr>
</table>

<br>

# dataset size와 model size(parameter)가 크면 대화가 가능할까?

## pretraining된 KoGPT2의 weight를 우리 GPTModel에

KoGPT2의 parameter를 우리 `GPTModel`에 그대로 넣었다(`experiments/kogpt2_load.py`). Hugging Face 원본과 logits 차이는 1.05e-05다.

<img src="experiments/figures/readme_stage2_kogpt2.png" width="100%" alt="KoGPT2의 터미널 출력. 앞 두 그림과 같은 질문에 greedy와 temperature 0.5로 답한다. ① 글자를 통째로 담은 token, ② 1등 후보 29.6%, ③ 되묻는 문장의 되풀이, ④ 답 대신 되묻는 '그럼, 그건 뭐지?'에 번호가 붙어 있다">

### ④ no-answer

여전히 답하지 않는다. 질문을 따옴표 속 대사로 읽고(1등 후보 `"\n`) 다음 대사를 이어 쓴다. 다음 token 맞히기로만 학습해서 질문에 답하지 않는다는 가설은 틀리지 않았다.

<br>

# Chatbot_data로 학습한 Basic

| 항목 | 내용 |
|---|---|
| dataset | [Chatbot_data](https://github.com/songys/Chatbot_data): 한국어 일상 대화 질문-답변 pair 11,823개 |
| 모델 | NSMC 리뷰로 학습한 위의 Basic (`vocab_size` 3,000, context 128, `emb_dim` 192, 6 heads, 4 layers, parameter 2,954,112개) |
| 학습 | pair 10,641개로 fine-tuning |
| 비교 | 답 끝에 eos를 붙인 것과 붙이지 않은 것, seed 4개씩 |

## `<eos>` token

<details open>
<summary>token ID 그림</summary>

<img src="experiments/figures/readme_stage3_eos_tokens.png" width="100%" alt="ChatbotData.csv 첫 pair '12시 땡! / 하루가 또 가네요.'의 학습용 token ID. eos 없음은 '네요.⏎'(1691)로 끝나고 다음 정답이 다음 pair의 질문 Q(85)라서 답 뒤에 질문을 지어낸다. eos 있음은 '네요.'(1121) 뒤에 eos(3)가 붙어 다음 정답이 eos라서 생성이 여기서 멈춘다">

</details>

## tokenizing 뒤에 `<eos>`를 붙이지 않은 경우

<img src="experiments/figures/readme_stage3_no_eos.png" width="100%" alt="eos 없이 fine-tuning한 Basic의 터미널 출력. 같은 질문을 'Q: 질문, A:' 형식으로 넣었다. ① 질문의 fragment token, ② 1등 후보 2.9%, ③ 답 뒤에 지어낸 다음 질문, ④ 무난한 답 '그럴 때가 있죠.'에 번호가 붙어 있다">

## tokenizing 뒤에 `<eos>`를 붙인 경우

<img src="experiments/figures/readme_stage3_eos.png" width="100%" alt="eos를 붙여 fine-tuning한 Basic의 터미널 출력. ① 질문의 fragment token, ② 1등 후보 4.9%, ④ 무난한 답 '그럴 수도 있어요.'에 번호가 붙어 있다. 답 끝에서 멈춘다">
