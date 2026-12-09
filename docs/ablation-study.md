# ablation study: dropout, LayerNorm, shortcut, 모델 크기

Light 모델의 부품을 하나씩 바꿔 보고, val loss와 repetition rate가 어떻게 움직이는지 잰 기록이다. 따로 적지 않으면 A 설정(10만 자, 20 epoch, vocabulary 1,000)이고, 설정마다 학습 seed 4개(42, 1, 2, 3)로 쟀다. 범위는 seed 4개의 최솟값–최댓값이다. 용어는 사이트 용어집 § "LLM (week14-15)"을 따른다.

**가설:** dropout, LayerNorm, shortcut을 바꿔도 val loss는 seed spread 안에 머문다. 모델을 키우면 repetition rate가 내려간다.

- [dropout](#dropout)
- [LayerNorm 끄기](#layernorm-끄기)
- [shortcut 끄기](#shortcut-끄기)
- [모델 키우기](#모델-키우기)

## dropout

<img src="../experiments/figures/ablation_dropout.png" width="720" alt="dropout 0, 0.05, 0.1, 0.2, 0.3에 따른 val loss와 repetition rate">

| dropout | 0 | 0.05 | 0.1 (A) | 0.2 | 0.3 |
|---|---|---|---|---|---|
| val loss 범위 | 5.182–5.206 | 4.874–4.884 | 4.785–4.797 | 4.765–4.780 | 4.812–4.832 |
| repetition rate 범위 | 0.038–0.047 | 0.073–0.127 | 0.124–0.170 | 0.179–0.257 | 0.257–0.413 |

- **하는 일:** 학습할 때 각 층이 내는 값의 일부를 무작위로 0으로 만든다. 생성할 때는 꺼져 있다.
- **val loss:** 0.2에서 가장 낮았지만, 0.1보다 0.02 낮은 데 그쳤다. 0은 학습 글을 외워서(overfitting), 0.3은 덜 배워서(underfitting) 나빠졌다. train loss가 그 근거다: 0은 3.106–3.154, A는 3.728–3.749, 0.3은 4.216–4.237.
- **repetition rate:** dropout을 키울수록 다섯 점 내내 올랐다. 이유는 찾지 못했다: [repetition-rate-causes.md](repetition-rate-causes.md)

처음 보는 글(val 25,600 token)에서 정답 token에 준 확률을 나눠 보면, 0과 0.3이 val loss를 잃는 곳이 다르다.

| 쟀던 것 | dropout 0 | A (0.1) | dropout 0.3 |
|---|---|---|---|
| 1등 token에 준 확률 | 0.213–0.217 | 0.193–0.199 | 0.185–0.191 |
| 1등 token이 정답인 비율 | 0.106–0.109 | 0.124–0.127 | 0.123–0.126 |
| 1등이 정답일 때의 벌점 평균 | 1.199–1.208 | 1.261–1.285 | 1.303–1.322 |
| 1등이 틀렸을 때의 벌점 평균 | 5.686–5.702 | 5.317–5.335 | 5.339–5.346 |

dropout 0은 더 확신하면서 더 자주 틀리고, 틀릴 때 크게 잃는다. dropout 0.3은 맞힐 때도 틀릴 때도 조금씩 잃는다.

## LayerNorm, shortcut, 모델 크기

<img src="../experiments/figures/ablation_vs_baseline.png" width="720" alt="기준을 0으로 놓고, LayerNorm 끄기, shortcut 끄기, 모델 키우기의 val loss와 repetition rate 차이를 막대로 그린 그림">

막대는 seed 4개 평균에서 기준의 seed 4개 평균을 뺀 값이다. 기준은 LayerNorm과 shortcut이 A, 모델 키우기가 B(138만 자, 5 epoch)다.

### LayerNorm 끄기

| | A | LayerNorm 끄기 |
|---|---|---|
| val loss | 4.785–4.797 | 4.857–4.875 |
| train loss | 3.728–3.749 | 3.744–3.768 |
| repetition rate | 0.124–0.170 | 0.053–0.099 |
| 1등 token에 준 확률 (val) | 0.193–0.199 | 0.159–0.164 |
| 1등이 정답일 때의 벌점 평균 (val) | 1.261–1.285 | 1.452–1.481 |

- **하는 일:** 층마다 각 token의 벡터를 같은 크기 범위로 다시 맞춘다. attention 앞, feed forward 앞, 마지막 출력 앞에 있다.
- **val loss +0.07:** 배운 양(train loss)은 A와 거의 같다. 처음 보는 글에서 덜 확신해서, 정답을 1등으로 골라도 확률을 덜 주고 벌점을 더 받는다.
- **repetition rate −0.06:** 이유는 모른다. dropout 0.3도 확신이 줄었지만 repetition rate는 올랐으니, 확신은 원인이 아니다.

### shortcut 끄기

| | A | shortcut 끄기 |
|---|---|---|
| val loss | 4.785–4.797 | 5.399–5.501 |
| train loss | 3.728–3.749 | 5.133–5.219 |
| repetition rate | 0.124–0.170 | 0.518–0.627 |

- **하는 일:** 각 층이 "받은 값 + 층이 계산한 값"을 다음으로 넘긴다(`src/model.py`의 `TransformerBlock.forward`). 모든 token 자리, 모든 block의 attention 뒤와 feed forward 뒤에서 일어난다. 원래 Transformer에 있는 부품이다.
- **끄면:** token 하나가 출력까지 가는 값이 "e + a1 + f1 + a2 + f2"(e = token embedding + position embedding)에서 "f2(a2(f1(a1(e))))"로 바뀐다. 층이 보탤 것만 배우면 되던 구조가, 층마다 전부 다시 만들어 넘겨야 하는 구조가 된다.
- **결과:** 같은 20 epoch로 거의 배우지 못했다(train loss 5.1–5.2). 그래서 val loss와 repetition rate가 다섯 설정 중 가장 크게 나빠졌다. "지금 token의 정보가 attention에서 다른 token과 섞여 흐려진다"는 설명은 추론이고 재지 않았다.

같은 prompt에 대한 greedy 출력(seed 42, ⏎는 줄바꿈):

| prompt | A | shortcut 끄기 |
|---|---|---|
| 1편에 비해서는 | 지않는지 못한테을 레접반부분이건지고 있는건가 있는지않는거지고싶은 영화는거 같은 | 함가 핼. 함가 함가 함가 함점이 계이 계⏎이 계이 계이 계 |
| 소유와무소유.. | ..⏎내가 있는거지않는거지 못하고 싶은영화⏎왕이상한국영화는건지않는건지고싶다⏎재미없이다.⏎이건 | ㅠㅠㅠㅠㅠㅠㅠㅠㅠㅠㅠㅠ… |
| 커피내릴때 괜히 | 수준다. ㅋㅋ⏎정말 t theringooooooooooooood⏎영화가 있었어요⏎1 | 영화이건는건는건는건는건는건지⏎이게 아이게 계이 없어요⏎이 없어요⏎이 없어요⏎이 없어요⏎이 없 |

### 모델 키우기

B 설정(138만 자, 5 epoch)에서 emb 128 → 192, head 4 → 6, 층 2 → 4로 키웠다. parameter는 66만에서 217만이 된다.

| | B | 모델 키우기 |
|---|---|---|
| val loss | 4.120–4.158 | 3.835–3.841 |
| repetition rate | 0.168–0.342 | 0.279–0.474 |

사이 크기 네 개(86만, 106만, 129만, 173만)를 seed 42 하나씩 더 학습했다(`experiments/model_size_sweep.py`, 기록: [../experiments/logs/2026-12-10-model-size.md](../experiments/logs/2026-12-10-model-size.md)).

<img src="../experiments/figures/model_size.png" width="720" alt="parameter 수에 따른 val loss, 66만에서 217만까지 여섯 점">

- **val loss −0.30:** seed 4개 모두 B보다 낮았다. 다섯 설정 중 val loss를 크게 낮춘 것은 이것뿐이다.
- **repetition rate +0.13:** 두 범위가 겹쳐서 달라졌다고 말할 수 없다.

## 다시 재는 법

| 측정 | 스크립트 | 결과 파일 |
|---|---|---|
| LayerNorm, shortcut, 모델 키우기 학습 | `experiments/parts_and_size.py` | `experiments/results/parts_and_size.json`, `parts_and_size_seeds*.json` |
| dropout 0.05, 0.2 학습 | `experiments/dropout_randomness.py` | `experiments/results/dropout_randomness.json` |
| 확신과 벌점, shortcut 출력 예시 | `experiments/ablation_explain.py` | `experiments/results/ablation_explain.json` |
| 그림 | `experiments/dropout_figure.py`, `experiments/ablation_figure.py` | `experiments/figures/ablation_dropout.png`, `ablation_vs_baseline.png` |

기록: [../experiments/logs/2026-12-09-parts-and-size.md](../experiments/logs/2026-12-09-parts-and-size.md), [../experiments/logs/2026-12-10-dropout-randomness.md](../experiments/logs/2026-12-10-dropout-randomness.md).
