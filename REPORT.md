# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
### 2.3 Attention (single-head, causal multi-head)
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):
- 초기 loss와 `ln(vocab_size)` 비교: ____ vs ____
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
- tiny-batch overfit: 초기 loss ____ -> 최종 loss ____ (____ step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | | | | | |
| Light | 1000 | 64 | | | | | |
| Basic | 3000 | 128 | | | | | |

- 실행 환경 (로컬 CPU / Colab GPU 등):
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| | | | | |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| AI | Day 2 BPE의 세 TODO(`get_pair_counts`, `merge_pair`, `train` 병합 루프): AI가 생성한 코드를 직접 타이핑하고 줄마다 질문. 이웃 pair만 세는 이유, token ID와 bytes의 차이, byte·BPE·단어 단위의 차이 | 예시 3개와 `"aaabdaaabac"`의 merge 순서(동률 포함)를 손으로 먼저 계산 | `pytest tests/test_bpe.py` 17 passed, `selfcheck --day 2` 통과. Smoke vocabulary를 직접 학습해 `data/nsmc_bpe_vocab_smoke.json`과 merges 비교(같음). NSMC val 20,000자로 byte·BPE token 수 측정 |
| AI | Day 3 `GPTDatasetV1.__init__` 슬라이딩 윈도 루프: AI가 생성한 코드를 직접 타이핑하고 줄마다 질문. input·target·`max_length`·`stride`의 뜻, `range` 끝값, 슬라이스, `torch.tensor`가 하는 일, token·position embedding의 차이 | 8단어 예시로 sample을 손으로 잘라 봄(`stride` 1과 4, 끝값 4) | `pytest tests/test_dataset.py` 6 passed, `selfcheck --day 3` 통과. 노트북 셀 16–17을 실행해 `input[1:] == target[:-1]`, embedding shape `(2, 4, 8)`, 같은 token도 위치가 다르면 벡터가 다름(`False`) 확인 |
| AI | Day 4 `scaled_dot_product_attention`: AI가 제시한 코드를 직접 타이핑. Q·K·V의 역할, 마지막 두 축, causal mask, `√D` scaling, 행별 softmax, dropout 전후 weight의 차이를 질문 | `이 영화 재밌다`를 예로 score 표의 행과 열을 대응시키고, 합산과 행별 softmax의 차이 및 `√D`로 나눈 결과를 Logseq에 정리 | `tests/test_attention_practice.py` 10개 통과. BPE와 Dataset 포함 33개 통과. `selfcheck --day 4`, `ruff check src/attention_practice.py` 통과 |
| AI | Day 5 `MultiHeadAttention.forward`: AI가 제시한 코드를 직접 타이핑. `B`, `T`, `H`, `D` 축의 뜻, `view()`가 칸 수의 곱만 맞으면 모양을 바꿔 읽는 방식, head 분리와 결합에서 `transpose`의 위치를 질문 | `view()`의 쪼개기 `(B, S, 6)` → `(B, S, 2, 3)`와 합치기를 표로 대응시켜 head 분리와 결합에 연결하고 Logseq에 정리 | `tests/test_attention.py` 포함 BPE·Dataset·attention 45개 통과. `selfcheck --day 5`(12개), `ruff check src/attention.py` 통과 |
| AI | Day 6 `LayerNorm.forward`, `FeedForward.__init__`, `TransformerBlock.forward`: AI가 제시한 코드를 직접 타이핑. 함수마다 하는 일, 바뀌는 shape와 값, 필요한 이유를 질문. attention 출력의 shape(`(T, T)`가 아니라 `(B, T, C)`), shortcut과 dropout의 역할 | LayerNorm의 `dim=-1` 평균과 분산, `nn.Linear` weight 모양 `(out, in)`을 손으로 계산해 Logseq에 정리. 블록 구조를 norm → attention → dropout → 입력에 더하기 순서로 먼저 설명 | Day 2–6 pytest 58개, `selfcheck --day 6` 13개, `ruff check src/model.py` 통과. 오타 때문에 dropout 출력이 버려진 줄을 ruff F841로 찾아 수정. Light 블록 12개를 쌓아 입력과 출력의 cosine 유사도 측정: shortcut 있음 0.69, 없음 −0.02 |
| AI | Day 7 `GPTModel.forward`, `generate_text_simple`, `calc_loss_batch`: AI가 제시한 코드를 직접 타이핑(들여쓰기와 오타는 AI가 수정). `trf_blocks`와 `out_head`가 무엇인지, logits와 softmax의 위치, `(B, T, V)`를 `(B·T, V)`로 펼치는 이유, 생성 때 마지막 위치만 쓰는 이유를 질문 | 세 함수가 하는 일을 먼저 자기 말로 설명하고, `tok_emb` 출력 shape를 `(B, T, C)`로 추측 | Day 2–7 pytest 73개, `selfcheck --day 7` 28개, `ruff check src/model.py src/train.py` 통과. Smoke 초기 loss 5.861 vs `ln(300)` = 5.704. tiny-batch overfit 5.718 → 0.0030(200 step) |
| AI | Day 8 `prepare_for_classification`, `last_token_logits`: AI가 제시한 코드를 직접 타이핑(오타는 AI가 수정). `out_head`가 forward의 마지막 단계이고 backward가 아니라는 점, 교체한 `out_head`가 다음 token 점수 대신 긍정·부정 점수를 낸다는 점을 질문 | `out_head`를 mnist의 마지막 Affine과 대응시켜 봄 | 전체 pytest 84개, `selfcheck --all` 84개, ruff 통과. 노트북: padding 길이만 다른 같은 문장에서 마지막 non-pad 위치는 같은 logits(`True`), `[:, -1, :]`는 다름(`False`). 감성 분류 val 정확도 Smoke 49.7%, Light 56.3%(label 4,000개, 3 epoch) |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
