# Light 모델에 처음 말을 걸어 본 기록 (2026-12-08)

- 모델: `data/light_ckpt.pth` (`gpt-lab.ipynb` Light 사전 학습 그대로: 파라미터 660,224, NSMC 10만 자, 5 epoch, 학습 26초, 마지막 val loss 5.633)
- 도구: `python experiments/try_model.py` (greedy, `temperature` 0, 새 token 40개)
- 아래는 터미널 출력 원문이에요.

```text
❯ ../.venv-llm/bin/python experiments/try_model.py
light: vocab 1000, context 64
commands: :t temperature  :k top-k  :n new tokens  :s samples  :q quit

[t=0.0 k=0 n=40 s=1]
> 안녕?
  5 tokens: ["'�' (bytes ec 95)", "'��' (bytes 88 eb)", "'�' (bytes 85)", "'�' (bytes 95)", "'?'"]
  next-token top 5:
      1.7%  '게'
      1.6%  '이'
      1.1%  '거'
      1.1%  '는'
      0.9%  ' 영화'
  (1) 안녕?게 봤어요
었을 영화. ㅋㅋ
정말이 아깝다면에 대한 스토리
정말이 없는건가 있는 900년도 아쉬

[t=0.0 k=0 n=40 s=1]
>이 영화 진짜
  3 tokens: ["'이'", "' 영화'", "' 진짜'"]
  next-token top 5:
      1.4%  ' '
      1.1%  ' �' (bytes 20 eb)
      0.9%  ' 이'
      0.9%  ' �' (bytes 20 ec)
      0.9%  ' 정말'
  (1) 이 영화 진짜 ㅋㅋ
정말 ㅇ. ㅋㅋ
정말 90년전에 계. ㅌ이 없는 990년전에 ㅎㅎ
정말이 아

[t=0.0 k=0 n=40 s=1]
> 옹알이를 할 줄 아니..?
  12 tokens: ["'�' (bytes ec 98)", "'�' (bytes b9)", "'�' (bytes ec 95)", "'�' (bytes 8c)", "'이'", "'를'", "' 할'", "' �' (bytes 20 ec a4)", "'�' (bytes 84)", "' 아니'", "'..'", "'?'"]
  next-token top 5:
      2.0%  '이'
      1.6%  ' '
      1.4%  ' 영화'
      1.3%  '�' (bytes ec)
      1.2%  '\n'
  (1) 옹알이를 할 줄 아니..?이 없는건는건는건는건는건가 있는건가 있는건가 있는건가 있는건는건가 있는건는건는건가는

❯ ../.venv-llm/bin/python experiments/try_model.py
light: vocab 1000, context 64
commands: :t temperature  :k top-k  :n new tokens  :s samples  :q quit

[t=0.0 k=0 n=40 s=1]
> 너는 어떤 걸로 학습된 모델이니?
  20 tokens: ["'�' (bytes eb 84)", "'�' (bytes 88)", "'는'", "' 어'", "'�' (bytes eb 96)", "'�' (bytes a4)", "' �' (bytes 20 ea b1)", "'�' (bytes b8)", "'로'", "' '", "'학'", "'습'", "'�' (bytes eb 90)", "'�' (bytes 9c)", "' 모'", "'�' (bytes eb 8d)", "'�' (bytes b8)", "'이'", "'니'", "'?'"]
  next-token top 5:
      1.5%  '이'
      1.3%  '다.\n'
      1.3%  ' 영화'
      1.3%  '거'
      1.0%  ' '
  (1) 너는 어떤 걸로 학습된 모델이니?이거리는 ㅌ이 없는건가 있는건가 있는건는건....
이 있는건는 OOO�이다. 이영화가 있는건
```

## 이 기록에서 정의한 문제 네 가지

1. 입력이 깨진 byte 조각으로 잘린다 ("너는 어떤 걸로 학습된 모델이니?"는 20 token 중 8개가 조각).
2. 질문에 답하지 않고 리뷰처럼 이어 쓴다.
3. 같은 덩어리를 반복한다 ("있는건가 있는건가").
4. 다음 token 1등 후보의 확률이 1–2%뿐이다.
