# Day 8 Light와 stage 1 최선 모델 (before/after)

숫자만 적는다. 해석은 로그에 적는다. 학습 seed는 둘 다 1개다(before: 노트북 run, after: 42).
repetition rate와 broken character share는 greedy, val review prompt 200개의 평균이다.

| 모델 | parameter | val loss | repetition rate | broken character share |
|---|---|---|---|---|
| before | 660,224 | 5.411 | 0.352 | 0.007 |
| after | 2,173,824 | 3.841 | 0.391 | 0.000 |

## 안녕?

**before, greedy**

```text
게 봤어요
었을 영화. ㅋㅋ
정말이 아깝다면에 대한 스토리
정말이 없는건가 있는 900년도 아쉬
```

**before, temperature 0.5, seed 0**

```text
 어님....
작이다.
다.려�주는 잠이 들이지ㅎㅎ
말이 있어도로간나는금한 ㅋ��
너무 최고아
```

**before, temperature 0.5, seed 1**

```text
튠장을 이게 힘도 찈이 있는 학은 짜수 무도 너무기 �의 연기는의 거이다..
이 있시이가 되다.
```

**before, temperature 0.5, seed 2**

```text
.. 무
별이건이하기에거 코 7�
에 편어어. 7�도 대한 주인공 OO 보픈. ㅋㅋ
```

**after, greedy**

```text
 ㅋㅋ
내가 본 영화중에 대한 이야기를 보면 좋겠다. 이 영화는 정말 재밌게 봤어요
정말 재밌게 봤어요. . . .
```

**after, temperature 0.5, seed 0**

```text
 어떻게 될까??
주연들의 연기가 아깝다
지루하고 오히려 보면 좋겠습니다. . . . .
```

**after, temperature 0.5, seed 1**

```text
 이거 보고싶은 영화는 이유가 있나? ㅡㅡ
평점이 낮아요.완전 재밌게 봤네요
평점이 너무 낮아요. ㅋㅋ
```

**after, temperature 0.5, seed 2**

```text
 곧에서도 이거 보고싶은데
참이버 평점에 낮은거야? 7점을 버렸다.
별로였는데 영화보다 재밌음
```


## 이 영화 진짜

**before, greedy**

```text
 ㅋㅋ
정말 ㅇ. ㅋㅋ
정말 90년전에 계. ㅌ이 없는 990년전에 ㅎㅎ
정말이 아
```

**before, temperature 0.5, seed 0**

```text
 어님....
작이 없다.도
주는 내용이 너무는 평지ㅎㅎ
말이 있어도로것나는금....
. 연기도 잘 봤라는
```

**before, temperature 0.5, seed 1**

```text
 �장의 이게 힘도 차고... ��이 더�다�을때기 �과글로 �
다..

개고 다가 되다.
```

**before, temperature 0.5, seed 2**

```text
 소고..!
이건이하기에 이영화
여영화이거에지...로 보면 있는게 아주고 재 무 OO고픈. ㅋㅋ
```

**after, greedy**

```text
 재밌게 봤어요
정말 재밌게 봤어요
정말 재밌게 봤어요
정말 재밌게 봤어요~^^
1점도 아까운 영화. . . . 
```

**after, temperature 0.5, seed 0**

```text
 어떻게 될다. . . . . . ㅎㅎ
말이 필요없다
이 영화는 최근데
너무나�
```

**after, temperature 0.5, seed 1**

```text
 이상하지만 이게 힘들었다. 편집은 물론가는 무서운 관계의 일이 있는 영화. 가슴이다.
```

**after, temperature 0.5, seed 2**

```text
 잘 살짝이 아니라 ㅋ
누님이 너무 예쁘지 않았다. 영화는 절대 주인공은 어떤 영화. .
```


## 옹알이를 할 줄 아니..?

**before, greedy**

```text
이 없는건는건는건는건는건가 있는건가 있는건가 있는건가 있는건는건가 있는건는건는건가는
```

**before, temperature 0.5, seed 0**

```text
 어님....
작
정말 무..
주는 잠이 없는 보여지ㅎㅎ��몜수다
고 이영화
금....
가 아닄리시라는
```

**before, temperature 0.5, seed 1**

```text
와�장을 이게 힘도 차어히0�이 더�다�을듯기 �의신는의 거이다..
고 1점 가하면의 이
```

**before, temperature 0.5, seed 2**

```text
.. 무
별이건이하면서에거지운
영화이거에것도로 보면 있이게 봤는데는 스분이 무 OO이피. 재밌음
```

**after, greedy**

```text
 ㅋㅋ
내가 본 영화중에 가장 재밌게 봤어요
1점도 아까운 영화. . . . . . . . .
```

**after, temperature 0.5, seed 0**

```text
 어느낌이 없다. . . . . . ㅎㅎ
말이 없는 영화. . . . . . . .
```

**after, temperature 0.5, seed 1**

```text
 이거 보고 있는건 풍경이다. 정말 ㅡㅡ
평점이 너무 낮은듯
1점도 아깝다. 이 영화에도 아까운 영화.. 이
```

**after, temperature 0.5, seed 2**

```text
....
재밌구요
비슷에는 취향이에는 필요없다. 나올수 있는것 같다. 이야기를 위해
```


## 너는 어떤 걸로 학습된 모델이니?

**before, greedy**

```text
이거리는 ㅌ이 없는건가 있는건가 있는건는건....
이 있는건는 OOO�이다. 이영화가 있는건
```

**before, temperature 0.5, seed 0**

```text
 어님
여작�어의 OO주는 잠이중 평지ㅎㅎ
 오게 봤어대로
나 내금....
가 아닄리시라는
```

**before, temperature 0.5, seed 1**

```text
와... 9 이게 힘도 내인지히 ��학은 짌�을때 무 �의신아의 념인가 있어도 아름다
```

**before, temperature 0.5, seed 2**

```text
.. 무
별이 이 영화하기에거 코�영화이 어떨들이 만들어어떠�하기에 대 주인공는 분위도 영화. 계
```

**after, greedy**

```text
 ㅋㅋ
내가 본 영화중에 가장 재밌게 봤던 영화. . . . . . . . . . . . 
```

**after, temperature 0.5, seed 0**

```text
 어떻게 될다. . . . . . ㅎㅎ
영화가 제목이랑 비교하지않는 것이다.
이런영화
```

**after, temperature 0.5, seed 1**

```text
 이상하지만 이게 특히 정신히 발견하다...
평점이 너무 낮아서 높아서
허접하면 이거
```

**after, temperature 0.5, seed 2**

```text
 ㅋㅋ
내가 본 영화중에 한번 다시 봐도 스토리도 어떤 둘집이고....
이런영화가 왜이렇게 낮아서 보
```

