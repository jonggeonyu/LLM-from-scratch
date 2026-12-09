# Basic run: 세 모델을 같은 val 글로 잼

숫자만 적는다. 해석은 로그에 적는다. 학습 seed는 세 모델 모두 1개다(Day 8 Light: 노트북 run, stage 1 bigger: 42, Basic: 42).
Basic은 early stopping으로 step 4700 (epoch 11.99)의 checkpoint를 썼다. 멈춘 이유: 8 measurements without a new lowest val loss, step 5500, 학습 1922초.
Basic의 val loss는 checkpoint를 고를 때 쓴 글과 같은 글(nsmc_lm_val.txt 전체)로 잰 값이다.
val loss는 token당 값이라 vocab_size가 다르면 직접 비교할 수 없다. bits per byte = (val token 수 / val UTF-8 byte 수) x val loss / ln 2.
repetition rate는 3-token 묶음을 세므로 tokenizer에 따라 달라진다. broken character share는 글자 단위다. 둘 다 greedy, val review prompt 200개의 평균이다.

| 모델 | seed 수 | vocab_size | context | parameter | val loss | val token 수 | bits per byte | repetition rate | broken character share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Day 8 Light | 1 | 1,000 | 64 | 660,224 | 5.411 | 100,615 | 2.673 | 0.352 | 0.007 |
| stage 1 bigger | 1 | 1,000 | 64 | 2,173,824 | 3.841 | 100,615 | 1.897 | 0.391 | 0.000 |
| Basic | 1 | 3,000 | 128 | 2,954,112 | 5.452 | 71,350 | 1.910 | 0.187 | 0.002 |

## 안녕?

**Day 8 Light, greedy**

```text
게 봤어요
었을 영화. ㅋㅋ
정말이 아깝다면에 대한 스토리
정말이 없는건가 있는 900년도 아쉬
```

**Day 8 Light, temperature 0.5, seed 0**

```text
 어님....
작이다.
다.려�주는 잠이 들이지ㅎㅎ
말이 있어도로간나는금한 ㅋ��
너무 최고아
```

**Day 8 Light, temperature 0.5, seed 1**

```text
튠장을 이게 힘도 찈이 있는 학은 짜수 무도 너무기 �의 연기는의 거이다..
이 있시이가 되다.
```

**Day 8 Light, temperature 0.5, seed 2**

```text
.. 무
별이건이하기에거 코 7�
에 편어어. 7�도 대한 주인공 OO 보픈. ㅋㅋ
```

**stage 1 bigger, greedy**

```text
 ㅋㅋ
내가 본 영화중에 대한 이야기를 보면 좋겠다. 이 영화는 정말 재밌게 봤어요
정말 재밌게 봤어요. . . .
```

**stage 1 bigger, temperature 0.5, seed 0**

```text
 어떻게 될까??
주연들의 연기가 아깝다
지루하고 오히려 보면 좋겠습니다. . . . .
```

**stage 1 bigger, temperature 0.5, seed 1**

```text
 이거 보고싶은 영화는 이유가 있나? ㅡㅡ
평점이 낮아요.완전 재밌게 봤네요
평점이 너무 낮아요. ㅋㅋ
```

**stage 1 bigger, temperature 0.5, seed 2**

```text
 곧에서도 이거 보고싶은데
참이버 평점에 낮은거야? 7점을 버렸다.
별로였는데 영화보다 재밌음
```

**Basic, greedy**

```text

이 영화중 가장 좋아하는 영화중 가장 인상깊게 만든거냐?
정말 재미있어요~!!
이 영화중 최고~!!
정말 재미있어요~!!
너무너무 재미있어요~^^
평점이 너무 높
```

**Basic, temperature 0.5, seed 0**

```text

영화보다가 중간에 보시길.
뭐라가 왜 이런영화라고 생각보다 훨씬 무섭지 않을것들 좀비추어난 영화다 이게 뭐야 할 수 있을까?
장하긴데요
```

**Basic, temperature 0.5, seed 1**

```text

이제에서 봤는데 너무나다만 썩�매력을 보시길
미국인은 이런영화도 이쁘게 본건지? 이어지는 않는 마지막 장면이여

```

**Basic, temperature 0.5, seed 2**

```text

이 영화에서 봤음. 일이 많은걸 왜 보기엔 너무 재밌네이버 평점이 너무 높아있지만 아마나. 고민부러워서 10점 준다 진짜 ~!
시간이
```


## 이 영화 진짜

**Day 8 Light, greedy**

```text
 ㅋㅋ
정말 ㅇ. ㅋㅋ
정말 90년전에 계. ㅌ이 없는 990년전에 ㅎㅎ
정말이 아
```

**Day 8 Light, temperature 0.5, seed 0**

```text
 어님....
작이 없다.도
주는 내용이 너무는 평지ㅎㅎ
말이 있어도로것나는금....
. 연기도 잘 봤라는
```

**Day 8 Light, temperature 0.5, seed 1**

```text
 �장의 이게 힘도 차고... ��이 더�다�을때기 �과글로 �
다..

개고 다가 되다.
```

**Day 8 Light, temperature 0.5, seed 2**

```text
 소고..!
이건이하기에 이영화
여영화이거에지...로 보면 있는게 아주고 재 무 OO고픈. ㅋㅋ
```

**stage 1 bigger, greedy**

```text
 재밌게 봤어요
정말 재밌게 봤어요
정말 재밌게 봤어요
정말 재밌게 봤어요~^^
1점도 아까운 영화. . . . 
```

**stage 1 bigger, temperature 0.5, seed 0**

```text
 어떻게 될다. . . . . . ㅎㅎ
말이 필요없다
이 영화는 최근데
너무나�
```

**stage 1 bigger, temperature 0.5, seed 1**

```text
 이상하지만 이게 힘들었다. 편집은 물론가는 무서운 관계의 일이 있는 영화. 가슴이다.
```

**stage 1 bigger, temperature 0.5, seed 2**

```text
 잘 살짝이 아니라 ㅋ
누님이 너무 예쁘지 않았다. 영화는 절대 주인공은 어떤 영화. .
```

**Basic, greedy**

```text
 재미없음 ^^
추수님이 왜 이런영화라.
정말 재미있어요~!!
추��게임?
이 영화중에서 봤는데 정말 재미있어요~^^
평점이 너무
```

**Basic, temperature 0.5, seed 0**

```text
 재미없다 ㅋㅋ
박중 최고임? ㅡ.ㅋ
이걸 영화중훈훈훈훈훈훈만나쁜이에 감상에 빠진다. 그래서 더럽게 재미없다. 어린애
```

**Basic, temperature 0.5, seed 1**

```text
 재미없음이입력도 기대되는데 진짜 이뢰�하거나 오랜만화할게 되었는지...
내고보는 내내 지루하다니다 ㅋㅋㅋㅋㅋㅋ이여주
```

**Basic, temperature 0.5, seed 2**

```text
 최악이다!!
아무서 봤는데...이 넘치게 본거리가 필요없음
재밌어진이 넘어. 그냥 고발연기력이 한계가를 달려주는거운 영화
```


## 옹알이를 할 줄 아니..?

**Day 8 Light, greedy**

```text
이 없는건는건는건는건는건가 있는건가 있는건가 있는건가 있는건는건가 있는건는건는건가는
```

**Day 8 Light, temperature 0.5, seed 0**

```text
 어님....
작
정말 무..
주는 잠이 없는 보여지ㅎㅎ��몜수다
고 이영화
금....
가 아닄리시라는
```

**Day 8 Light, temperature 0.5, seed 1**

```text
와�장을 이게 힘도 차어히0�이 더�다�을듯기 �의신는의 거이다..
고 1점 가하면의 이
```

**Day 8 Light, temperature 0.5, seed 2**

```text
.. 무
별이건이하면서에거지운
영화이거에것도로 보면 있이게 봤는데는 스분이 무 OO이피. 재밌음
```

**stage 1 bigger, greedy**

```text
 ㅋㅋ
내가 본 영화중에 가장 재밌게 봤어요
1점도 아까운 영화. . . . . . . . .
```

**stage 1 bigger, temperature 0.5, seed 0**

```text
 어느낌이 없다. . . . . . ㅎㅎ
말이 없는 영화. . . . . . . .
```

**stage 1 bigger, temperature 0.5, seed 1**

```text
 이거 보고 있는건 풍경이다. 정말 ㅡㅡ
평점이 너무 낮은듯
1점도 아깝다. 이 영화에도 아까운 영화.. 이
```

**stage 1 bigger, temperature 0.5, seed 2**

```text
....
재밌구요
비슷에는 취향이에는 필요없다. 나올수 있는것 같다. 이야기를 위해
```

**Basic, greedy**

```text
 정말 좋다....
정말 재미있어요.
정말 재미있어요~!!
칼스텔끔한 액션영화!
정말 재미있어요~!!
내가 본영화에휴~!!
이걸로맨
```

**Basic, temperature 0.5, seed 0**

```text

영화를 떠올로 한계가자 하는지우리는 감독님이들이 너무좋았을까?
나쁜것 같은데..정말 재밌다잉클로도하긴 하지만 그래도
```

**Basic, temperature 0.5, seed 1**

```text

이걸 보여주세요.
완전총찝찝찝찝찝하고 봤는데 정말 아름답게 되었는지...
내인생최고의영화만화책을정도로 재미없다~
3
```

**Basic, temperature 0.5, seed 2**

```text

이렇게 좋다
괜찮은 영화
한마디로 흥미진진하라는 것을 알게 되는 영화.. 정말 훌륭한 메세상하고 그거린다.
그냥 한참...아야지
한국영화임...
```


## 너는 어떤 걸로 학습된 모델이니?

**Day 8 Light, greedy**

```text
이거리는 ㅌ이 없는건가 있는건가 있는건는건....
이 있는건는 OOO�이다. 이영화가 있는건
```

**Day 8 Light, temperature 0.5, seed 0**

```text
 어님
여작�어의 OO주는 잠이중 평지ㅎㅎ
 오게 봤어대로
나 내금....
가 아닄리시라는
```

**Day 8 Light, temperature 0.5, seed 1**

```text
와... 9 이게 힘도 내인지히 ��학은 짌�을때 무 �의신아의 념인가 있어도 아름다
```

**Day 8 Light, temperature 0.5, seed 2**

```text
.. 무
별이 이 영화하기에거 코�영화이 어떨들이 만들어어떠�하기에 대 주인공는 분위도 영화. 계
```

**stage 1 bigger, greedy**

```text
 ㅋㅋ
내가 본 영화중에 가장 재밌게 봤던 영화. . . . . . . . . . . . 
```

**stage 1 bigger, temperature 0.5, seed 0**

```text
 어떻게 될다. . . . . . ㅎㅎ
영화가 제목이랑 비교하지않는 것이다.
이런영화
```

**stage 1 bigger, temperature 0.5, seed 1**

```text
 이상하지만 이게 특히 정신히 발견하다...
평점이 너무 낮아서 높아서
허접하면 이거
```

**stage 1 bigger, temperature 0.5, seed 2**

```text
 ㅋㅋ
내가 본 영화중에 한번 다시 봐도 스토리도 어떤 둘집이고....
이런영화가 왜이렇게 낮아서 보
```

**Basic, greedy**

```text
)을 다행을 준다.
정말 재미있어요.
아버지와르면서 본게 없어설픈ㄴ이하던데...이하여
역시나...이 넘어설픈
```

**Basic, temperature 0.5, seed 0**

```text

영화를 떠올로 변화가를 지켜야말이 없다. 특히 마지막 최고의 영화라고 생각나만나. 스토리에 감안하고싶은거 같다, 캐릭터들을 위해집
```

**Basic, temperature 0.5, seed 1**

```text

이제에서 봤는데 너무나다만 쪽으로 영화다음을 보시길
제가 본인은 이런영화보는건지...
내는 제작비하던 기억이 난 웬영상욱
```

**Basic, temperature 0.5, seed 2**

```text

이렇게 알바를 너무 멋있었어요
재밌게 봤어요~^^
이 영화중에서 봤는데 정말 정말재밋음 ...
너무너무너무 재미있어요~
독립영화도 좋고 내용도 재미있어요 (
```

