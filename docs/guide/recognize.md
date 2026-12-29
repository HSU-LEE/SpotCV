# 물건 등록해서 찾기

사진으로 물건을 등록하면(`learn`) 다른 사진에서 찾아요(`detect`). 학습 시간이 없어서 등록한 다음 바로 쓸 수 있어요.

![등록한 물건을 찾은 모습](../images/recognize.jpg)

```python
import spotcv
from spotcv import datasets

product = datasets.load("product").image        # 흰 배경에 놓인 차 상자
shelf = datasets.load("shelf").image

rec = spotcv.Recognizer()
rec.learn("차 상자", product)
for d in rec.detect(shelf):
    print(d.label, round(d.score, 2), d.center, d.angle)
```

무늬가 있는 물건은 무늬로, 무늬가 없는 물건은 윤곽과 안쪽 색으로 찾아요. 어느 쪽을 쓸지는 알아서 정해요.

`d.angle`은 등록한 사진보다 반시계 방향으로 얼마나 돌았는지(0~360도)예요. 같은 물건이 여러 개면 모두 찾아요.

## 등록하는 방법

사진에서 물건이 어디인지 알려 주는 방법이 다섯 가지예요. 위에서부터 편한 것을 쓰면 돼요.

| 방법 | 언제 |
|---|---|
| 사진만 | 무늬 없는 단순한 배경에 물건 하나만 있을 때 |
| `box=(x, y, w, h)` | 배경이 복잡하거나 물건이 여럿일 때. 조금 넉넉해도 돼요 |
| `background=사진` | 카메라가 고정되어 있을 때. 물건을 치운 같은 자리의 사진을 줘요 |
| `polygon=[(x, y), ...]` | 물건과 배경의 색이 비슷할 때. 준 둘레를 그대로 믿어요 |
| `mask=배열` | 다른 프로그램이 이미 오려 준 것이 있을 때. 그대로 믿어요 |

```python
wood = datasets.make_scene([], background="wood").image                     # 빈 책상
scene = datasets.make_scene(["book"], spots=[(480, 360, 1.2)], background=wood)
photo, book = scene.image, scene.truth[0]

rec = spotcv.Recognizer()
rec.learn("책", photo, box=(370, 215, 220, 290))
rec.learn("책", photo, background=wood)
rec.learn("책", photo, polygon=book.polygon)
n = rec.learn("책", photo, mask=book.mask(photo.shape))
print(n)                # 4. 이 이름으로 등록된 사진 수
```

`background`는 `box`와 함께 줄 수 있고, `box`, `polygon`, `mask`는 하나만 줄 수 있어요.

제대로 오려졌는지 눈으로 확인할 수 있어요. 물건 밖은 흰색이에요. 배경이 함께 들어가 있으면 다른 방법으로 다시 등록하세요.

```python
spotcv.write("check.png", rec.views("책")[0])
```

물건과 배경을 잘 나누지 못했으면 등록은 하고 경고를 내요. 이때도 위처럼 확인하고, `polygon`이나 `background`를 주세요.

## 사진은 몇 장이 필요한가요

찾고 싶은 면마다 한 장이면 돼요. 앞면만 등록하면 앞면만 찾아요. 뒷면도 찾으려면 뒷면을 찍어 같은 이름으로 더하세요.

```python
juice = datasets.make_scene(["juice"], spots=[(480, 360, 1.5)], background="white").image
tuna = datasets.make_scene(["tuna"], spots=[(480, 360, 1.5)], background="white").image

rec = spotcv.Recognizer()
rec.learn("간식", [juice, tuna])                # 한 번에 여러 장
rec.learn("간식", product)                      # 나중에 한 장 더
print(rec.labels, len(rec))                     # ['간식'] 1
```

- 여러 장과 함께 `box`를 주려면 사진마다 하나씩, 같은 길이의 목록으로 주세요.
- 한 장이라도 등록할 수 없으면 `LearnError`를 내고 아무것도 바꾸지 않아요.
- `d.data["view"]`는 몇 번째 사진과 맞았는지예요(0부터).

## 비슷한 물건 구별하기

선반에는 차 상자와 비슷하게 생긴 다른 상자도 있어요. 색이 많이 다르면 알아서 거르지만, 색까지 비슷하면 차 상자라고 할 수도 있어요. **헷갈리는 물건도 자기 이름으로 등록하는 것**이 가장 좋은 방법이에요.

```python
rec = spotcv.Recognizer()
rec.learn("차 상자", product)
rec.learn("다른 상자", shelf, box=(485, 485, 160, 215))
rec.learn("다른 상자", shelf, box=(5, 90, 195, 265))

found = rec.detect(shelf)
print(found.counts())
tea = found.filter("차 상자")
```

<a id="unsure"></a>

## 헷갈리는 결과

한 자리에 두 이름이 비슷하게 맞으면, 틀린 답을 하는 대신 결과에서 빼요. `unsure=True`를 주면 이름을 `"?"`로 해서 보여 주고, 두 이름은 `data["maybe"]`에 있어요.

```python
twin = product.copy()
twin[380:420, 340:620] = 40, 40, 200            # 띠 하나만 다른 상자

rec = spotcv.Recognizer()
rec.learn("보통 맛", product)
rec.learn("매운 맛", twin)
for d in rec.detect(shelf, unsure=True):
    if d.label == "?":
        print(d.center, d.data["maybe"])        # ['보통 맛', '매운 맛']
```

거의 같은 두 물건은 다른 부분만 따로 등록하거나, 찾은 자리를 `d.crop(image)`로 오려 [색](colors-shapes-lines.md)을 보는 편이 나아요.

**형제 제품을 조심하세요.** 배치와 색이 같고 글자만 다른 제품은 등록하지 않으면 등록한 쪽 이름으로 답할 때가 있어요. 함께 보일 수 있는 형제 제품은 모두 자기 이름으로 등록하세요. 흰색, 회색, 연분홍, 하늘색처럼 옅은 색만 다른 제품은 구별하지 못해요.

## 결과에 들어 있는 것

| 값 | 뜻 |
|---|---|
| `label`, `score` | 등록한 이름, 0~1 점수. 확률은 아니에요 |
| `polygon` | 물건 둘레. 가려진 부분이 있어도 전체 둘레를 어림해서 줘요 |
| `angle` | 등록한 사진에서 반시계 방향으로 돈 각도 |
| `data["view"]` | 맞은 등록 사진의 차례 |
| `data["source"]` | 무엇으로 찾았는지. `"texture"`는 무늬, `"contour"`는 윤곽 |
| `data["scores"]` | 점수가 어떻게 나왔는지. 문제를 살필 때만 쓰세요. 버전에 따라 바뀔 수 있어요 |

그리기, 고르기, 저장은 [결과 다루기](results.md)에 있어요.

## 저장하고 불러오기

```python
rec.save("my_things")                           # 폴더에 PNG와 spotcv.json
rec = spotcv.Recognizer.load("my_things")       # spotcv.Recognizer("my_things")와 같아요

rec.forget("매운 맛")
rec.save("my_things")                           # 지운 것은 다시 저장해야 폴더에 반영돼요
print(rec.labels)                               # ['보통 맛']
```

저장하는 것은 사진에서 오린 물건 그림이에요. 폴더를 통째로 복사하면 다른 컴퓨터에서도 써요. 예전 `robotarm_vision`으로 등록한 폴더는 `Recognizer.from_robotarm(폴더)`로 읽을 수 있어요.

## 잘 찾게 하려면

- **크게, 또렷하게 찍으세요.** 물건이 사진의 절반쯤 차면 좋아요. 흐리면 무늬가 사라져요.
- **정면에서 찍으세요.** 비스듬한 사진 하나보다 정면 사진 하나가 여러 방향에서 더 잘 맞아요.
- **배경은 단순하게, 물건과 다른 색으로** 하세요.
- **번쩍이는 빛을 피하세요.** 빛이 비친 자리도 무늬로 등록돼요.
- 등록하기 전에 `spotcv.quality.measure(사진).problems`를 보면 흐리거나 어두운 사진을 거를 수 있어요. [보정과 화질](enhance-quality.md)을 보세요.

## 안 되는 것

- **종류 알아보기.** 컵 하나를 등록해도 다른 모양의 컵은 찾지 못해요.
- **모양이 흔한 민무늬 물건 구별하기.** 무늬 없는 공이나 원통은 모양과 색이 비슷한 다른 물건과 구별하지 못해요. 알아볼 것이 너무 없으면 등록할 때 `LearnError`가 나요.
- **색이 아주 진한 조명.** 색이 등록한 사진과 많이 다르면 다른 물건으로 봐요. 그 조명에서 찍은 사진도 등록하세요.
- **투명하거나 거울 같은 물건.** 주변에 따라 모습이 바뀌어요.
- **모양이 바뀌는 것.** 구겨진 옷, 케이블, 사람은 어려워요.
- **아주 작게 나온 물건.** 큰 사진은 긴 변 1280px로 줄여서 찾아요. 작은 물건은 그 부분을 오려서 주세요.
- **등록하지 않은 면.** 앞면만 등록하고 옆에서 보면 찾지 못해요.

어떤 조건에서 얼마나 찾는지는 [측정 결과](../benchmarks.md)에, 내 사진으로 재는 방법은 [성적 매기기](evaluate.md)에 있어요. API: [등록해서 찾기](../api/recognize.md)
