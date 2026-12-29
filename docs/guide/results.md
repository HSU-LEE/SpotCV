# 결과 다루기

모든 인식기의 `detect()`는 `Results`를 돌려줘요. `Detection`의 목록이고, 점수가 높은 것이 앞에 있어요.

```python
import spotcv
from spotcv import Detection, Results, datasets

image = datasets.load("shapes").image
found = spotcv.detect(image, "color", "shape")

print(found)                    # 이름마다 몇 개인지
print(len(found), found[0])     # list처럼 써요
```

## Detection: 찾은 것 하나

```python
d = found[0]
x, y = d.center
print(d.label, d.score, d.kind, d.angle, d.data)
```

| 값 | 뜻 |
|---|---|
| `label` | 이름. 등록한 이름, `"red"`, `"circle"` 등 |
| `score` | 0~1. 클수록 확실해요. 확률은 아니에요 |
| `kind` | 찾은 인식기: `"object"`, `"color"`, `"shape"`, `"line"`, `"code"`, `"marker"`, `"motion"`, `"template"` |
| `polygon` | 둘레 점 `(N, 2)` |
| `center` | 넓이의 한가운데 `(x, y)` |
| `box` | 반듯한 상자 `(x, y, w, h)`. 화면 밖으로 나갈 수 있어요 |
| `corners`, `size` | 가장 작은 기울어진 상자의 네 꼭짓점, (긴 변, 짧은 변) |
| `area` | 넓이(px²) |
| `angle` | 반시계 방향 도(度). 방향이 없으면 `None`. 자세한 뜻은 인식기마다 달라요 |
| `data` | 인식기마다 다른 값. JSON으로 바꿀 수 있는 것만 있어요 |
| `id` | 추적기가 붙인 번호. 추적하지 않았으면 `None` |

좌표는 모두 **준 그림의 px**이고, 왼쪽 위 픽셀의 한가운데가 `(0, 0)`이에요. 안에서 그림을 줄여 찾았더라도 원래 크기로 돌려줘요.

```python
piece = d.crop(image, margin=0.1)       # 상자보다 10%씩 넓게 오린 그림
inside = d.mask(image.shape)            # 물건 안쪽이 True인 배열
print(d.iou(found[1]))                  # 두 상자가 겹치는 정도, 0~1
mine = Detection.from_box("컵", 0.9, (10, 20, 100, 50))         # 직접 만들기
```

## 고르기

```python
shapes = found.filter(kind="shape", min_score=0.7)
warm = found.filter(label=["red", "orange"])
left = found.filter(inside=(0, 0, 480, 720), min_area=1000)     # 한가운데가 상자 안에 있는 것
one = found.best("red")                 # 점수가 가장 높은 것. 없으면 None
print(shapes.counts(), len(warm), len(left), one)

by_x = sorted(found, key=lambda d: d.center[0])                 # 왼쪽부터
```

겹친 것은 `spotcv.suppress()`가 점수 높은 하나만 남겨요. 보통은 인식기가 이미 했고, 여러 결과를 합칠 때만 필요해요.

```python
both = Results(spotcv.suppress(shapes + shapes, iou=0.5))
```

## numpy 배열로

```python
print(found.boxes.shape)                # (N, 4) x, y, w, h
print(found.centers.shape)              # (N, 2)
print(found.scores, found.labels)
```

아무것도 못 찾아도 모양은 `(0, 4)`, `(0, 2)`라서 따로 살피지 않아도 돼요.

## 그리기

```python
picture = found.draw(image)                         # 새 그림. image는 그대로예요
plain = found.draw(image, labels=False, thickness=2)
spotcv.write("found.jpg", picture)
```

`spotcv.draw(image, 목록)`도 같아요. 이쪽은 추적기의 `Track` 목록도 그려요. 한글 이름을 쓰려면 Pillow(`pip install pillow`)와 한글 글꼴이 있어야 해요. 없으면 경고하고 번호로 그려요.

## 저장하고 읽기

```python
found.save("found.json")
again = Results.load("found.json")
rows = found.to_dicts()                             # dict의 목록
text = found.to_json()                              # 글자
print(rows[0]["label"], rows[0]["center"])
```

다른 언어에서 읽을 때 쓰는 열쇠는 `label`, `score`, `kind`, `id`, `center`, `box`, `angle`, `polygon`, `data`예요. 좌표는 소수 둘째 자리까지 저장해요. 폴더가 없으면 만들어요.

API: [기본](../api/core.md) · [입력과 그리기](../api/io.md)
