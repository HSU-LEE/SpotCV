# 두 그림 맞추기

같은 것을 찍은 두 그림을 맞춰요.

| 하고 싶은 일 | 함수 |
|---|---|
| a의 이 점이 b의 어디인지 | `match(a, b)` |
| 한 그림을 다른 그림에 겹쳐 놓기 | `align(image, reference)` |
| 정상 사진과 달라진 곳 찾기 | `difference(image, reference)` |
| 여러 장을 넓은 한 장으로 | `stitch(images)` |

평평한 것(문서, 상자 앞면, 화면)을 찍었거나, 한자리에서 카메라만 돌려 찍은 사진에 맞아요.

## 같은 자리 찾기: match

```python
import spotcv
from spotcv import datasets

product = datasets.load("product").image
shelf = datasets.load("shelf").image

m = spotcv.match(product, shelf)
if m:                                               # 같은 것이 없으면 None
    print(m.score, len(m.points_a))
    print(m.transform((480, 360)))                  # product의 점이 shelf의 어디인지
```

`m.matrix`는 a의 px를 b의 px로 옮기는 3x3이고, `points_a`와 `points_b`는 서로 맞은 점들이에요. `match`는 한 자리만 찾아요. 같은 물건을 모두 찾으려면 [Recognizer](recognize.md)를 쓰세요.

## 겹쳐 놓기: align

```python
reference = datasets.load("desk").image
photo, _ = datasets.augment(reference, seed=2, rotation=6)      # 조금 비뚤게 다시 찍은 사진

flat, m = spotcv.align(photo, reference)            # reference와 크기가 같은 그림, 어떻게 맞았는지
print(flat.shape, m.score)
```

`photo`에 없는 곳은 검게 남아요. 맞지 않는 두 그림이면 `ImageError`를 내요.

## 달라진 곳: difference

![달라진 곳을 표시한 모습](../images/difference.jpg)

정상인 사진 한 장과 견주어 빠지거나, 더해지거나, 바뀐 곳을 찾아요. 위치, 밝기, 색조가 조금 달라도 돼요.

```python
now = datasets.make_scene(["coin"], spots=[(850, 620)], background=reference).image     # 동전이 하나 놓였어요
for d in spotcv.difference(now, reference):
    print(d.box, d.data["contrast"], d.data["reference_box"])
```

| 값이나 옵션 | 뜻 |
|---|---|
| `d.box`, `d.polygon` | `image`에서의 자리 |
| `d.data["reference_box"]` | `reference`에서의 자리 |
| `d.data["contrast"]` | 달라진 정도(밝기 단계, 0~255) |
| `threshold=25` | 이보다 많이 달라진 곳만 봐요. 자잘한 것이 나오면 올리세요 |
| `min_size=6` | 두 변이 모두 이보다 작으면 버려요(px) |
| `aligned=True` | 화면 갈무리나 고정된 카메라처럼 이미 겹치는 그림이면 맞추기를 건너뛰어요. 더 빠르고 정확해요 |

카메라를 고정할 수 있으면 고정하세요. 비스듬히 다시 찍은 사진은 입체의 옆면이나 빛 반사 때문에 달라지지 않은 곳이 나오기도 해요. 결과는 다른 인식기와 같은 `Results`예요.

## 파노라마: stitch

![이어 붙인 사진](../images/panorama.jpg)

```python
left, middle, right = (reference[:, x:x + 480] for x in (0, 240, 480))
wide = spotcv.stitch([right, left, middle], crop=True)          # 순서는 섞여 있어도 돼요
print(wide.shape)
```

- 한자리에 서서 카메라만 돌려 찍으세요. 옆으로 걸으며 찍으면 가까운 물건이 어긋나요.
- 이웃한 사진끼리 25% 넘게 겹치게 찍으세요.
- `crop=True`면 빈 곳이 없는 가장 큰 네모로 잘라요.

## 안 되는 것

- 하늘, 흰 벽처럼 무늬가 없는 그림은 맞출 것이 없어요.
- 가까운 입체를 다른 자리에서 찍으면 변환 하나로 맞지 않아서 어긋난 곳이 남아요.
- 한 바퀴 도는 파노라마는 안 돼요. 평면에 펴는 방식이라 넓을수록 가장자리가 늘어나고, 너무 넓으면 `ImageError`를 내요.

API: [두 그림 맞추기](../api/features.md)
