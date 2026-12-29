# 색, 도형, 선

등록하지 않아도 바로 찾을 수 있는 것들이에요.

![색과 도형을 찾은 모습](../images/shapes_colors.jpg)

## 색

```python
import spotcv
from spotcv import datasets

balls = datasets.load("colors").image
found = spotcv.detect(balls, "color")                           # 뚜렷한 색 전부
print(found.counts())
found = spotcv.detect(balls, "color", colors=["빨강", "blue"])  # 한국어도 영어도 돼요
for d in found:
    print(d.label, d.center, d.data["bgr"])                     # 이름은 언제나 영어: red, blue
```

쓸 수 있는 이름은 아래와 같아요.

| 이름 | 한국어로는 |
|---|---|
| `red` `orange` `yellow` `green` `cyan` | 빨강, 주황, 노랑, 초록, 청록(하늘색) |
| `blue` `purple` `pink` `brown` | 파랑, 보라, 분홍, 갈색 |
| `white` `gray` `black` | 흰색, 회색, 검정. **적었을 때만** 찾아요. 거의 모든 사진의 배경이거든요 |

이름으로 말하기 어려운 색은 사진에서 배워요. 물건이 상자 가운데에 오게 해 주세요.

```python
from spotcv import ColorDetector

ball = datasets.load("colors").truth[0]
mine = ColorDetector.from_sample(balls, ball.box, "내 공")
print(mine.detect(balls))
brand = ColorDetector({"주황 공": (18, 112, 229)})              # BGR 색을 직접 줘도 돼요
print(brand.detect(balls))
```

`angle`은 긴 쪽의 방향이고, 둥글거나 네모반듯하면 `None`이에요. `data["fill"]`은 둘레 안에서 실제로 그 색인 비율이에요. 고리처럼 속이 빈 것은 낮게 나와요.

## 도형

삼각형, 정사각형, 직사각형, 오각형, 육각형, 원, 타원, 꼭짓점 다섯 개인 별을 찾아요. 색은 몰라도 돼요.

```python
paper = datasets.load("shapes").image
for d in spotcv.detect(paper, "shape"):
    print(d.label, d.center, d.data)

round_ones = spotcv.detect(paper, "shape", shapes=["원", "타원"])
big = spotcv.ShapeDetector(min_area=15000).detect(paper)        # 넓이(px²)로 작은 것 버리기
```

| `label` | `polygon` | `angle` | `data`에 더 있는 것 |
|---|---|---|---|
| `triangle` `pentagon` `hexagon` `star` | 꼭짓점 | 한 번 겹치는 각으로 나눈 나머지 | |
| `square` | 꼭짓점 | 0~90도 | `width`, `height` |
| `rectangle` | 꼭짓점 | 긴 쪽의 방향, 0~180도 | `width`, `height` |
| `circle` | 둘레 점 | `None` | `radius` |
| `ellipse` | 둘레 점 | 긴 쪽의 방향, 0~180도 | `axes` [긴 지름, 짧은 지름] |

모두 `sides`(변의 수, 둥글면 0)와 `bgr`(안쪽 색)이 있어요. 좌표와 길이는 px보다 촘촘해요.

색과 도형을 함께 알고 싶으면 겹쳐 보면 돼요.

```python
colors, shapes = spotcv.detect(paper, "color"), spotcv.detect(paper, "shape")
for s in shapes:
    c = max(colors, key=s.iou, default=None)
    if c and s.iou(c) > 0.5:
        print(c.label, s.label)                                 # red circle 등
```

## 곧은 선

![선을 찾은 모습](../images/line_detection.jpg)

```python
from spotcv import LineDetector

page = datasets.load("document").image
for d in LineDetector(min_length=300).detect(page):
    print(d.data["start"], d.data["end"], d.angle, d.data["length"])
```

| 옵션 | 뜻 |
|---|---|
| `min_length=40` | 이보다 짧은 선은 버려요(px) |
| `max_gap=8` | 한 직선 위에서 이만큼까지 끊긴 것은 이어요 |
| `max_thickness=8` | 두 가장자리가 이보다 가까우면 그어 놓은 선 하나로 봐요. 0이면 따로 돌려줘요 |

`angle`은 가로선이 0이고 반시계 방향으로 180도 미만이에요. `data["thickness"]`는 그어 놓은 선의 굵기이고, 물건의 가장자리면 0이에요.

## 안 되는 것

- **색**: 색깔 있는 조명 아래에서는 다른 이름이 될 수 있어요. 먼저 [`white_balance`](enhance-quality.md)를 써 보거나, 그 조명에서 `from_sample()`로 배우세요. 같은 색이 붙어 있으면 한 덩어리로 나와요.
- **도형**: 가려지거나 화면 끝에서 잘린 도형은 답하지 않아요. 비스듬히 보면 원은 타원으로, 정사각형은 다른 사각형으로 보여요. 정면이 아니면 먼저 [펴 주세요](geometry.md).
- **선**: 밝기가 같고 색만 다른 경계는 찾지 못해요. 굽은 선은 짧은 토막으로 나올 수 있어요.

API: [등록 없이 찾기](../api/detectors.md)
