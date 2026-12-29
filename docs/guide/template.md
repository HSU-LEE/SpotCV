# 본 그림 찾기

작은 그림(본 그림, template)이 큰 그림의 어디에 있는지 찾아요. 화면 갈무리의 단추와 아이콘, 인쇄물의 로고, 기판의 부품처럼 **정면에서 본 납작한 것**에 맞아요.

```python
import spotcv
from spotcv import TemplateDetector, datasets

desk = datasets.load("desk")
mug = next(t for t in desk.truth if t.label == "mug")
spotcv.write("mug.png", mug.crop(desk.image))           # 찾을 그림

for d in TemplateDetector("mug.png", label="머그").detect(desk.image):
    print(d.label, d.score, d.center, d.data["scale"])
```

## Recognizer와 무엇이 다른가요

| | `TemplateDetector` | [`Recognizer`](recognize.md) |
|---|---|---|
| 알맞은 것 | 화면 갈무리, 스캔, 고정된 카메라 | 카메라로 찍은 물건 |
| 비스듬히 본 것, 가려진 것 | 못 찾아요 | 찾아요 |
| 작고 무늬가 적은 아이콘 | 찾아요 | 어려워요 |
| 크기와 각도 | 범위를 정해 줘요 | 알아서 찾아요 |

## 크기와 각도

`scales`는 찾을 배율의 (최소, 최대), `angles`는 찾을 각도의 (최소, 최대)예요. 넓힐수록 느려지고, 엉뚱한 곳이 맞을 가능성도 커져요. 필요한 만큼만 넓히세요.

```python
exact = TemplateDetector("mug.png", scales=(1, 1))              # 크기가 똑같은 화면 갈무리
turned = TemplateDetector("mug.png", scales=(0.8, 1.2), angles=(-30, 30))
print(exact.detect(desk.image), turned.detect(desk.image))
```

기본은 `scales=(0.5, 2.0)`, `angles=(0, 0)`이라 돌아간 것은 찾지 않아요. 어느 방향이든 찾으려면 `angles=(0, 360)`을 주세요.

## 점수 기준과 마스크

- `threshold=0.7`: 닮은 정도(색까지 본 정규화 상관)의 기준이에요. 엉뚱한 것이 나오면 올리고, 놓치면 조금 내리세요.
- 투명한 곳이 있는 PNG(BGRA)를 주면 투명한 곳은 보지 않아요. 둥근 아이콘에 좋아요.
- `mask`에 본 그림과 같은 크기의 배열을 줘도 돼요. 0이 아닌 곳만 봐요.

```python
import cv2
import numpy as np

icon = spotcv.read("mug.png")
h, w = icon.shape[:2]
round_mask = np.zeros((h, w), np.uint8)
cv2.ellipse(round_mask, (w // 2, h // 2), (w // 2, h // 2), 0, 0, 360, 255, -1)
found = TemplateDetector(icon, label="머그", scales=(1, 1), mask=round_mask).detect(desk.image)
```

밝기와 대비가 달라도 괜찮고, 같은 것이 여러 개면 모두 찾아요.

## 안 되는 것

- 비스듬히 찍힌 것, 절반쯤 가려진 것은 못 찾아요. `Recognizer`를 쓰세요.
- 본 그림이 민무늬이거나 줄무늬뿐이면 어디에나 맞아서 쓸 수 없어요.
- 본 그림의 짧은 변이 8px보다 작아도 쓸 수 없어요. 이런 때는 만들 때 바로 `LearnError`로 이유를 알려 줘요.

API: [등록 없이 찾기](../api/detectors.md)
