# 카메라와 좌표

화면의 px를 실제 길이로 바꾸고, 비스듬한 문서를 펴고, 렌즈 왜곡을 없애요.

## 문서 펴기

![문서를 편 모습](../images/document_scan.jpg)

```python
import spotcv
from spotcv import datasets

photo = datasets.load("document").image
spotcv.write("page.png", spotcv.scan(photo))        # 찾기, 펴기, 그늘 없애기를 한 번에
```

단계를 나눠서 할 수도 있어요.

```python
page = spotcv.find_document(photo)                  # Detection 하나. 없으면 None
if page:
    flat = spotcv.rectify(photo, page)              # 색은 그대로, 반듯하게만
    a4 = spotcv.rectify(photo, page, size=(1050, 1485))         # 결과 크기를 정할 때
```

- 종이의 네 변이 모두 보이고, 배경보다 밝아야 해요. 귀퉁이는 조금 가려져도 돼요.
- 못 찾으면 `scan()`은 `ImageError`를 내요. 네 귀퉁이를 직접 적어 `rectify(photo, [(x, y), ...])`를 쓰세요. 순서는 상관없어요. 간판이나 화면을 펼 때도 이렇게 해요.

## px를 mm로: PlaneMap

![위에서 내려다본 모습](../images/top_view.jpg)

책상이나 바닥처럼 **평평한 면 위에서** 화면과 실제 좌표를 바꿔요. 면 위의 점 4개 이상의 실제 좌표를 자로 재어 알려 주세요.

```python
from spotcv import PlaneMap

pixels = [(341, 66), (742, 78), (765, 677), (182, 614)]         # 화면에서 본 종이의 네 귀퉁이
world = [(0, 0), (210, 0), (210, 297), (0, 297)]                # 그 점들의 실제 자리(mm)
table = PlaneMap.from_points(pixels, world)

print(table.to_world((480, 360)))                   # 화면의 점이 실제로 어디인지
print(table.to_pixels((105, 148)))                  # 거꾸로
print(table.distance((341, 66), (742, 78)))         # 두 점 사이의 실제 거리
print(table.to_world(spotcv.find_document(photo)))  # Detection을 주면 그 한가운데
```

바로 위에서 내려다본 그림도 만들 수 있어요. 이 그림에서는 어디서나 1mm가 같은 px예요.

```python
top = table.top_view(photo, scale=3, area=(0, 0, 210, 297))     # 1mm가 3px
table.save("table.json")
table = PlaneMap.load("table.json")
```

- 점은 화면에 **넓게 퍼뜨릴수록** 정확해요. 6개 이상이면 잘못 잰 점을 골라내고 `table.skipped`에 알려 줘요.
- `table.error`는 점들이 어긋난 정도예요. 점이 4개뿐이면 언제나 0이라서 뜻이 없어요.
- 자 대신 크기를 아는 마커 하나로도 만들 수 있어요. [코드와 마커](codes-markers.md)를 보세요.
- 카메라나 면이 움직이면 다시 만들어야 해요.

## 렌즈 보정: Camera

넓은 화각의 카메라는 직선이 휘어 보여요. 체스판을 찍어 보정하면 펼 수 있어요.

1. 체스판을 인쇄해서 딱딱하고 평평한 판에 붙여요.
2. 10장 안팎을 찍어요. 판을 서로 다른 쪽으로 30도쯤 기울이고, 화면 구석까지 채우세요. 3장이 최소예요.
3. `board`에는 칸 수가 아니라 **안쪽 모서리의 수**를 적어요. 10x7칸이면 `(9, 6)`이에요.

```python skip
from pathlib import Path
from spotcv import Camera

camera = Camera.calibrate(sorted(Path("board").glob("*.jpg")), board=(9, 6), square=25)     # 한 칸 25mm
print(camera.error)                                 # 보통 0.5px보다 작으면 좋아요
camera.save("camera.json")
```

보정한 카메라로 할 수 있는 일이에요. 보정하지 않았으면 제품 설명에 적힌 가로 화각으로 어림할 수 있어요. 이때 왜곡은 없다고 봐요.

```python
from spotcv import Camera

camera = Camera.from_fov((960, 720), 60)            # (너비, 높이), 가로 화각(도)
straight = camera.undistort(photo)                  # 휜 직선 펴기
print(camera.undistort_points([(12, 30), (600, 400)]))
print(camera.project([(0, 0, 500), (100, 0, 500)])) # 카메라 앞 500mm의 점이 화면 어디에 보이는지
print(camera.ray((480, 360)))                       # 화면의 점이 바라보는 방향
```

렌즈가 많이 휘면 `undistort()`로 편 그림에서 `PlaneMap`을 만들고, 찾기도 편 그림에서 하세요.

## 안 되는 것

- `PlaneMap`은 면 위의 점만 맞아요. **높은 물건의 윗부분은 어긋나요.** 바닥에 닿은 점을 쓰세요.
- 사진 한 장으로 거리나 깊이를 알 수는 없어요. 크기를 아는 마커가 있을 때만 돼요.
- 휘거나 구겨진 종이는 펴지 못해요. 네모난 평면이라고 봐요.
- `rectify()`가 짐작하는 가로세로 비율은 잘라 낸 사진이면 빗나갈 수 있어요. 비율을 알면 `size`를 주세요.

API: [카메라와 좌표](../api/geometry.md)
