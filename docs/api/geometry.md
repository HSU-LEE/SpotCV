# 카메라와 좌표

<!-- docs/build_api.py가 만든 파일이에요. 직접 고치지 말고 docstring을 고치세요. -->

## `spotcv.geometry`

카메라 보정, 화면과 실제 좌표 바꾸기, 문서 펴기.

camera = Camera.calibrate(pictures, board=(9, 6), square=25)       # 체스판 사진 3장 이상
straight = camera.undistort(image)                                 # 휜 직선이 펴져요.

table = PlaneMap.from_points(pixels, world)                        # 바닥이나 책상 위의 점 4개 이상
x, y = table.to_world(detection)                                   # 화면에서 찾은 것의 실제 자리

page = scan("receipt.jpg")                                         # 문서를 찾아 반듯하고 하얗게

### `Camera`

```python
Camera(matrix, distortion=None, size=None)
```

카메라의 초점 거리와 렌즈 왜곡.

```python
camera = Camera.calibrate(["a.jpg", "b.jpg", "c.jpg", ...], board=(9, 6), square=25)
camera.save("camera.json")
```

matrix      3x3 [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], 단위 px
distortion  OpenCV 순서의 왜곡 계수 (k1, k2, p1, p2, k3, ...)
size        보정한 그림의 (너비, 높이). 모르면 None
error       보정할 때 남은 오차(rms px). 보통 0.5보다 작으면 좋아요. 보정한 것이 아니면 None
skipped     체스판을 못 찾아서 뺀 사진의 순서(0부터)

- **`.calibrate(images, board=(9, 6), square=25.0) -> "Camera"`**

  체스판을 여러 각도로 찍은 사진으로 카메라를 보정해요.

  ```python
  camera = Camera.calibrate(sorted(Path("board").glob("*.jpg")), board=(9, 6), square=25)
  ```

  board는 **안쪽 모서리**의 수(칸 수에서 1을 뺀 값), square는 한 칸의 길이예요. 이 길이의 단위가 project()의 단위가 돼요.
  판을 못 찾은 사진은 경고하고 빼요. 10장 안팎을, 판을 서로 다른 쪽으로 30도쯤 기울이고 화면 구석까지 채워 찍으면 좋아요.

- **`.from_fov(size, horizontal_deg) -> "Camera"`**

  제품 설명에 적힌 가로 화각으로 어림한 카메라. 왜곡은 없다고 봐요.

  camera = Camera.from_fov((1280, 720), 70)

- **`.undistort(image) -> np.ndarray`**

  렌즈 때문에 휜 그림을 펴요. 초점 거리와 크기는 그대로예요.

  ```python
  straight = camera.undistort(image)
  ```

  보정한 크기와 다른 그림은 가로세로 비율이 같을 때만 받아요.

- **`.undistort_points(points) -> np.ndarray`**

  휜 그림의 점이 undistort()한 그림에서는 어디인지. 점 하나를 주면 하나를 돌려줘요.

  ```python
  camera.undistort_points([(12, 30), (600, 400)])
  ```

  렌즈 모델로는 나올 수 없는, 화면에서 한참 벗어난 점은 nan이에요. 점은 보정한 크기(size)의 px로 주세요.

- **`.project(points3d, rvec=(0, 0, 0), tvec=(0, 0, 0)) -> np.ndarray`**

  3차원 점이 화면 어디에 보이는지(px). 카메라 뒤에 있는 점은 nan이에요.

  ```python
  camera.project([(0, 0, 0), (25, 0, 0)], rvec, tvec)
  ```

  rvec(회전 벡터)와 tvec은 물건 좌표를 카메라 좌표(x 오른쪽, y 아래, z 앞)로 옮겨요. 안 주면 이미 카메라 좌표로 봐요.

- **`.ray(points) -> np.ndarray`**

  화면의 점이 바라보는 방향. 카메라 좌표(x 오른쪽, y 아래, z 앞)의 길이 1인 화살표예요. 렌즈 모델 밖의 점은 nan이에요.

  camera.ray((640, 360))      # 화면 한가운데면 거의 (0, 0, 1)

- **`.save(path) -> Path`**

  JSON으로 저장해요. `camera.save("camera.json")`

- **`.load(path) -> "Camera"`**

  저장한 카메라를 읽어요. `camera = Camera.load("camera.json")`

### `PlaneMap`

```python
PlaneMap(matrix, reference=(0, 0))
```

평평한 면(책상, 바닥, 벽) 위에서 화면의 px와 실제 좌표를 서로 바꿔요.

```python
table = PlaneMap.from_points([(102, 80), (560, 95), (610, 400), (60, 390)], [(0, 0), (600, 0), (600, 400), (0, 400)])
x, y = table.to_world((320, 240))
table.distance((100, 100), (300, 100))      # 실제 거리
```

실제 좌표의 단위는 준 그대로예요(mm를 주면 mm). 카메라나 면이 움직이면 다시 만들어야 해요.
면에서 떠 있는 높은 물건의 윗부분은 어긋나고, 렌즈가 많이 휘면 먼저 Camera.undistort()로 펴는 것이 좋아요.

matrix      px를 실제 좌표로 옮기는 3x3
error       쓴 점들이 어긋난 정도(rms, 실제 단위). 점이 4개면 늘 0이라서 뜻이 없어요.
skipped     다른 점들과 맞지 않아서 뺀 점의 순서(0부터)

보통은 from_points()나 from_marker()로 만들어요. reference는 확실히 면 위에 있는 화면의 점이에요.

- **`.from_points(pixels, world) -> "PlaneMap"`**

  화면의 점과 그 점의 실제 좌표로 만들어요. 순서만 서로 맞으면 돼요.

  ```python
  table = PlaneMap.from_points(pixels, world)     # 둘 다 (N, 2), N은 4 이상
  ```

  6개 이상이면 잘못 찍은 점을 골라내요. 점을 넓게 퍼뜨릴수록 정확해요.

- **`.from_marker(detection, size) -> "PlaneMap"`**

  면에 붙인 정사각형 마커 하나로 만들어요. size는 마커 한 변의 실제 길이예요.

  ```python
  table = PlaneMap.from_marker(spotcv.detect(image, "marker")[0], size=50)
  ```

  마커의 첫 꼭짓점이 (0, 0), 둘째 꼭짓점 쪽이 x, 넷째 꼭짓점 쪽이 y예요. 마커에서 멀수록 부정확해요.

- **`.to_world(points) -> np.ndarray`**

  화면의 점을 실제 좌표로. Detection을 주면 그 한가운데예요. 지평선 너머는 nan이에요.

  table.to_world((320, 240))              # (2,)
  table.to_world(detections)              # (N, 2)

- **`.to_pixels(points) -> np.ndarray`**

  실제 좌표를 화면의 점으로. 카메라 뒤쪽은 nan이에요. `table.to_pixels([(0, 0), (100, 0)])`

- **`.distance(p, q)`**

  화면의 두 점(또는 Detection) 사이의 실제 거리. 점을 여러 개씩 주면 짝마다 재요.

  table.distance((100, 100), (300, 100))

- **`.visible_area(image) -> tuple[float, float, float, float]`**

  그림에 보이는 면의 실제 범위 (x0, y0, x1, y1). 지평선에 가까워 아주 작게 보이는 먼 곳은 빼요.

  x0, y0, x1, y1 = table.visible_area(image)

- **`.top_view(image, scale=None, area=None) -> np.ndarray`**

  면을 바로 위에서 내려다본 그림.

  ```python
  flat = table.top_view(image, scale=2, area=(0, 0, 600, 400))        # 1mm가 2px인 1200x800 그림
  ```

  scale   실제 길이 1이 몇 px인지. 안 주면 원래 그림과 비슷한 크기로 보이게 해요.
  area    실제 범위 (x0, y0, x1, y1). 안 주면 visible_area()예요.
  그림의 (u, v)는 실제 (x0 + u/scale, y0 + v/scale)이에요. 실제 좌표의 y가 화면 위쪽이면
  글자가 뒤집히지 않도록 y1이 맨 위로 가요: (x0 + u/scale, y1 - v/scale).

- **`.save(path) -> Path`**

  JSON으로 저장해요. `table.save("table.json")`

- **`.load(path) -> "PlaneMap"`**

  저장한 것을 읽어요. `table = PlaneMap.load("table.json")`

### `order_corners`

```python
order_corners(points) -> np.ndarray
```

네 점을 화면에서 왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래 순서로 놓아요. (4, 2) float64

order_corners([(300, 20), (10, 15), (5, 200), (310, 190)])

### `rectify`

```python
rectify(image, corners, size=None) -> np.ndarray
```

그림 속의 비스듬한 사각형을 정면에서 본 것처럼 펴요.

```python
sign = rectify(image, [(102, 80), (560, 95), (610, 400), (60, 390)])
```

corners는 네 꼭짓점(순서는 상관없어요)이나 Detection이에요. size는 결과의 (너비, 높이)이고,
안 주면 원근에서 진짜 가로세로 비율을 짐작해요. 잘라 낸 사진이면 이 짐작이 빗나갈 수 있어요.

### `find_document`

```python
find_document(image) -> Detection | None
```

그림에서 문서(종이, 영수증, 카드처럼 밝고 네모난 것) 하나를 찾아요. 없으면 None이에요.

```python
page = find_document(image)
if page: flat = rectify(image, page)
```

네 변이 모두 보여야 하고(귀퉁이는 조금 가려져도 돼요), 여럿이면 크고 하얀 것을 골라요. polygon은 문서가 45도 넘게
돌아가지 않았다고 보고 왼쪽 위부터 시계 방향, angle은 윗변의 방향, data["aspect"]는 짐작한 너비/높이예요.

### `scan`

```python
scan(image, size=None) -> np.ndarray
```

문서를 찾아서 반듯하게 펴고, 그늘을 없애 종이를 하얗게 해요. 복사기로 읽은 것 같은 그림이고, 넓게 색칠한 면도 제 색으로 남아요.

```python
spotcv.write("page.png", scan("photo.jpg"))
```

문서를 못 찾으면 ImageError예요. 그때는 네 귀퉁이를 직접 정해서 rectify()를 쓰세요. size는 rectify()와 같아요.
