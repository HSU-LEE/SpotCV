# 등록 없이 찾기

<!-- docs/build_api.py가 만든 파일이에요. 직접 고치지 말고 docstring을 고치세요. -->

## `spotcv.detectors`

등록 없이 쓰는 인식기들. 모두 detect(image)로 찾아요.

### `ColorDetector`

```python
ColorDetector(colors=None, min_area=None)
```

이름 있는 색이나 배운 색의 덩어리를 찾아요.

colors    None(무채색을 뺀 아홉 색), 이름 하나, 이름 목록, 또는 {이름: BGR 색이나 표본 그림}.
          영어 이름은 COLORS에 있고 "빨강" 같은 한국어도 돼요.
          white·gray·black은 거의 모든 사진의 배경이라, 이름을 적었을 때만 찾아요.
min_area  이보다 작은 덩어리는 버려요(px²). None이면 그림 넓이의 0.05%

결과: label은 영어 이름(배운 색은 준 이름), score는 색이 얼마나 뚜렷한지, polygon은 바깥 둘레,
angle은 긴 쪽의 방향(반시계 0~180도, 둥글거나 네모반듯하면 None),
data는 bgr(가운데 색)과 fill(둘레 안에서 실제로 그 색인 비율).

어둡거나 넘치게 찍힌 사진도 되지만, 색값이 똑같아지는 것은 구별하지 못해요: 흰 것이나 밝은 것이 하나도 없는
어두운 사진의 주황과 갈색, 명암까지 사라지게 넘친 주황과 노랑, 1.3배 넘게 밝게 찍힌 갈색과 주황.

- **`.from_sample(image, box, label, min_area=None) -> "ColorDetector"`**

  사진의 상자 (x, y, w, h) 안에 있는 물건의 색을 배워요. 물건이 상자 가운데에 오게 해 주세요.

### `ShapeDetector`

```python
ShapeDetector(shapes=None, min_area=None)
```

삼각형, 정사각형, 직사각형, 오각형, 육각형, 원, 타원, 별(꼭짓점 다섯)을 찾아요.

shapes    None(전부), 이름 하나, 또는 이름 목록. "원", "사각형" 같은 한국어도 돼요.
min_area  이보다 작은 도형은 버려요(px²). None이면 그림 넓이의 0.05%

결과: polygon은 다각형이면 꼭짓점, 원과 타원이면 둘레 점. score는 둘레가 얼마나 또렷하고 잘 맞는지.
angle은 직사각형과 타원은 긴 쪽의 방향(0~180도), 다른 다각형은 변의 방향을 한 번 겹치는 각(정사각형 90도,
오각형 72도 등)으로 나눈 나머지, 원은 None. 모두 반시계 방향이에요.
data는 sides(변의 수, 둥글면 0), bgr(안쪽 색), 원의 radius, 타원의 axes [긴 지름, 짧은 지름], 사각형의 width와 height.
화면 가장자리에 잘린 도형과 가려진 도형은 답하지 않아요.

### `LineDetector`

```python
LineDetector(min_length: float = 40.0, max_gap: float = 8.0, max_thickness: float = 8.0)
```

곧은 선과 물건의 곧은 가장자리를 찾아요.

```python
for d in LineDetector(min_length=80).detect(image):
    print(d.data["start"], d.data["end"], d.angle)
```

min_length      이보다 짧은 선은 버려요(px).
max_gap         한 직선 위에서 이만큼까지 끊긴 것은 이어요(px).
max_thickness   두 가장자리가 이보다 가까우면 그어 놓은 선 하나로 봐요(px). 0이면 가장자리를 따로 돌려줘요.
결과: angle은 0 이상 180 미만(반시계 방향, 가로선이 0). data의 start, end는 양 끝, length는 길이,
thickness는 그어 놓은 선의 굵기(가장자리면 0). polygon은 선을 감싼 가느다란 네모예요.
밝기가 같고 색만 다른 경계는 찾지 못해요.

### `CodeDetector`

```python
CodeDetector(undecoded: bool = False)
```

QR 코드와 바코드(EAN-13, EAN-8, UPC-A)를 읽어요.

```python
for d in CodeDetector().detect("상자.jpg"):
    print(d.label, d.data["text"])      # qr https://..., ean13 8801234567893
```

label은 "qr", "ean13", "ean8", "upca"예요. polygon은 코드 자신의 왼쪽 위부터 시계 방향이고(QR은 여백 제외),
angle은 코드 윗변의 방향(반시계 방향 도)이에요. 끝까지 읽어서 검산이 맞은 것만 돌려줘요.
한 칸이 2px보다 작거나, 종이가 많이 휘었거나, QR의 모서리 무늬가 가려진 코드는 못 읽을 수 있어요.

undecoded=True: 자리는 찾았지만 못 읽은 QR도 돌려줘요. data["text"]가 None이고 score가 0.5 이하예요.

### `MarkerDetector`

```python
MarkerDetector(dictionary: str = 4x4_50, size: float | None = None, camera=None)
```

ArUco와 AprilTag 마커를 찾아요.

```python
MarkerDetector("apriltag_36h11").detect(image)
MarkerDetector(size=0.05, camera=(fx, fy, cx, cy)).detect(image)[0].data["position"]    # 미터
```

dictionary: "4x4_50", "5x5_100", "6x6_250", "aruco_original", "apriltag_36h11" 등이나 "auto"(흔한 것을 모두 봐요. 그만큼 느려요).
size: 검은 정사각형 한 변의 실제 길이. 거리는 이것과 같은 단위로 나와요.
camera: 3x3 행렬, (fx, fy, cx, cy), 또는 matrix와 distortion을 가진 것. 픽셀 단위예요.

label은 번호, polygon은 마커 자신의 왼쪽 위부터 시계 방향, angle은 윗변의 방향(반시계 방향 도)이에요.
data에는 id, dictionary가 있고, size와 camera를 주면 카메라에서 본 자리도 들어가요.
  position  마커 한가운데 [x, y, z]. x는 오른쪽, y는 아래, z는 앞이에요.
  rotation  회전 벡터 [rx, ry, rz](라디안). cv2.Rodrigues에 그대로 넣어요. 마커의 x는 오른쪽, y는 위, z는 앞면 바깥이에요.
  distance  카메라에서 마커 한가운데까지의 거리
마커가 작거나 정면에 가까우면 방향은 덜 정확해요. 자리와 거리는 괜찮아요.

### `MotionDetector`

```python
MotionDetector(background=None, min_area: float = 0.0005, fade: int = 300)
```

배경과 달라진 곳. label은 "motion", polygon은 실제 윤곽, data["share"]는 화면에서 차지하는 넓이의 비율이에요.

note에는 마지막 화면을 견줄 수 없었던 이유가 있어요(없으면 빈 글자).

background: 아무것도 없을 때의 사진. 없으면 영상을 보며 배워요(첫 화면은 언제나 빈 목록).
min_area: 화면 넓이의 이 비율보다 작은 것은 버려요. 0.0005는 640x480에서 12x12px쯤이에요.
fade: 배경을 배울 때, 멈춘 것이 이만큼의 화면이 지나면 배경이 돼요. background가 있으면 쓰지 않아요.

- **`.reset()`**

  배운 배경을 잊어요. 준 배경 사진은 그대로예요.

### `TemplateDetector`

```python
TemplateDetector(template, label: str = template, scales=(0.5, 2.0), angles=(0, 0), threshold: float = 0.7, mask=None)
```

본 그림과 같은 곳을 찾아요. 밝기와 대비가 달라도 되고, 여러 개도 찾아요.

template: 찾을 그림. 투명한 곳이 있는 그림(BGRA, PNG)이면 투명한 곳은 보지 않아요.
scales: 찾을 배율의 (최소, 최대). angles: 찾을 각도의 (최소, 최대), 반시계 방향 도(度).
threshold: 닮은 정도(색까지 본 정규화 상관, 0~1)의 기준. mask: 볼 곳만 0이 아닌, 본 그림과 크기가 같은 배열.
결과의 score는 닮은 정도, angle은 본 그림이 돌아간 각도, data["scale"]은 배율이에요.

```python
for d in TemplateDetector("단추.png").detect("화면.png"): print(d.center, d.data["scale"])
TemplateDetector("로고.png", scales=(0.8, 1.2), angles=(0, 360))
```

### `make_qr`

```python
make_qr(text: str, side: int = 400) -> np.ndarray
```

QR 코드 그림을 만들어요. side x side 회색조이고, 읽는 데 필요한 흰 여백 4칸이 들어 있어요.

spotcv.write("qr.png", make_qr("https://example.com"))

### `make_marker`

```python
make_marker(id: int, dictionary: str = 4x4_50, side: int = 400) -> np.ndarray
```

마커 그림을 만들어요. side x side 회색조이고, 찾는 데 필요한 흰 여백 한 칸이 들어 있어요.

MarkerDetector의 size에는 여백을 뺀 검은 정사각형의 길이를 재서 넣으세요.
