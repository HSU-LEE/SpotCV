# 코드와 마커

QR 코드와 바코드를 읽고, ArUco 마커의 번호와 자리를 찾아요.

![QR과 마커를 찾은 모습](../images/codes_markers.jpg)

## QR과 바코드 읽기

```python
import spotcv
from spotcv import datasets

for d in spotcv.detect(datasets.load("codes").image, "code"):
    print(d.label, d.data["text"], d.center)
```

`data["text"]`는 담긴 글이고, `label`은 코드의 종류예요. 끝까지 읽어서 검산이 맞은 것만 돌려줘요.

| `label` | 코드 |
|---|---|
| `"qr"` | QR 코드 |
| `"ean13"`, `"ean8"`, `"upca"` | 상품 바코드 EAN-13, EAN-8, UPC-A |

`polygon`은 **코드 자신의** 왼쪽 위부터 시계 방향이고, `angle`은 코드 윗변의 방향이에요.

자리는 보이는데 글을 읽지 못한 QR은 보통 결과에서 빼요. `undecoded=True`면 그것도 줘요. 이때 `data["text"]`는 `None`이에요. 카메라를 더 가까이 가져가야 하는지 알고 싶을 때 쓰세요.

```python
detector = spotcv.CodeDetector(undecoded=True)
print(detector.detect(datasets.load("codes").image))
```

## QR 만들기

```python
from spotcv.detectors import make_qr

qr = make_qr("https://example.com", 300)            # 글, 한 변의 px
spotcv.write("qr.png", qr)
```

그림에는 읽는 데 필요한 흰 여백이 들어 있어요. 인쇄할 때 자르지 마세요.

## 마커 찾기

ArUco와 AprilTag 마커는 번호가 담긴 흑백 무늬예요. 기준점, 물건의 이름표, 자리를 재는 자로 써요. 글을 담을 수 없는 대신 칸이 커서 QR보다 멀리서도 읽혀요.

```python
image = datasets.load("markers").image
for d in spotcv.detect(image, "marker"):
    print(d.data["id"], d.center, d.angle)
```

기본은 `4x4_50`(번호 0~49)이에요. 다른 사전으로 인쇄했으면 `dictionary`를 맞춰 주세요. `"5x5_100"`, `"6x6_250"`, `"aruco_original"`, `"apriltag_36h11"` 등이 있어요. 사전이 다르면 찾지 못해요. 무엇인지 모르면 흔한 것을 모두 보는 `"auto"`를 쓰세요. 그만큼 느려요.

```python
detector = spotcv.MarkerDetector(dictionary="4x4_50")
wanted = [d for d in detector.detect(image) if d.data["id"] in (0, 7)]
```

`polygon`의 첫 점은 화면의 왼쪽 위가 아니라 **마커의** 왼쪽 위예요. 마커가 돌아가도 같은 점이에요.

## 마커 만들기

```python
from spotcv.detectors import make_marker

spotcv.write("marker_7.png", make_marker(7, "4x4_50", 400))     # 번호, 사전, 한 변의 px
```

인쇄할 때 지킬 것이 있어요.

- 그림에 들어 있는 흰 여백을 자르지 마세요.
- 광택 없는 종이에 뽑고, 평평한 곳에 붙이세요.
- 크기를 재는 데 쓸 거면 인쇄한 다음 **검은 테두리의 바깥 한 변을 자로 직접** 재세요. 프린터가 크기를 바꾸기도 해요.

## 마커로 길이 재기

책상에 붙인 마커 하나의 크기를 알면 그 책상 위의 거리를 잴 수 있어요.

```python
marker = spotcv.detect(image, "marker").best()
if marker:
    table = spotcv.PlaneMap.from_marker(marker, size=50)        # 한 변 50mm
    print(table.distance((100, 100), (300, 100)), "mm")
```

마커에서 멀수록 부정확해요. 넓은 곳에는 점을 여러 개 재는 방법이 나아요. [카메라와 좌표](geometry.md)를 보세요.

## 마커의 3차원 자리

보정한 카메라와 마커 한 변의 길이를 주면 마커가 카메라에서 어디에 있는지도 알 수 있어요. 단위는 `size`에 준 그대로예요.

```python
camera = spotcv.Camera.from_fov((960, 720), 60)                 # 정확히 재려면 calibrate()로 보정하세요
detector = spotcv.MarkerDetector("4x4_50", size=50, camera=camera)
for d in detector.detect(image):
    print(d.data["id"], d.data["position"], d.data["distance"])
```

| 값 | 뜻 |
|---|---|
| `data["position"]` | 마커 한가운데 `[x, y, z]`. x는 오른쪽, y는 아래, z는 앞 |
| `data["rotation"]` | 회전 벡터(라디안). `cv2.Rodrigues`에 그대로 넣어요 |
| `data["distance"]` | 카메라에서 마커까지의 거리 |

`size`와 `camera`는 함께 줘야 해요. 마커가 작거나 정면에 가까우면 방향은 덜 정확해요.

## 안 되는 것

- 너무 작게 나온 코드는 읽지 못해요. 가장 작은 칸이 적어도 2px는 되어야 해요.
- 종이가 많이 휘었거나 QR의 모서리 무늬가 가려진 코드는 못 읽을 수 있어요.
- 마커는 테두리가 가려지면 찾지 못해요. 가려질 수 있는 곳에는 여러 개를 붙이세요.
- 위 표에 없는 바코드(Code 128, Code 39 등)와 DataMatrix, Aztec은 읽지 않아요.

API: [등록 없이 찾기](../api/detectors.md)
