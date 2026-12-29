# 기본: 결과, 그림, 인식기 묶기

<!-- docs/build_api.py가 만든 파일이에요. 직접 고치지 말고 docstring을 고치세요. -->

## `spotcv.types`

모든 인식기가 돌려주는 결과 하나, Detection.

### `Detection`

```python
Detection(label: str, score: float, polygon: np.ndarray, kind: str = , angle: float | None = None, data: dict = <factory>, id: int | None = None) -> None
```

찾은 것 하나. 좌표는 모두 준 그림의 px이고, 왼쪽 위 픽셀 한가운데가 (0, 0)이에요.

- **`.from_box(label, score, box, **more) -> "Detection"`**

  box: (x, y, w, h)

- **`.center`** 넓이의 한가운데. 넓이가 없으면 점들의 평균
- **`.box`** 반듯한 상자 (x, y, w, h). 화면 밖으로 나갈 수 있어요.
- **`.corners`** 가장 작은 기울어진 상자의 네 꼭짓점 (4, 2)
- **`.size`** 기울어진 상자의 (긴 변, 짧은 변)
- **`.area`** 
- **`.iou(other: "Detection") -> float`**

  두 반듯한 상자가 겹치는 정도, 0~1

- **`.mask(shape) -> np.ndarray`**

  그림 크기의 bool 배열. 물건 안쪽이 True. shape에는 image.shape를 그대로 줘도 돼요.

- **`.crop(image, margin: float = 0.0) -> np.ndarray`**

  반듯한 상자만큼 오린 그림. margin은 상자 크기의 몇 배를 더 넓힐지. 화면 밖이면 빈 배열이에요.

- **`.to_dict() -> dict`**

  JSON으로 바로 쓸 수 있는 dict

- **`.from_dict(d) -> "Detection"`**

### `suppress`

```python
suppress(detections, iou: float = 0.5, same_label: bool = True) -> list[Detection]
```

겹친 것은 점수가 높은 하나만 남겨요. 점수가 높은 것부터 돌려줘요.

## `spotcv.results`

그림 한 장에서 찾은 것 전부. list처럼 쓰고, 고르기·그리기·저장이 더 있어요.

### `Results`

```python
Results(iterable=(), /)
```

Detection의 목록.

found = spotcv.detect("desk.jpg", "color", "shape")
found.filter(label="red", min_score=0.7).draw(image)
found.save("found.json")

- **`.filter(label=None, min_score: float = 0.0, kind=None, min_area: float = 0.0, inside=None) -> "Results"`**

  조건에 모두 맞는 것만. label과 kind는 하나 또는 여러 개, inside는 한가운데가 들어 있어야 하는 상자 (x, y, w, h)

- **`.best(label=None) -> Detection | None`**

  점수가 가장 높은 것 하나. 없으면 None

- **`.counts() -> dict[str, int]`**

  이름마다 몇 개인지

- **`.labels`** 
- **`.boxes`** (N, 4) x, y, w, h
- **`.centers`** (N, 2)
- **`.scores`** 
- **`.draw(image, **options) -> np.ndarray`**

  찾은 것을 그린 새 그림. 옵션은 spotcv.draw()와 같아요.

- **`.to_dicts() -> list[dict]`**


- **`.to_json(**options) -> str`**

  JSON 글. 옵션은 json.dumps()와 같아요. data에 든 numpy 값은 숫자와 목록으로 바꿔요.

- **`.save(path) -> Path`**

  JSON 파일로 저장해요. 쓰는 도중에 끊겨도 예전 파일이 남아요.

- **`.load(path) -> "Results"`**

  save()로 저장한 파일을 읽어요.

- **`.copy() -> "Results"`**

## `spotcv.image`

그림을 읽고, 어떤 모양의 배열이든 BGR uint8로 맞춰요.

### `read`

```python
read(path) -> np.ndarray
```

사진 파일을 읽어요. cv2.imread와 달리 한글 경로도 되고, 실패하면 이유를 말해요.

휴대폰 사진의 회전 표시(EXIF)대로 돌리고, png와 webp의 투명한 곳은 흰색으로 채워요.

### `write`

```python
write(path, image, quality: int | None = None) -> Path
```

그림을 저장해요. 폴더가 없으면 만들고, 형식은 확장자로 정해요(없으면 .png를 붙여요).

quality: jpg와 webp의 화질 1~100. None이면 OpenCV의 기본값(95)이에요.

### `as_bgr`

```python
as_bgr(image) -> np.ndarray
```

BGR uint8 (높이, 너비, 3) 배열. 이미 그렇다면 복사하지 않고 그대로 돌려줘요.

받는 것: 파일 경로, 회색조, BGR, BGRA(투명한 곳은 흰색으로), PIL 그림(RGB로 보고, 휴대폰 사진의 회전 표시대로 돌려요),
bool, uint16(0~65535), float(최댓값이 1 이하면 0~1, 아니면 0~255로 봐요).

### `fit_within`

```python
fit_within(image, side: int)
```

긴 변이 side를 넘으면 줄여요. (그림, 배율)을 돌려주고, 배율로 나누면 원래 좌표예요.

픽셀 한가운데끼리 맞추려면 to_original()을 쓰세요.

### `to_original`

```python
to_original(points, small_shape, full_shape) -> np.ndarray
```

줄인 그림의 좌표를 원래 그림의 좌표로. 픽셀 한가운데가 (0, 0)인 규칙을 지켜요.

## `spotcv.pipeline`

여러 인식기를 한 번에, 그리고 영상에서 이어서.

### `detect`

```python
detect(image, *detectors, **options) -> Results
```

그림 한 장에서 찾아요. detectors는 이름이나 인식기이고, options는 이름으로 준 인식기에 넘겨요.

```python
spotcv.detect("desk.jpg", "color", colors=["red", "blue"])
spotcv.detect(image, "code", "marker", recognizer)
```

영상이나 여러 장에는 Pipeline이 더 빨라요. 인식기를 한 번만 만들거든요.

### `Frame`

```python
Frame(image: np.ndarray, found: Results, tracks: list = <factory>, index: int = 0, time: float = 0.0, name: str = ) -> None
```

Pipeline.run()이 화면마다 주는 것

- **`.draw(**options) -> np.ndarray`**

  추적 중이면 추적 결과를, 아니면 찾은 것을 그려요.

### `Pipeline`

```python
Pipeline(*detectors, tracker=None)
```

인식기를 여러 개 묶은 인식기.

pipe = Pipeline("color", recognizer, tracker=Tracker())
for frame in pipe.run("video.mp4"):
    print(frame.index, frame.found, [t.id for t in frame.tracks])

- **`.reset()`**


- **`.run(source=0)`**

  source의 화면마다 Frame을 하나씩 줘요. source는 open_source()가 받는 것이면 돼요.

  Frame.time과 추적기의 시각은 언제나 같아요. 차례대로 보고 처음 있는 것을 써요.
    1. Tracker(fps=)를 적었으면 장수 / fps
    2. source가 아는 시각: 카메라는 실제 시계, 영상은 영상 안의 위치, 사진 파일은 한 장에 0.1초, open_source(..., fps=)는 장수 / fps
    3. 둘 다 없는 배열은 1초에 30장으로 쳐요. 처리하는 데 걸린 시간은 결과에 영향을 주지 않아요.

## `spotcv.registry`

인식기의 약속과 등록부.

새 인식기는 Detector를 물려받아 _detect()만 쓰면 돼요.

```python
@register("scratch")
class ScratchDetector(Detector):
    def __init__(self, least=20): self.least = least
    def _detect(self, bgr): return [Detection("scratch", 0.9, polygon)]

spotcv.detect(image, "scratch", least=30)
```

다른 패키지는 pyproject.toml의 [project.entry-points."spotcv.detectors"]에 적어 두면 저절로 보여요.

### `Detector`

```python
Detector()
```

모든 인식기의 부모. detect(image)는 점수가 높은 것부터 Results(Detection의 목록)를 돌려줘요.

- **`.detect(image) -> Results`**


- **`.reset()`**

  앞 화면을 기억하는 인식기(움직임)는 여기서 잊어요.

### `register`

```python
register(name: str)
```

클래스를 이름으로 등록해요. 같은 이름이 있으면 바꾸지 않고 오류를 내요.

### `available`

```python
available() -> list[str]
```

쓸 수 있는 인식기 이름

### `create`

```python
create(name: str, **options) -> Detector
```

이름으로 인식기를 만들어요.

## `spotcv.errors`

spotcv가 내는 오류. 모두 SpotCVError라서 하나로 잡을 수 있어요.

### `SpotCVError`

```python
SpotCVError
```

모든 spotcv 오류의 부모.

### `ImageError`

```python
ImageError
```

그림으로 쓸 수 없는 값.

### `LearnError`

```python
LearnError
```

등록할 수 없는 물건. 이유와 해결 방법이 글에 들어 있어요.

### `StoreError`

```python
StoreError
```

등록 자료를 읽거나 쓸 수 없음.
