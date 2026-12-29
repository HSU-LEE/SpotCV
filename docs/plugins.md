# 직접 만든 인식기 더하기

`Detector`를 물려받아 `_detect()` 하나만 쓰면 SpotCV의 다른 인식기와 똑같이 쓸 수 있어요. 그리기, 저장, 추적, 세기, 명령줄까지 모두 그대로 돼요.

## 가장 작은 예

어두운 덩어리를 찾는 인식기예요.

```python
import cv2
import spotcv
from spotcv import Detection, Detector, datasets, register

@register("dark")
class DarkDetector(Detector):
    """어두운 덩어리를 찾아요."""

    def __init__(self, level=60, min_area=500):
        self.level, self.min_area = level, min_area

    def _detect(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mask = cv2.threshold(gray, self.level, 255, cv2.THRESH_BINARY_INV)[1]
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]:
            area = cv2.contourArea(c)
            if area >= self.min_area:
                yield Detection("dark", 0.9, c, data={"area": area})

image = datasets.load("desk").image
found = spotcv.detect(image, "dark", level=50)
pipe = spotcv.Pipeline("dark", "color", tracker=spotcv.Tracker())
print("dark" in spotcv.available(), found.counts())
```

`@register`는 그 코드를 import한 프로그램 안에서만 이름을 알려요. `spotcv` 명령이나 다른 사람의 프로그램에서도 쓰려면 [패키지로 나누세요](#package).

## 약속

| 지킬 것 | 이유 |
|---|---|
| `_detect()`는 BGR uint8 `(높이, 너비, 3)` 배열을 받아요 | 경로, 회색조, PIL, 16비트를 바꾸는 일은 `detect()`가 먼저 해 줘요 |
| 받은 그림을 고치지 않아요 | 다른 인식기가 같은 배열을 봐요. 고치려면 `bgr.copy()`를 쓰세요 |
| 좌표는 받은 그림의 px예요 | 안에서 줄여서 계산했다면 원래 크기로 되돌려 주세요 |
| `score`는 0~1, 높을수록 확실하게 | 추적기는 점수가 낮은 것(기본 0.5 미만)으로 새 번호를 만들지 않아요 |
| `data`에는 JSON으로 바꿀 수 있는 것만. numpy 값은 `float(v)`나 `v.tolist()`로 | `save()`와 `--json`이 그대로 저장해요 |
| 앞 화면을 기억하면 `reset()`도 만들어요 | 다른 영상을 시작할 때 `Pipeline.reset()`이 불러요 |

목록을 돌려줘도 되고 위처럼 `yield`해도 돼요. 못 찾았으면 `None`이 아니라 빈 목록이에요. `kind`를 비워 두면 등록한 이름이 들어가고, 점수 순서로 놓는 일도 `detect()`가 해요.

## 등록하지 않고 쓰기

`detect(image)`가 있는 객체면 이름 없이도 `Pipeline`과 `spotcv.detect()`에 바로 넣을 수 있어요. 다른 라이브러리나 신경망 모델을 감싸기 좋아요.

```python
class MyModel:
    def detect(self, image):
        # 여기서 모델을 부르고, 상자를 Detection으로 바꿔요.
        boxes = [("cup", 0.87, (120, 80, 60, 90))]
        return [Detection.from_box(name, score, box, kind="my_model") for name, score, box in boxes]

print(spotcv.detect(image, MyModel()))
```

<a id="package"></a>

## 패키지로 나누기

`pyproject.toml`에 적어 두면, 설치만 해도 `spotcv.available()`과 `spotcv` 명령에 이름이 보여요. 받는 사람은 import할 필요가 없어요. `DarkDetector`를 `my_package/dark.py`에 두고, 빈 `my_package/__init__.py`와 함께 이렇게 적어요.

```toml
[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "my-package"
version = "0.1.0"
dependencies = ["spotcv"]

[project.entry-points."spotcv.detectors"]
dark = "my_package.dark:DarkDetector"
```

```console
$ pip install .
$ spotcv list
$ spotcv detect desk.jpg --with dark --option dark.level=50
```

- 이때는 `@register`를 붙이지 않아도 돼요. 붙인다면 같은 이름을 쓰세요.
- 이름이 이미 있으면 먼저 있던 것을 써요. 안에 있는 인식기를 바꿔치기할 수는 없어요.
- 플러그인 하나를 불러오지 못하면 경고만 하고 나머지는 그대로 돌아가요.

## 다른 카메라 붙이기

그림이 오는 곳도 더할 수 있어요. `Source`를 물려받아 `read()`와 `close()`를 쓰면 `Pipeline.run()`이 그대로 받아요.

```python
from spotcv.sources import Source

class Countdown(Source):
    """예제 그림을 세 번 주는 가짜 카메라"""
    def __init__(self):
        self.left = 3

    def read(self):
        if self.left == 0:
            return None                 # 끝
        self.left -= 1
        self.name, self.time = f"fake#{3 - self.left}", (3 - self.left) / 30
        return image

for frame in pipe.run(Countdown()):
    print(frame.name, frame.time, len(frame.found))
```

- `self.time`은 그림을 찍은 시각(초)이에요. 진짜 카메라면 `time.monotonic()`이나 카메라가 주는 시각을 넣으세요. 비워 두면 1초에 30장으로 쳐서 속도와 머문 시간이 틀려요.
- 그림을 받지 못하면 `None` 대신 `spotcv.SourceError`를 내세요. `None`은 끝났다는 뜻이에요.

API: [기본](api/core.md) · [입력과 그리기](api/io.md)
