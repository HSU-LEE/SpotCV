# 움직임

`MotionDetector`는 두 가지 일을 해요.

| 하고 싶은 일 | 쓰는 법 |
|---|---|
| 빈 자리와 견주어 새로 놓이거나 없어진 것 찾기 | `MotionDetector(background=빈 자리 사진)` |
| 영상에서 움직이는 것 찾기 | `MotionDetector()`로 화면마다 차례대로 `detect()` |

두 가지 모두 **카메라가 고정되어 있어야** 해요.

## 빈 자리와 견주기

```python
import spotcv
from spotcv import MotionDetector, datasets

empty = datasets.make_scene([], background="wood").image
now = datasets.make_scene(["mug", "book"], background=empty, seed=3).image

detector = MotionDetector(background=empty)
for d in detector.detect(now):
    print(d.center, d.data["share"])        # share: 화면에서 차지하는 넓이의 비율
```

`label`은 언제나 `"motion"`이고 `polygon`은 실제 윤곽이에요. 무엇인지는 모르기 때문에, 이름이 필요하면 그 자리를 오려 [Recognizer](recognize.md)에 주세요.

그림이 통째로 달라서 견줄 수 없으면 빈 목록을 주고, 이유를 `detector.note`에 적어요.

```python
if not detector.detect(now) and detector.note:
    print(detector.note)
```

## 영상에서

배경을 스스로 배워요. 첫 화면은 견줄 것이 없어서 언제나 비어 있어요.

```python
detector = MotionDetector(min_area=0.001, fade=300)
for i, (frame, truth) in enumerate(datasets.video("crossing", 20)):
    found = detector.detect(frame)
print(i, found)
```

| 옵션 | 뜻 |
|---|---|
| `min_area=0.0005` | 화면 넓이의 이 비율보다 작은 것은 버려요. 0.0005는 640x480에서 12x12px쯤이에요 |
| `fade=300` | 멈춘 것이 이만큼의 화면이 지나면 배경이 돼요. 배경 사진을 줬으면 쓰지 않아요 |

다른 영상을 시작하거나 카메라를 옮겼으면 `detector.reset()`을 부르세요. 추적까지 하려면 [영상과 추적](video-tracking.md)을 보세요.

## 무엇을 움직임으로 보나요

밝기만 달라진 곳(노출, 부드러운 그림자, 조명)은 움직임으로 보지 않아요. 색이 달라졌거나, 새 가장자리가 생겼거나, 그림자라기에는 너무 어둡거나 밝은 곳만 봐요.

## 안 되는 것

- **움직이는 카메라.** 화면 전체가 달라져요. 두 장만 견주면 되는 일이면 맞춰 놓고 비교하는 [`difference`](matching.md)를 쓰세요.
- **배경 자체가 움직이는 곳.** 물결, 흔들리는 나뭇잎, 무늬가 있는 컨베이어 벨트도 움직임으로 나와요.
- **배경과 색이 거의 같은 물건.** 일부만 나오거나 놓칠 수 있어요.
- 붙어서 움직이는 둘은 한 덩어리로 나와요. 따로 보이다가 붙은 것은 [추적기](video-tracking.md)가 나눠 줘요.

API: [등록 없이 찾기](../api/detectors.md)
