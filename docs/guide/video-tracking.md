# 영상과 추적

영상은 그림이 이어진 것이에요. SpotCV는 세 가지를 따로 두고 이어 써요.

1. `open_source`: 카메라, 영상, 폴더에서 그림을 한 장씩 받아요.
2. `Pipeline`: 그림마다 인식기들을 불러요.
3. `Tracker`: 화면 사이에서 같은 것을 이어 번호를 붙여요.

![번호를 붙여 따라간 모습](../images/tracking.jpg)

예제 영상을 하나 만들어 볼게요. 건널목을 위에서 본 모습이에요.

```python
import cv2
import spotcv
from spotcv import Pipeline, Tracker, datasets, open_source

writer = cv2.VideoWriter("road.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 25, (960, 720))
for frame, truth in datasets.video("crossing", 50):
    writer.write(frame)
writer.release()
```

## 한 번에 하기

```python
pipe = Pipeline("motion", tracker=Tracker())
for frame in pipe.run("road.mp4"):
    for t in frame.tracks:
        print(frame.index, t.id, t.label, t.center, t.velocity)
spotcv.write("last.jpg", frame.draw())
```

`run()`이 화면마다 주는 `Frame`에는 이런 것이 있어요.

| 값 | 뜻 |
|---|---|
| `image` | 이번 화면(BGR) |
| `found` | 이번 화면에서 찾은 것, `Results` |
| `tracks` | 따라가는 것들, `Track`의 목록. 추적기를 줬을 때만 있어요 |
| `index`, `time`, `name` | 몇 번째인지(0부터), 시각(초), 이름(`"road.mp4#12"`) |
| `draw()` | 추적 결과를(없으면 찾은 것을) 그린 새 그림 |

인식기는 이름으로 주거나, 만들어 둔 것을 줘도 돼요. 여러 개를 함께 쓸 수 있어요.

```python skip
rec = spotcv.Recognizer("my_things")
pipe = Pipeline(rec, "marker", spotcv.ColorDetector(colors=["red"]), tracker=Tracker())
for frame in pipe.run(0):                           # 0번 카메라
    cv2.imshow("spotcv", frame.draw())
    if cv2.waitKey(1) == ord("q"):
        break
```

추적기는 두 번 이어서 본 것부터 알려 줘요. 그래서 첫 화면이나 사진 한 장에서는 `tracks`가 비어 있어요. 사진 한 장이면 `found`를 쓰세요.

같은 `Pipeline`으로 다른 영상을 시작할 때는 `pipe.reset()`을 먼저 부르세요. 앞 영상의 배경과 추적을 잊어요.

## 무엇이든 열기

```python
with open_source("road.mp4") as source:
    first = source.read()                           # 한 장. 끝났으면 None
    for image in source:                            # 나머지 전부
        pass
    print(source.name, source.time)
```

| 주는 것 | 열리는 것 |
|---|---|
| `0`, `"0"` | 카메라 번호 |
| `"picamera2"` | 라즈베리파이 카메라 |
| `"a.jpg"`, `"shots/"`, `"shots/*.png"` | 사진 한 장, 폴더, 무늬. 이름 순서(2 다음에 10)로 줘요 |
| `"a.mp4"`, `"rtsp://..."` | 영상 파일이나 주소 |
| 배열, 배열의 목록이나 generator, 경로의 목록 | 차례로 한 장씩 |

- 카메라에는 1280x720을 부탁해요. 바꾸려면 `open_source(0, size=(640, 480))`을 쓰고, 이것을 `pipe.run()`에 넣으면 돼요.
- 못 열거나 카메라가 끊기면 이유를 담은 `SourceError`를 내요. `spotcv.SpotCVError`로도 잡혀요.
- RealSense나 ROS 같은 다른 카메라는 [Source를 물려받아](../plugins.md) 붙여요.

<a id="clock"></a>

## 시각은 무엇으로 재나요

속도, 머문 시간, 멈춤은 모두 `frame.time`(초)으로 재요. 다음 가운데 먼저 있는 것을 써요.

1. `Tracker(fps=25)`를 적었으면 장수 / fps
2. 그림을 준 곳이 아는 시각(아래 표)
3. 둘 다 없으면(배열) 1초에 30장으로 친 값

| 그림이 오는 곳 | 시각 |
|---|---|
| 카메라, 실시간 주소 | 실제 시계. 0부터 시작하지 않아요 |
| 영상 파일 | 영상 안의 위치 |
| 사진 파일과 폴더 | 한 장에 0.1초 |
| `open_source(..., fps=25)`로 연 것 | 장수 / fps |

사진 폴더와 배열에는 찍은 시각이 없으니, 속도나 시간을 잴 거라면 `fps`를 꼭 알려 주세요. 영상에 적힌 fps가 틀렸을 때도 이렇게 바로잡아요.

```python
frames = [image for image, truth in datasets.video("crossing", 10)]     # 1초에 25장으로 찍은 셈
for frame in Pipeline("motion", tracker=Tracker()).run(open_source(frames, fps=25)):
    pass
print(frame.time)                                   # 0.36. fps가 없으면 0.3
```

카메라는 실제 시계를 보기 때문에 `fps`를 주면 `ValueError`를 내요.

## 추적기만 쓰기

`Pipeline` 없이 써도 돼요. 다른 라이브러리가 찾은 것도 `Detection`으로 바꾸면 추적할 수 있어요.

```python
tracker = Tracker(fps=25)
for frame, truth in datasets.video("crossing", 20):
    tracks = tracker.update(truth, frame)           # 찾은 것, 같은 그림
print(tracks[0], tracks[0].visible, tracks[0].steady)
```

이때는 시각도 직접 알려 줘야 해요. 위처럼 `fps`를 적거나 `update(찾은 것, 그림, now=초)`로 주세요. 둘 다 없으면 실제 시계를 봐서, 파일을 돌릴 때는 속도가 틀려요.

`Track`에서 자주 쓰는 값이에요.

| 값 | 뜻 |
|---|---|
| `id` | 다시 쓰지 않는 번호 |
| `label` | 이름. 한두 번 다르게 불려도 흔들리지 않아요 |
| `center`, `velocity` | 지금 자리(px), 1초에 움직이는 px `(x, y)` |
| `visible` | 이번 화면에서 보였는지. `False`면 `center`는 짐작이에요 |
| `steady` | 제자리에 멈춰 있는지. 로봇이 집어도 되는 때를 알기 좋아요 |
| `detection` | 마지막으로 본 `Detection`. 둘레와 점수가 여기 있어요 |
| `history` | 지나온 자리, `(시각, (x, y))`의 목록 |

움직임이나 색처럼 붙은 것을 한 덩어리로 찾는 인식기에서는, 따로 번호가 있던 둘이 스치며 붙으면 추적기가 덩어리를 나눠 번호를 지켜요. 이렇게 나눈 것은 `t.detection.data["merged"]`가 `True`이고, 둘레는 붙기 전 모습을 옮긴 짐작이에요. 자리를 정확히 재야 하면 이런 화면은 빼세요.

> `update()`가 주는 `Track`은 그 화면의 사본이에요. 모아 두어도 나중에 바뀌지 않고, 화면 사이에서는 `t.id`로 이어 보면 돼요.

## 추적기 설정

| 옵션 | 뜻 | 언제 바꾸나요 |
|---|---|---|
| `min_hits=2` | 이어서 이만큼 보여야 알려 줘요 | 헛것이 번쩍이면 올리고, 사진 한 장이면 1 |
| `lost_sec=1.0` | 이만큼(초) 안 보이면 지워요. 다른 물건에 가려진 동안은 세지 않지만, 그래도 세 배가 지나면 지워요 | 인식기가 자주 놓치거나 오래 가려지면 올려요 |
| `new_score=0.5` | 점수가 이보다 낮으면 있던 것을 잇는 데만 써요 | 약한 것도 새로 따라가려면 내려요 |
| `still_px=None` | 멈춘 것으로 보는 흔들림. `None`이면 물건 크기의 10% | |
| `window_sec=1.0`, `need=3` | 멈췄다고 하려면 얼마 동안 몇 번 보여야 하는지 | |
| `fps=None` | 1초에 몇 장인지. 적으면 다른 [시각](#clock)보다 먼저 써요 | `update()`를 직접 부르거나, 배열을 돌릴 때 |

`update()`에 그림을 함께 주면 색도 견주어서, 서로 만나거나 가려진 뒤에 더 잘 이어 가요.

## 안 되는 것

- 인식기가 찾지 못한 것은 따라갈 수 없어요. 추적은 찾기를 대신하지 않아요.
- 오래 사라졌다가 다시 나타나면 새 번호가 붙어요.
- 똑같이 생긴 둘이 겹쳤다가 갈라지면 번호가 바뀔 수 있어요.
- 처음부터 붙어서 나타난 둘은 갈라질 때까지 하나로 봐요.
- 화면 사이에 물건 크기보다 훨씬 많이 움직이면 놓칠 수 있어요. 화면을 건너뛰지 말고 더 자주 찍으세요.

지나간 수와 머문 시간은 [세고 재기](analytics.md), 번호를 얼마나 잘 지키는지는 [성적 매기기](evaluate.md)에 있어요. API: [추적과 분석](../api/track.md) · [입력과 그리기](../api/io.md)
