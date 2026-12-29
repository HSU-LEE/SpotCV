# 입력과 그리기

<!-- docs/build_api.py가 만든 파일이에요. 직접 고치지 말고 docstring을 고치세요. -->

## `spotcv.sources`

그림이 오는 곳. 무엇을 열든 for로 한 장씩 받아요.

```python
with open_source("video.mp4") as source:
    for frame in source:
        print(source.name, source.time)
```

다른 카메라(RealSense, 로봇 SDK, ROS)는 Source를 물려받아 read()와 close()만 쓰면 돼요.

### `open_source`

```python
open_source(what, size=None, fps=None) -> Source
```

무엇이든 열어서 Source로. 못 열면 이유를 담은 SourceError를 내요.

what: 0이나 "0"                     카메라 번호 (이름이 숫자인 폴더는 "./0"으로)
      "picamera2"                   라즈베리파이 카메라
      "a.jpg", "shots/", "*.png"    사진 한 장, 폴더, 무늬. 이름 순서(2 다음에 10)로, 폴더 속 폴더는 "shots/**/*.jpg"로
      "a.mp4", "rtsp://..."         영상 파일이나 주소
      배열, 배열의 목록이나 generator, 경로의 목록, 이미 연 Source
size: 카메라에 부탁할 (너비, 높이). 안 주면 1280x720이고, 카메라가 못 하면 가까운 크기가 와요. 사진과 영상에는 안 써요.
fps: 영상 파일, 사진, 배열이 1초에 몇 장으로 찍은 것인지. 주면 source.time을 장수로 세요. 카메라는 실제 시계를 보니 줄 수 없어요.
     배열은 시각이 없으니, 속도나 머문 시간을 잴 거라면 여기나 Tracker(fps=)에 적어 주세요.

### `Source`

```python
Source()
```

모든 입력의 부모. for로 돌리거나 read()로 한 장씩 받아요. for가 끝나면 저절로 닫혀요.

- **`.read() -> np.ndarray | None`**

  다음 그림(BGR). 끝났으면 None

- **`.close() -> None`**

  카메라나 파일을 놓아 줘요. 여러 번 불러도 돼요.

### `SourceError`

```python
SourceError
```

그림을 받을 수 없음: 없는 파일, 열리지 않는 카메라나 영상.

### `Pictures`

```python
Pictures(files, fps=None)
```

사진 파일들. 읽지 못한 사진은 경고하고 건너뛰지만, 하나도 못 읽으면 ImageError예요.

- **`.read()`**


- **`.close()`**

### `Frames`

```python
Frames(items, fps=None)
```

배열(또는 as_bgr이 받는 것)을 차례로 주는 모든 것. 하나씩 꺼내니 끝이 없어도 돼요.

배열에는 시각이 없어요. 꺼낸 때의 시계를 읽으면 컴퓨터 빠르기에 따라 속도가 달라지니, fps를 줘야만 time이 있어요.

- **`.read()`**


- **`.close()`**

### `Video`

```python
Video(where, fps=None)
```

영상 파일이나 주소(rtsp://, http:// 등)

- **`.read()`**


- **`.close()`**

### `Camera`

```python
Camera(index=0, size=None)
```

OpenCV가 여는 카메라(USB, 노트북). 그림을 계속 못 받으면 조용히 끝나지 않고 SourceError를 내요.

- **`.read()`**


- **`.close()`**

### `PiCamera`

```python
PiCamera(size=None)
```

라즈베리파이 카메라(picamera2)

- **`.read()`**


- **`.close()`**

## `spotcv.drawing`

찾은 것을 그림 위에 그려요.

```python
cv2.imwrite("out.jpg", draw(image, detections))
```

한글 이름: OpenCV는 한글을 못 써요. Pillow와 한글 글꼴이 있으면 그것으로 쓰고, 없으면 이름마다 번호를 붙여
"[1] cup"처럼 번호와 이름의 영어·숫자 부분만 쓰면서 번호의 뜻을 경고로 알려 줘요. "????"로 쓰지 않아요.

### `draw`

```python
draw(image, detections, labels: bool = True, thickness: int | None = None) -> np.ndarray
```

둘레, 한가운데, 이름과 점수, 추적 번호(#3)를 그린 새 그림. 준 그림은 그대로 둬요.

detections: Detection이나 추적기의 Track. 지금 안 보이는 Track은 어둡고 가늘게, 점수 없이 그려요.
색은 번호가 있으면 번호마다, 없으면 이름마다 달라요(color_of).
thickness: 선 굵기(px). 안 주면 그림 크기에 맞춰요.

### `color_of`

```python
color_of(key) -> tuple[int, int, int]
```

이름(str)이나 번호(int)의 색 (B, G, R). 한 실행 안에서는 늘 같고, 18가지까지는 서로 겹치지 않아요.

이름의 색은 글자로 정하니 다음 실행에서도 대개 같아요. 두 이름이 같은 색이 될 때만 나중에 나온 쪽이 옆의 색을 써요.
