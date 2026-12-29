# 예제 그림

<!-- docs/build_api.py가 만든 파일이에요. 직접 고치지 말고 docstring을 고치세요. -->

## `spotcv.datasets`

파일 없이 바로 해 보는 예제 그림과, 내 인식기를 시험할 장면 만들기. 모두 그 자리에서 그려요.

```python
from spotcv import datasets
s = datasets.load("shelf")                  # s.image, s.truth(정답 Detection 목록), s.description
for frame, truth in datasets.video("conveyor"): ...
s = datasets.make_scene(["mug", ("내 물건", my_photo)], background="wood")
image, truth = datasets.augment(s.image, s.truth, seed=1)
```

같은 이름과 seed는 언제나 같은 그림이에요. 글자의 생김새만 OpenCV 버전에 따라 조금 달라요.

### `Sample`

```python
Sample(image: np.ndarray, truth: list[Detection], description: str = ) -> None
```

예제 하나: 그림, 정답, 설명

### `names`

```python
names() -> list[str]
```

load()에 줄 수 있는 예제 이름

for name in datasets.names(): print(name, datasets.load(name).description)

### `load`

```python
load(name: str) -> Sample
```

예제 그림 하나와 정답을 그려요. 크기는 960x720이에요.

s = datasets.load("shapes")
found = spotcv.detect(s.image, "shape")

### `video`

```python
video(name: str, frames: int = 200) -> Iterator[tuple[np.ndarray, list[Detection]]]
```

움직이는 예제. (그림, 정답)을 한 장씩 줘요. 정답의 id는 같은 물건이면 끝까지 같아요.

```python
for frame, truth in datasets.video("crossing"):
    tracks = tracker.update(detector.detect(frame))
```

crossing은 차와 사람이 지나가는 건널목(위에서 본 모습), conveyor는 상자가 실려 가는 컨베이어예요.
절반 넘게 화면 밖에 있는 물건은 정답에 없어요. 서로 가려도 정답에는 남아요.

### `videos`

```python
videos() -> list[str]
```

video()에 줄 수 있는 이름

datasets.videos()       # ["crossing", "conveyor"]

### `things`

```python
things() -> list[str]
```

make_scene에 이름으로 줄 수 있는 물건

datasets.things()       # ["berry", "book", "coin", ...]

### `backgrounds`

```python
backgrounds() -> list[str]
```

make_scene에 줄 수 있는 배경 이름

datasets.backgrounds()      # ["blobs", "dark", ...]

### `make_scene`

```python
make_scene(things, spots=None, background=wood, size=(960, 720), seed=0) -> Sample
```

물건들을 배경에 놓은 그림과 정답을 만들어요. 정답의 angle은 물건을 반시계 방향으로 돌린 각도예요.

```python
s = make_scene(["mug", "key", ("내 물건", photo)], seed=3)
s = make_scene([("내 물건", photo)], spots=[(400, 300, 0.8, 45)])
```

things      things()의 이름, 또는 (이름, 그림). 그림이 BGRA면 투명한 곳은 비쳐요.
spots       물건마다 (x, y[, 배율[, 각도]]). 없으면 겹치지 않게 아무 데나 놓아요.
background  backgrounds()의 이름, 또는 배경으로 쓸 그림(그때 size는 안 써요)

### `augment`

```python
augment(image, detections=(), seed=0, rotation=20.0, scale=(0.8, 1.2), perspective=0.12, light=0.3, blur=1.2, noise=8.0, jpeg=60)
```

그림을 무작위로 바꾸고, 정답도 똑같이 옮겨요. (새 그림, 새 정답)을 돌려줘요.

```python
for seed in range(100):
    picture, truth = augment(s.image, s.truth, seed)
```

모두 가장 많이 바꿀 때의 값이고, 0이면 그것은 바꾸지 않아요.
rotation(도), scale(배율의 범위), perspective(네 꼭짓점이 움직이는 정도, 그림 크기의 배수, 0.4까지),
light(밝기와 색조의 배수), blur(시그마 px), noise(표준편차), jpeg(가장 낮은 품질 1~100, None이면 압축 안 함).
절반 넘게 화면 밖으로 나간 정답은 빼요. data의 좌표는 start, end, corners만 옮겨요.
