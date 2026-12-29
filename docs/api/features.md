# 두 그림 맞추기

<!-- docs/build_api.py가 만든 파일이에요. 직접 고치지 말고 docstring을 고치세요. -->

## `spotcv.features`

두 그림을 맞춰요: 같은 자리 찾기(match), 겹쳐 놓기(align), 달라진 곳(difference), 파노라마(stitch).

평평한 것(문서, 상자 앞면, 화면)을 찍었거나, 한자리에서 카메라만 돌려 찍은 사진에 맞아요.
가까운 입체를 옆으로 옮겨 가며 찍으면 한 가지 변환으로 맞지 않아서 어긋난 곳이 남아요.

### `Match`

```python
Match(matrix: np.ndarray, points_a: np.ndarray, points_b: np.ndarray, score: float) -> None
```

두 그림이 어떻게 맞는지. matrix는 a의 px를 b의 px로 옮기는 3x3이에요.

- **`.transform(points) -> np.ndarray`**

  a의 점을 b로 옮겨요. (x, y) 하나나 (N, 2)를 받아 같은 모양으로 돌려줘요. 지평선 너머의 점은 nan이에요.

  m = match(a, b); m.transform((100, 50))

### `match`

```python
match(a, b, max_side: int = 1200) -> Match | None
```

두 그림에서 같은 것을 찾아, a의 자리를 b의 자리로 옮기는 변환을 구해요. 같은 것이 없으면 None이에요.

긴 변이 max_side를 넘으면 줄여서 찾고, 좌표는 원래 그림 기준으로 돌려줘요.

```python
m = match("표지.jpg", "책상.jpg")
if m: print(m.score, m.transform((0, 0)))
```

### `align`

```python
align(image, reference) -> tuple[np.ndarray, Match]
```

image를 reference에 겹치게 옮겨요. (reference와 크기가 같은 그림, Match)를 돌려줘요.

image에 없는 곳은 검게 남아요. 두 그림이 맞지 않으면 ImageError를 내요.

```python
flat, m = align("비스듬한 사진.jpg", "원본.png")
```

### `difference`

```python
difference(image, reference, threshold: float = 25.0, min_size: int = 6, aligned: bool = False) -> Results
```

image를 reference와 견줘 달라진 곳을 찾아요. 위치, 밝기, 색조, 조명의 치우침이 달라도 괜찮아요.

threshold: 이 밝기 단계(0~255)보다 많이 달라진 곳만. min_size: 기준 그림에서 두 변이 모두 이보다 작으면 버려요(px).
aligned=True: 화면 갈무리나 고정된 카메라처럼 이미 겹치는, 크기가 같은 그림이라 맞추기를 건너뛰어요.
두 그림이 겹친 곳만 견줘요. image에 찍히지 않은 곳이 있으면 거기는 알 수 없어요.
둘레는 image의 px이고, data["reference_box"]는 reference의 px, data["contrast"]는 달라진 정도(단계)예요.

```python
for d in difference("오늘.jpg", "정상.jpg"): print(d.box, d.data["contrast"])
```

### `stitch`

```python
stitch(images, crop: bool = False) -> np.ndarray
```

한자리에서 돌려 가며 찍은 사진들을 한 장으로 이어요. 순서는 섞여 있어도 되고, 이웃끼리 25% 넘게 겹쳐야 해요.

밝기 차이는 맞춰 주고, 빈 곳은 검게 남겨요. crop=True이면 빈 곳이 없는 가장 큰 네모로 잘라요.
평면에 펴는 방식이라 넓게 돌수록 가장자리가 늘어나요. 한 평면에 펼 수 없을 만큼 넓으면 ImageError를 내요.

```python
pano = stitch(["왼쪽.jpg", "가운데.jpg", "오른쪽.jpg"], crop=True)
```
