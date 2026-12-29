# 보정과 화질

<!-- docs/build_api.py가 만든 파일이에요. 직접 고치지 말고 docstring을 고치세요. -->

## `spotcv.enhance`

그림 보정: 색조, 밝기, 대비, 잡음, 흐림, 그림자, 안개.

```python
from spotcv import enhance
better = enhance.enhance(photo)             # 알아서 필요한 것만
page = enhance.remove_shadow(photo)         # 하나씩
```

모두 그림을 받아 같은 크기의 새 BGR uint8 그림을 돌려주고, 받은 그림은 고치지 않아요.
얼마나 고칠지는 그림을 재서 정해요. 이미 괜찮은 그림은 거의 그대로 둬요.

### `enhance`

```python
enhance(image) -> np.ndarray
```

그림을 재 보고 필요한 것만 고쳐요: 잡음, 색조, 밝기, 대비, 흐림. 좋은 사진은 거의 그대로예요.

```python
photo = enhance(photo)
```

그림자(remove_shadow)와 안개(dehaze)는 쓸 곳이 정해져 있어서 넣지 않았어요.

### `white_balance`

```python
white_balance(image) -> np.ndarray
```

누렇거나 푸른 빛을 없애서 흰 것이 희게 보이게 해요.

```python
photo = white_balance(photo)
```

흰색이나 회색이 이미 제 색으로 보이거나, 빛의 색이 확실하지 않으면 그대로 둬요.
한 가지 색뿐인 그림(나무판만 찍은 사진 등)은 빛의 색인지 물건의 색인지 알 수 없어요.

### `auto_brightness`

```python
auto_brightness(image) -> np.ndarray
```

너무 어둡거나 밝은 사진을 알맞은 밝기로 바꿔요. 노출이 괜찮으면 그대로 둬요.

```python
photo = auto_brightness(night_photo)
```

어두운 사진에 잘 들어요. 너무 밝게 찍힌 사진은 하얗게 날아간 곳이 많아서 조금만 나아지거나 그대로예요.

### `auto_contrast`

```python
auto_contrast(image) -> np.ndarray
```

뿌옇고 밋밋한 사진의 대비를 살려요. 어두운 구석도 조금 살아나요(CLAHE).

```python
photo = auto_contrast(flat_photo)
```

잡음이 많으면 덜 올리고, 대비가 이미 넉넉하거나 무늬가 아예 없으면 그대로 둬요.

### `denoise`

```python
denoise(image, strength: float | None = None) -> np.ndarray
```

어두운 곳에서 찍은 사진의 자글자글한 잡음을 지워요.

```python
photo = denoise(photo)
photo = denoise(photo, 10)      # 잡음의 표준편차를 직접 줄 때
```

strength가 없으면 재서 정하고, 잡음이 눈에 띄지 않으면 그대로 둬요. 다른 보정보다 훨씬 느려요(960x720에 1초 안팎).

### `sharpen`

```python
sharpen(image, amount: float | None = None) -> np.ndarray
```

흐린 사진을 또렷하게 해요. 가장자리에 하얀 띠가 생기지 않게 주변 밝기를 넘지 않아요.

```python
photo = sharpen(photo)
photo = sharpen(photo, 1.0)     # 세기를 직접 정할 때. 0이면 그대로
```

amount가 없으면 흐린 정도를 재서 정하고, 이미 또렷하면 그대로 둬요. 심하게 흐린 사진은 되살릴 수 없어요.

### `remove_shadow`

```python
remove_shadow(image) -> np.ndarray
```

종이를 찍은 사진에서 그림자와 얼룩진 조명을 없애고 종이를 고르게 밝혀요. 글자, 사진, 색칠한 면의 색은 남아요.

```python
page = remove_shadow(photo)
```

밝은 바탕에 글씨가 있는 그림을 위한 것이에요. 종이만 남기고 자른 뒤에 쓰면 가장 좋아요.
넓은 회색이나 아주 옅은 색(파스텔 색 칸)은 그늘과 구별되지 않아서 종이처럼 하얘질 수 있어요. 색칠한 면 위를
지나는 그늘의 경계는 둘레의 종이로 짐작한 것이라 조금 남아요.

### `dehaze`

```python
dehaze(image, strength: float = 0.95) -> np.ndarray
```

안개나 연기로 뿌연 사진을 맑게 해요 (dark channel prior, He 2009).

```python
clear = dehaze(foggy_photo)
```

strength는 0~1이고, 안개를 얼마나 걷을지예요. 맑은 사진에는 거의 아무 일도 하지 않아요.
하늘이나 흰 벽처럼 넓고 밝은 곳은 안개와 구별되지 않아서 어두워질 수 있어요.

### `gamma`

```python
gamma(image, value: float) -> np.ndarray
```

어두운 곳을 밝게(value > 1) 또는 밝은 곳을 어둡게(value < 1) 해요. 검정과 하양은 그대로예요.

brighter = gamma(photo, 1.8)

## `spotcv.quality`

사진 상태 재기: 흐림, 밝기, 대비, 잡음, 노출.

```python
q = measure("photo.jpg")
if not q.ok: print(q.problems)      # ['흐려요. 초점을 맞추거나 흔들리지 않게 찍어 주세요']
```

긴 변을 1024px로 줄인 크기에서 재요. 그래서 큰 사진을 확대해야만 보이는 흐림이나 잡음은 문제로 보지 않아요.

### `Quality`

```python
Quality(sharpness: float | None, brightness: float, contrast: float, noise: float, over: float, under: float, problems: list[str] = <factory>) -> None
```

사진 상태. 문제가 없으면 problems가 비고 ok가 True예요.

- **`.ok`** 
- **`.to_dict() -> dict`**

  JSON으로 바로 쓸 수 있는 dict

### `measure`

```python
measure(image) -> Quality
```

사진 상태를 재요.

q = measure("photo.jpg");  print(q.ok, q.sharpness, q.problems)

### `best`

```python
best(images) -> int
```

같은 것을 여러 번 찍은 사진 가운데 가장 잘 나온 것의 번호. 점수가 같으면 앞의 것이에요.

shots = [camera.read()[1] for _ in range(10)];  good = shots[best(shots)]
