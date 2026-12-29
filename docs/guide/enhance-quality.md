# 보정과 화질

사진이 괜찮은지 재고(`quality`), 나쁘면 고쳐요(`enhance`).

![보정하기 전과 뒤](../images/enhance.jpg)

## 사진 상태 재기

```python
import numpy as np
import spotcv
from spotcv import datasets, enhance, quality

photo = datasets.load("desk").image
night = (photo * 0.25).astype(np.uint8)             # 어두운 방에서 찍은 셈

q = quality.measure(night)
print(q.ok, q.problems)     # False ['너무 어두워요. 불을 켜거나 노출을 올려 주세요']
```

| 값 | 뜻 |
|---|---|
| `ok`, `problems` | 문제가 없는지, 무엇이 문제이고 어떻게 하면 되는지 |
| `sharpness` | 또렷한 정도 0~1. 0.5보다 낮으면 흐림. 가장자리가 없는 사진이면 `None` |
| `brightness`, `contrast` | 평균 밝기, 밝기의 폭(0~1) |
| `noise` | 잡음의 세기(밝기 단계) |
| `over`, `under` | 하얗게 날아간 넓이, 까맣게 뭉개진 넓이(0~1) |

여러 번 찍은 것 가운데 가장 잘 나온 것도 골라 줘요. 등록할 사진을 고를 때 좋아요.

```python
shots = [night, photo]
good = shots[quality.best(shots)]                   # best()는 번호를 줘요
```

## 알아서 고치기

```python
better = enhance.enhance(night)                     # 필요한 것만: 잡음, 색조, 밝기, 대비, 흐림
print(quality.measure(better).problems)
```

받은 그림은 고치지 않고 새 그림을 돌려줘요. 이미 괜찮은 사진은 거의 그대로예요.

> `spotcv.enhance`는 모듈이에요. 함수는 `spotcv.enhance.enhance()`예요.

## 하나씩 고치기

| 함수 | 언제 |
|---|---|
| `white_balance(image)` | 전등 때문에 누렇거나 푸를 때 |
| `auto_brightness(image)` | 너무 어두울 때. 너무 밝은 사진은 조금만 나아져요 |
| `auto_contrast(image)` | 뿌옇고 밋밋할 때 |
| `denoise(image, strength=None)` | 어두운 곳에서 찍어 자글자글할 때. 느려요 |
| `sharpen(image, amount=None)` | 조금 흐릴 때 |
| `remove_shadow(image)` | 종이에 그림자가 졌을 때. 색칠한 면은 제 색으로 남아요. 종이만 남기고 자른 뒤에 쓰면 좋아요 |
| `dehaze(image, strength=0.95)` | 안개나 연기로 뿌열 때 |
| `gamma(image, value)` | 직접 밝기를 정할 때. 1보다 크면 어두운 곳이 밝아져요 |

```python
warm = np.clip(photo * np.array([0.7, 0.95, 1.1]), 0, 255).astype(np.uint8)
fixed = enhance.white_balance(warm)
crisp = enhance.sharpen(photo, 1.0)                 # 세기를 직접 정할 수도 있어요
light = enhance.gamma(night, 1.8)
```

`remove_shadow`와 `dehaze`는 쓸 곳이 정해져 있어서 `enhance()`에 들어 있지 않아요. 문서라면 [`scan()`](geometry.md)이 찾기부터 그늘 없애기까지 한 번에 해요.

## 찾기 전에 보정해야 하나요

보통은 필요 없어요. 인식기들은 밝기가 조금 달라도 찾아요. 아주 어둡거나 색 있는 조명에서 **실제로 나아지는지 재 보고** 쓰세요([성적 매기기](evaluate.md)). 화면마다 보정하면 그만큼 느려져요.

## 안 되는 것

- 심하게 흐리거나 하얗게 날아간 사진은 되살릴 수 없어요. 다시 찍는 것이 가장 좋아요.
- 한 가지 색뿐인 사진은 빛의 색인지 물건의 색인지 알 수 없어서 `white_balance`가 그대로 둬요.
- 하늘이나 흰 벽은 안개와 구별되지 않아서 `dehaze`가 어둡게 만들 수 있어요.
- 작은 그림을 크고 선명하게 늘리는 일(초해상도)은 없어요.

API: [보정과 화질](../api/enhance.md)
