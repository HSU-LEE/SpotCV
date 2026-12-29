# 물건 등록해서 찾기

<!-- docs/build_api.py가 만든 파일이에요. 직접 고치지 말고 docstring을 고치세요. -->

## `spotcv.recognize`

사진으로 등록한 물건 찾기.

### `Recognizer`

```python
Recognizer(folder=None)
```

learn()으로 등록하고 detect()로 찾아요. 물건마다 사진은 1장이면 되고, 여러 면을 찍으면 더 잘 찾아요.

rec = Recognizer()
rec.learn("컵", "cup.jpg", box=(410, 120, 180, 220))
for d in rec.detect("desk.jpg"):
    print(d.label, d.score, d.center)
rec.save("my_things")

folder: save()로 저장한 폴더. 주면 거기 있는 물건을 불러와요.

- **`.labels`** 
- **`.learn(label, images, box=None, polygon=None, mask=None, background=None) -> int`**

  물건 사진을 등록하고, 그 이름으로 등록된 사진 수를 돌려줘요. 이미 있는 이름이면 사진을 더해요.

  images: 사진 한 장(배열이나 경로) 또는 여러 장의 목록.
  box (x, y, w, h), polygon [(x, y), ...], mask: 물건의 자리. 하나만 주면 돼요. 사진이 여러 장이면 같은 길이의 목록이에요.
  background: 물건을 치운 같은 자리의 사진. 있으면 상자가 없어도 돼요.
  아무것도 안 주면 고른 배경에 물건만 있는 사진으로 봐요.
  하나라도 등록할 수 없으면 LearnError를 내고, 아무것도 바꾸지 않아요.

- **`.forget(label) -> None`**

  등록을 지워요. 폴더에서도 지우려면 save()를 다시 부르세요.

- **`.views(label) -> list[np.ndarray]`**

  등록된 사진을 오려 낸 모습 그대로. 물건 밖은 흰색이에요. 제대로 오려졌는지 눈으로 볼 때 써요.

- **`.detect(image, unsure: bool = False) -> Results`**

  찾은 물건들, 점수가 높은 것부터.

  d.angle은 등록한 사진보다 반시계 방향으로 얼마나 돌았는지예요.
  두 이름에 비슷하게 맞는 것은 틀리는 대신 빼요. unsure=True면 이름을 "?"로 해서 함께 주고, data["maybe"]에 두 이름이 있어요.

- **`.save(folder) -> None`**

  등록한 것을 폴더에 저장해요. 그 폴더의 예전 등록은 지금 것으로 바뀌어요.

- **`.load(folder) -> "Recognizer"`**


- **`.from_robotarm(folder) -> "Recognizer"`**

  옛 robotarm_vision으로 등록한 폴더(ObjectStore 또는 calibration)를 불러와요. 원래 폴더는 그대로 둬요.

### `cut_out`

```python
cut_out(image, box=None, polygon=None, mask=None, background=None) -> View
```

물건만 오린 View를 돌려줘요. 오릴 수 없으면 이유를 담은 LearnError를 내요.

box         물건을 감싼 상자 (x, y, w, h). 조금 넉넉해도, 딱 맞아도 돼요.
polygon     물건의 둘레 점 (N, 2). 그대로 믿어요.
mask        사진과 같은 크기의 배열. 물건이 True(또는 255)예요. 그대로 믿어요.
background  물건만 치우고 같은 자리에서 찍은 사진. box와 함께 줘도 돼요.
box, polygon, mask는 하나만 줘요. 돌려주는 그림의 긴 변은 640px 이하로 줄어요.
