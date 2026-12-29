# 그림 검색

<!-- docs/build_api.py가 만든 파일이에요. 직접 고치지 말고 docstring을 고치세요. -->

## `spotcv.search`

비슷한 그림, 중복 그림, 같은 물건이나 장소가 찍힌 그림 찾기.

```python
index = ImageIndex()
index.add_folder("사진첩")
for hit in index.query("찾을 사진.jpg"):
    if hit.same: print(hit.key, hit.score, hit.how)
```

두 가지로 견줘요.
  copy   그림 전체의 배치와 색. 크기·압축·밝기가 바뀌었거나, 90도씩 돌렸거나, 가장자리를 조금 자른 같은 그림
  scene  그림 속 무늬(SIFT 특징점). 일부만 오렸거나 다른 쪽에서 찍은 같은 물건·장면. 평면 변환이 맞는지까지 확인해요.
무늬가 없는 물건을 다른 자리에 놓고 찍은 것은 알아보지 못해요. 그럴 때는 spotcv.recognize를 쓰세요.

### `Hit`

```python
Hit(key: str, score: float, how: str) -> None
```

찾은 그림 하나

- **`.same`** 같은 그림, 물건, 장면이라고 볼 만한지

### `phash`

```python
phash(image) -> int
```

그림의 64비트 지문. 크기·압축·밝기가 바뀌어도 거의 같아요. 민무늬는 0이에요.

different_bits = bin(phash(a) ^ phash(b)).count("1")     # 10 이하면 대개 같은 그림

### `similarity`

```python
similarity(a, b) -> float
```

같은 자리끼리 견준 구조 유사도(SSIM), 0~1. 1이면 똑같아요. 크기가 다르면 작은 쪽에 맞춰요.

similarity("원본.png", "압축.jpg")      # 0.93

### `ImageIndex`

```python
ImageIndex()
```

그림을 넣어 두고, 비슷한 것과 중복된 것을 찾아요.

index = ImageIndex()
index.add("거실", "living.jpg")
index.query("photo.jpg", top=3)         # [Hit(key='거실', score=0.97, how='copy'), ...]
index.save("내 그림들");  index = ImageIndex.load("내 그림들")

- **`.add(key: str, image) -> None`**

  그림을 이름으로 넣어요. 같은 이름이 있으면 새 그림으로 바꿔요.

  index.add("영수증 3월", "receipt.jpg")

- **`.add_folder(folder) -> list[str]`**

  폴더 안의(속 폴더까지) 사진을 모두 넣고 이름들을 돌려줘요. 이름은 폴더에서 본 경로예요.

  index.add_folder("사진첩")      # ["2024/바다.jpg", ...]
  읽을 수 없는 사진은 경고하고 건너뛰어요.

- **`.remove(key: str) -> None`**

  이름으로 빼요. 없으면 ValueError예요.

  index.remove("영수증 3월")

- **`.query(image, top: int = 5, mirror: bool = False) -> list[Hit]`**

  비슷한 그림을 점수가 높은 것부터 top개. 0.5 이상(hit.same)만 같은 것으로 보세요.

  [hit.key for hit in index.query("photo.jpg") if hit.same]
  90도씩 돌린 것은 언제나 찾고, 좌우를 뒤집은 것은 mirror=True일 때만 찾아요.

- **`.duplicates(threshold: float = 0.5, mirror: bool = False) -> list[list[str]]`**

  중복된 그림끼리 묶은 이름 목록. 크기·압축·밝기·90도 회전이 다르거나 가장자리를 조금 자른 것까지예요.

  for group in index.duplicates():  print("하나만 남겨도 돼요:", group)
  거의 같은 자리에서 이어 찍은 사진도 묶여요. A와 B, B와 C가 중복이면 셋을 한 묶음으로 봐요. threshold를 올리면 더 똑같은 것만 묶어요.

- **`.save(folder) -> Path`**

  폴더에 저장해요(index.json과 npz 하나). 사진은 저장하지 않고 특징만 저장해요.

  index.save("내 그림들")
  도중에 멈춰도 앞서 저장한 것은 깨지지 않아요.

- **`.load(folder) -> "ImageIndex"`**

  save()로 저장한 폴더를 읽어요.

  index = ImageIndex.load("내 그림들")
