# 그림 검색

그림을 넣어 두고 비슷한 것, 같은 물건이 찍힌 것, 중복된 것을 찾아요.

![비슷한 그림을 찾은 모습](../images/image_search.jpg)

```python
import cv2
import spotcv
from spotcv import ImageIndex, datasets

for name in ("desk", "shapes", "colors", "shelf"):
    spotcv.write(f"album/{name}.jpg", datasets.load(name).image)
small = cv2.resize(datasets.load("desk").image, (480, 360))     # 줄여서 다시 저장한 사진
spotcv.write("album/copy/desk_small.jpg", small)

index = ImageIndex()
index.add_folder("album")                           # 속 폴더까지. 이름은 폴더에서 본 경로예요
index.add("차 상자", datasets.load("product").image) # 하나씩 이름을 붙여도 돼요
```

## 비슷한 그림 찾기

```python
for hit in index.query(small, top=3):
    print(hit.key, hit.score, hit.how, hit.same)
```

`query()`는 가까운 것부터 `top`개를 줘요. 같은 것이 없어도 가장 가까운 것이 나오니, **`hit.same`(점수 0.5 이상)인 것만** 믿으세요.

`hit.how`는 무엇으로 찾았는지예요.

| `how` | 찾는 것 |
|---|---|
| `"copy"` | 크기, 압축, 밝기가 다르거나, 90도씩 돌렸거나, 가장자리를 조금 자른 **같은 그림** |
| `"scene"` | 일부만 오렸거나 다른 쪽에서 찍은 **같은 물건이나 장면** |

찾는 물건이 한 그림에 여러 개 있어도 알아봐요. 어디에 몇 개 있는지까지 알려면 [Recognizer](recognize.md)를 쓰세요.

```python
hits = index.query(datasets.load("product").image)  # shelf.jpg에는 이 차 상자가 네 개 있어요
print([hit.key for hit in hits if hit.same])
```

좌우를 뒤집은 것도 찾으려면 `query(image, mirror=True)`를 쓰세요.

## 중복 사진 정리

```python
for group in index.duplicates():
    print("하나만 남겨도 돼요:", group)
```

거의 같은 자리에서 이어 찍은 사진도 묶여요. 지우기 전에 눈으로 확인하세요. `threshold`를 올리면(기본 0.5) 더 똑같은 것만 묶어요.

## 저장

```python
index.save("my_index")
index = ImageIndex.load("my_index")
index.remove("차 상자")
print(len(index))
```

사진은 저장하지 않고 특징만 저장해요. 사진을 다시 읽지 않아도 검색할 수 있어요.

## 두 장만 견주기

```python
from spotcv.search import phash, similarity

a = datasets.load("desk").image
print(similarity(a, small))                         # 같은 자리끼리 견준 닮은 정도, 0~1
print(bin(phash(a) ^ phash(small)).count("1"))      # 지문에서 다른 비트 수. 10 이하면 대개 같은 그림
```

`similarity()`는 압축이나 보정으로 화질이 얼마나 달라졌는지 볼 때, `phash()`는 아주 많은 그림을 빠르게 거를 때 좋아요.

## 안 되는 것

- **뜻으로 찾기.** "바다 사진"이나 "강아지"로는 찾지 못해요.
- **느낌이 비슷한 다른 그림.** 같은 물건, 같은 장면, 같은 그림만 찾아요.
- 무늬가 없는 물건을 다른 자리에 놓고 찍은 것은 알아보지 못해요. [Recognizer](recognize.md)를 쓰세요.

API: [그림 검색](../api/search.md)
