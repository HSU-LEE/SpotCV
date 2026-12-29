# 빠른 시작

처음부터 끝까지 그대로 따라 할 수 있어요. 사진이 없어도 되게 예제 그림을 써요.

```python
import spotcv
from spotcv import datasets

spotcv.write("tea.jpg", datasets.load("product").image)     # 등록할 물건: 흰 배경의 차 상자
desk = datasets.make_scene(["tea", "mug", "key"], seed=1)    # 나무 책상 위에 물건 셋
spotcv.write("desk.jpg", desk.image)
```

`datasets`에는 다른 그림도 있어요. `datasets.names()`로 이름을 볼 수 있어요.

## 1. 등록하고 찾기

```python
rec = spotcv.Recognizer()
rec.learn("차 상자", "tea.jpg")

found = rec.detect("desk.jpg")
for d in found:
    print(d)            # 이름, 점수, 한가운데, 각도가 보여요
```

배경이 복잡하거나 물건이 여럿 있는 사진이면 자리를 알려 주세요. 상자는 `(왼쪽, 위, 너비, 높이)`이고 조금 넉넉해도 돼요.

```python
rec.learn("열쇠", "desk.jpg", box=(600, 235, 100, 155))
print(rec.labels)       # ['차 상자', '열쇠']
```

## 2. 결과 쓰기

```python
found.draw("desk.jpg")                          # 그린 그림(배열)을 돌려줘요
spotcv.write("result.jpg", found.draw("desk.jpg"))

best = found.best("차 상자")                    # 점수가 가장 높은 것. 없으면 None
if best:
    x, y, w, h = best.box
    piece = best.crop(desk.image)               # 그 부분만 오린 그림
found.save("found.json")
```

자세한 것은 [결과 다루기](guide/results.md)에 있어요.

## 3. 저장하고 다시 쓰기

```python
rec.save("my_things")
rec = spotcv.Recognizer("my_things")            # 다음부터는 등록 없이 바로
```

## 4. 등록 없이 찾기

색, 도형, 선, QR, 마커는 등록하지 않아도 돼요. 이름을 적으면 돼요.

```python
shapes = datasets.load("shapes").image
found = spotcv.detect(shapes, "color", "shape")
print(found.filter(kind="shape").counts())
print(spotcv.available())                       # 쓸 수 있는 인식기 이름
```

## 5. 영상에서

`Pipeline`은 인식기를 한 번만 만들어 두고 화면마다 써요. 추적기를 주면 같은 물건에 같은 번호가 붙어요.

```python skip
pipe = spotcv.Pipeline(rec, "marker", tracker=spotcv.Tracker())
for frame in pipe.run(0):                       # 0번 카메라. "video.mp4"도 돼요
    for t in frame.tracks:
        print(t.id, t.label, t.center)
```

자세한 것은 [영상과 추적](guide/video-tracking.md)에 있어요.

## 오류 잡기

SpotCV가 내는 오류는 모두 `SpotCVError`이고, 이유와 해결 방법이 글에 있어요.

```python
try:
    rec.learn("컵", "없는 사진.jpg")
except spotcv.SpotCVError as e:
    print(e)            # 사진을 읽을 수 없습니다: 없는 사진.jpg (No such file or directory)
```

`TypeError`나 `ValueError`는 함수를 잘못 부른 것이에요(없는 옵션, 맞지 않는 값 등).

## 다음으로

- [물건 등록해서 찾기](guide/recognize.md): 사진 찍는 법, 헷갈리는 물건 구별하기
- [터미널에서 쓰기](guide/cli.md): 코드 없이 `spotcv find ...`
- [자주 묻는 것](faq.md)
