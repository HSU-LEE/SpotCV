# 성적 매기기

내 사진에서 얼마나 잘 찾는지 숫자로 재요. 설정을 바꿀 때 느낌이 아니라 수로 고를 수 있어요.

```python
import spotcv
from spotcv import Detection, datasets, evaluate

rec = spotcv.Recognizer()
rec.learn("tea", datasets.load("product").image)

shelf = datasets.load("shelf")
report = evaluate([rec.detect(shelf.image)], [shelf.truth])     # 그림마다 하나씩인 목록 두 개
print(report)                                       # 이름마다 한 줄인 표
print(report.precision, report.recall, report.mean_ap)
print(report.labels["tea"].recall)
```

이름이 같고 상자가 `iou`(기본 0.5) 이상 겹치면 맞은 것이에요.

| 값 | 뜻 | 낮으면 |
|---|---|---|
| `precision` 정밀도 | 찾았다고 한 것 가운데 맞은 비율 | 엉뚱한 것을 찾고 있어요 |
| `recall` 재현율 | 정답 가운데 찾은 비율 | 놓치고 있어요 |
| `f1` | 둘을 합친 값 | |
| `ap`, `mean_ap` | 점수 기준을 모두 훑어서 낸 값. 이름 하나, 이름들의 평균 | 점수가 맞고 틀림을 잘 가르지 못해요 |
| `tp`, `fp`, `fn` | 맞은 수, 잘못 찾은 수, 놓친 수 | |

잴 것이 없는 값은 0이 아니라 `None`이에요. 한 자리에 다른 이름을 답한 것은 `report.confusion`에 있어요.

## 내 정답 만들기

정답도 `Detection`이에요. 사진마다 물건의 상자를 적으면 돼요. 아무것도 없는 사진은 빈 목록이에요. 없는 것을 있다고 하는지 알려면 **빈 사진도 꼭 넣으세요.**

```python
truths = [
    [Detection.from_box("컵", 1, (410, 120, 180, 220)), Detection.from_box("열쇠", 1, (90, 300, 60, 25))],
    [],
]
```

`Results(목록).save("truth.json")`으로 저장하고 `Results.load("truth.json")`으로 읽을 수 있어요.

## 사진이 모자라면

`augment()`는 그림을 돌리고, 기울이고, 어둡고 흐리게 바꾸면서 정답도 똑같이 옮겨요.

```python
pictures, truths = [], []
for seed in range(4):
    picture, truth = datasets.augment(shelf.image, shelf.truth, seed, blur=1.0, noise=5)
    pictures.append(picture)
    truths.append(truth)
print(evaluate([rec.detect(p) for p in pictures], truths))
```

`make_scene()`은 내 물건을 여러 배경에 놓은 장면과 정답을 만들어요.

```python
my_photo = datasets.load("product").truth[0].crop(datasets.load("product").image)
scene = datasets.make_scene([("tea", my_photo), "mug", "key"], background="felt", seed=5)
truth = [t for t in scene.truth if t.label == "tea"]
print(evaluate([rec.detect(scene.image)], [truth]))
```

만든 그림의 성적은 진짜 사진보다 좋게 나오기 쉬워요. 마지막 판단은 실제로 쓸 곳에서 찍은 사진으로 하세요.

## 더 엄하게 재기

```python
strict = evaluate([rec.detect(shelf.image)], [shelf.truth], iou=0.75, polygon=True, sweep=True)
print(strict.mean_ap_sweep)                         # IoU 0.5~0.95의 평균. COCO의 mAP와 같은 방식
```

- `polygon=True`: 반듯한 상자 대신 둘레로 겹침을 재요. 기울어진 물건에 정확해요.
- `sweep=True`: 자리가 얼마나 정확한지까지 봐요.

## 추적 성적

영상 전체에서 번호를 얼마나 잘 지켰는지는 `tracking_report()`로 재요.

```python
from spotcv import Tracker
from spotcv.metrics import tracking_report

tracker = Tracker(fps=25)
found, truths = [], []
for frame, truth in datasets.video("crossing", 40):
    tracks = tracker.update(truth, frame)           # 여기서는 정답을 그대로 넣어 추적기만 재요
    found.append(tracks)
    truths.append(truth)
report = tracking_report(found, truths)
print(report.id_switches, report.mota, report.idf1)
```

SpotCV 자신의 성적은 [측정 결과](../benchmarks.md)에 있어요. API: [평가 지표](../api/metrics.md) · [예제 그림](../api/datasets.md)
