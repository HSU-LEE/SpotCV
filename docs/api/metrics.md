# 평가 지표

<!-- docs/build_api.py가 만든 파일이에요. 직접 고치지 말고 docstring을 고치세요. -->

## `spotcv.metrics`

성적 매기기: 찾은 것을 정답과 견줘 정밀도, 재현율, AP를 내요. 추적은 번호가 바뀐 수, MOTA, IDF1을 내요.

```python
report = evaluate([recognizer.detect(p) for p in pictures], truths)
print(report)                   # 이름마다 한 줄인 표
report.precision, report.recall, report.mean_ap
```

정답(truth)도 Detection이에요. Detection.from_box("컵", 1, (x, y, w, h))로 만들면 돼요.
잴 것이 없는 값(찾은 것이 없을 때의 정밀도 등)은 0이 아니라 None이에요.

### `polygon_iou`

```python
polygon_iou(p, q) -> float
```

두 다각형이 겹치는 정도, 0~1. 오목해도 정확하고, 꼭짓점이 도는 방향은 상관없어요.

```python
polygon_iou([(0, 0), (10, 0), (10, 10), (0, 10)], detection)
```

선이 스스로 엇갈린 다각형은 짝수-홀수 규칙(엇갈려 두 번 덮은 곳은 바깥)으로 봐요.

### `Score`

```python
Score(tp: int = 0, fp: int = 0, fn: int = 0, ap: float | None = None, ap_sweep: float | None = None) -> None
```

맞은 수와 틀린 수. 정밀도, 재현율, F1은 여기서 나와요.

- **`.truths`** 
- **`.precision`** 찾았다고 한 것 가운데 맞은 비율
- **`.recall`** 정답 가운데 찾은 비율
- **`.f1`** 
- **`.to_dict() -> dict`**

### `Report`

```python
Report(tp: int = 0, fp: int = 0, fn: int = 0, ap: float | None = None, ap_sweep: float | None = None, iou: float = 0.5, pictures: int = 0, labels: dict[str, Score] = <factory>, confusion: dict[str, dict[str, int]] = <factory>) -> None
```

evaluate()의 결과. 전체의 tp, precision 등은 바로, 이름별 값은 labels["컵"].recall처럼 꺼내요.

- **`.mean_ap`** 이름별 AP의 평균. 정답에 없는 이름은 빼요.
- **`.mean_ap_sweep`** IoU 0.5부터 0.95까지 잰 mean_ap의 평균. evaluate(..., sweep=True)일 때만
- **`.to_dict() -> dict`**

### `evaluate`

```python
evaluate(predictions, truths, iou: float = 0.5, polygon: bool = False, sweep: bool = False) -> Report
```

그림마다 찾은 것과 정답을 견줘요. 둘 다 그림 수만큼의 목록이고, 그 안이 Detection 목록이에요.

```python
report = evaluate([detector.detect(p) for p in pictures], truths)
print(report, report.labels["컵"].recall)
```

이름이 같고 iou 이상 겹치면 맞은 것이에요. 점수가 높은 것부터 가장 많이 겹친 정답과 하나씩만 짝지어요.
polygon: 반듯한 상자 대신 둘레로 겹침을 재요. 기울어지거나 오목한 물건에 정확하고 조금 느려요.
sweep: IoU 0.5부터 0.95까지 0.05씩 올리며 잰 AP의 평균(COCO의 mAP)도 내요.
AP는 모든 점 보간이고, 점수가 같은 것들은 한꺼번에 넣어서 순서에 따라 달라지지 않아요.

### `TrackingReport`

```python
TrackingReport(frames: int, truths: int, matches: int, misses: int, false_alarms: int, id_switches: int, idf1: float | None, mean_iou: float | None) -> None
```

tracking_report()의 결과

- **`.mota`** 1 - (놓침 + 헛것 + 번호 바뀜) / 정답. 1이 가장 좋고, 헛것이 많으면 0보다 작아져요.
- **`.to_dict() -> dict`**

### `tracking_report`

```python
tracking_report(frames_pred, frames_true, iou: float = 0.5, polygon: bool = False) -> TrackingReport
```

영상 전체에서 번호를 얼마나 잘 지켰는지. 화면마다 Track이나 id가 있는 Detection의 목록을 줘요.

```python
found = [frame.tracks for frame in pipe.run("video.mp4")]
report = tracking_report(found, truths)
report.id_switches, report.mota, report.idf1
```

정답의 id는 같은 물건이면 화면이 바뀌어도 같은 번호예요. 추적기의 번호와 같을 필요는 없어요.
이름이 같고 iou 이상 겹쳐야 짝이고, 앞 화면의 짝이 아직 맞으면 그대로 둬요(CLEAR MOT).
IDF1은 정답의 번호와 추적 번호를 영상 전체에서 하나씩만 짝지었을 때의 F1이에요.
