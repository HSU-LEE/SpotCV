# 세고 재기

추적 결과로 지나간 수, 머문 시간, 자주 지나는 곳, 속도를 재요. 어떤 인식기로 찾았든 [추적기](video-tracking.md)가 준 목록을 `update()`에 그대로 넣으면 돼요.

![선을 건넌 수를 센 모습](../images/counting.jpg)

| 재고 싶은 것 | 쓰는 것 |
|---|---|
| 문이나 선을 지나간 수, 방향 | `LineCounter` |
| 구역 안에 몇이 있고 얼마나 머물렀는지 | `ZoneCounter`와 `Zone` |
| 어디를 자주 지나는지 | `Heatmap` |
| 얼마나 빨리 움직이는지 | `SpeedMeter` |

## 한꺼번에 해 보기

```python
import spotcv
from spotcv import Heatmap, LineCounter, Pipeline, SpeedMeter, Tracker, Zone, ZoneCounter, datasets, open_source

for i, (image, truth) in enumerate(datasets.video("crossing", 110)):
    spotcv.write(f"road/{i}.jpg", image)

line = LineCounter((480, 720), (480, 0))                        # 가운데 세로선
area = ZoneCounter(Zone([(290, 0), (670, 0), (670, 720), (290, 720)], "건널목"))
heat = Heatmap((960, 720))                                      # (너비, 높이)
meter = SpeedMeter()                                            # 1초에 몇 px

pipe = Pipeline("motion", tracker=Tracker())
for frame in pipe.run(open_source("road", fps=25)):             # 1초에 25장으로 찍은 사진들
    for event in line.update(frame.tracks):
        print("선:", event.kind, event.id)                      # "in" 또는 "out"
    for event in area.update(frame.tracks, now=frame.time):
        print("구역:", event.kind, event.id, event.dwell)       # "enter" 또는 "leave"
    heat.update(frame.tracks)
    speeds = meter.update(frame.tracks, now=frame.time)         # {번호: 속도}

print(line.count_in, line.count_out, line.counts)
print(area.inside, area.dwell, area.mean_dwell)
picture = area.draw(line.draw(heat.draw(frame.image)))          # 겹쳐 그릴 수 있어요
spotcv.write("counted.jpg", picture)
```

모두 `to_dict()`로 JSON에 쓸 dict를, `reset()`으로 처음부터 다시 세기를 할 수 있어요.

## 선: LineCounter

`start`에 서서 `end`를 볼 때 **왼쪽에서 오른쪽으로** 건너면 `"in"`이에요. 왼쪽에서 오른쪽으로 그은 가로선이면 위에서 아래가 `"in"`이에요. `draw()`의 화살표가 `"in"` 방향을 보여 주니 한번 그려 보세요.

- 선 위에서 떠는 것은 세지 않아요. 물건 크기의 15%만큼 선을 벗어나야 건넌 것으로 봐요.
- 처음부터 선에 걸쳐 나타난 것은 한 번 벗어난 다음부터 세요.
- 이름별 수는 `line.counts`에 있어요. 예: `{"car": {"in": 3, "out": 1}}`

## 구역: ZoneCounter

구역이 여럿이면 `ZoneCounter`도 하나씩 만드세요. 다각형은 오목해도 돼요.

- `inside`는 지금 안에 있는 것 `{번호: 이름}`, `dwell`은 머문 시간 `{번호: 초}`예요.
- `mean_dwell`은 **이미 나간 것**의 평균이에요. 나간 것이 없으면 `None`이에요.
- `lost_after=2.0`초 넘게 안 보이면 마지막으로 본 때에 나간 것으로 쳐요. 가려진 것을 추적기가 기다리는 동안(`visible=False`)에는 안에 있는 것으로 보니, 다시 보여도 한 번만 세요. 추적기가 번호를 잊은 뒤에 다시 나타나면 새로 들어온 것이에요.

`now=frame.time`은 언제나 주는 것이 좋아요. 안 주면 실제 시계를 봐서, 파일을 돌릴 때 시간이 틀려요. 사진 폴더와 배열에는 찍은 시각이 없으니 위처럼 `open_source(..., fps=)`로 알려 주세요. 영상 파일과 카메라는 그대로 두면 돼요([시각](video-tracking.md#clock)).

## 실제 속도 재기

바닥의 실제 좌표를 아는 [`PlaneMap`](geometry.md)을 주면 px 대신 cm나 m로 재요. 바닥에 선 것은 상자 아래쪽이 바닥이니 `anchor="bottom"`을 쓰세요.

```python
floor = spotcv.PlaneMap.from_points([(0, 0), (960, 0), (960, 720), (0, 720)], [(0, 0), (16, 0), (16, 12), (0, 12)])
meter = SpeedMeter(floor, unit="m", anchor="bottom")            # 1초에 몇 m
```

`anchor`는 `LineCounter`, `ZoneCounter`, `Heatmap`에도 있어요. 기본은 한가운데(`"center"`)예요.

## 안 되는 것

- 세는 정확도는 찾기와 추적을 넘을 수 없어요. 놓친 것은 세지 못하고, 번호가 바뀌면 두 번 셀 수 있어요.
- 처음부터 붙어서 나타난 둘을 인식기가 하나로 찾으면 하나로 세요. 따로 보이다가 스치며 붙은 것은 추적기가 나눠서 따로 세요. 카메라를 높이 달아 위에서 내려다보면 나아져요.
- 추적기가 짐작한 자리(`visible=False`)는 세지 않아요. 선이나 구역의 경계는 물건이 잘 보이는 곳에 두세요.

API: [추적과 분석](../api/track.md)
