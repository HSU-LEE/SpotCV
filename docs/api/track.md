# 추적과 분석

<!-- docs/build_api.py가 만든 파일이에요. 직접 고치지 말고 docstring을 고치세요. -->

## `spotcv.track`

찾은 것을 화면마다 이어서 번호를 붙이고, 속도와 멈춤을 알려 줘요.

```python
tracker = Tracker()
for frame in frames:
    for t in tracker.update(detector.detect(frame), frame):
        print(t.id, t.label, t.center, t.velocity, t.steady)
```

이미 번호가 있는 것들이 스치며 한 덩어리로 찾아지면 나눠서, 다른 것에 가려지면 기다려서 번호를 지켜요.
어떤 인식기의 Detection이든 받아요. 거리와 흔들림은 모두 물건 크기에 견주기 때문에 작은 영상과 큰 영상에 같은 설정을 써요.

### `assign`

```python
assign(cost, limit: float | None = None) -> tuple[np.ndarray, np.ndarray]
```

값의 합이 가장 작은 짝짓기. (행 번호, 열 번호)를 행 순서로 돌려줘요. 행과 열의 수가 달라도 돼요.

limit을 주면 짝을 안 짓는 값이 limit이라고 보고, 그보다 비싼 짝은 비워 둬요. 값에 inf가 있으면 limit이 필요해요.

### `Track`

```python
Track(id: int | None, label: str, detection: Detection, center: tuple[float, float], velocity: tuple[float, float] = (0.0, 0.0), age: float = 0.0, hits: int = 1, missed: int = 0, visible: bool = True, steady: bool = False, history: deque = <factory>, _unseen: float = 0.0, _behind: float = 0.0, _whole: _Seen | None = None, _size: float = 1.0, _var: tuple = (0.0, 0.0, 0.0), _look: np.ndarray | None = None, _names: deque = <factory>) -> None
```

이어서 따라가는 것 하나의 이번 화면 모습. 다음 update()가 고치지 않으니 화면마다 모아 두어도 돼요. 같은 것은 id로 알아봐요.

### `Tracker`

```python
Tracker(min_hits: int = 2, lost_sec: float = 1.0, new_score: float = 0.5, still_px: float | None = None, window_sec: float = 1.0, need: int = 3, fps: float | None = None)
```

화면마다 update()에 찾은 것을 넣으면, 따라가고 있는 Track 목록을 돌려줘요.

min_hits: 화면마다 이어서 이만큼 보여야 알려 줘요. 한 장짜리 사진에는 1을 쓰세요.
lost_sec: 이만큼 안 보이면 지워요. 다른 것에 가려진 동안은 세지 않지만, 그래도 세 배가 지나면 지워요. new_score: 이보다 점수가 낮으면 이미 있는 것을 이어 가는 데만 써요.
still_px: 멈춘 것으로 보는 흔들림. None이면 물건 크기의 10%예요.
window_sec, need: 멈췄다고 하려면 최근 window_sec초 안에 need번 이상, 그 시간의 절반이 넘게 제자리에서 보여야 해요.
fps: 화면 간격이 일정하면 적어요. Pipeline.run()도 source의 시각 대신 이것을 써요.
    적지 않고 update()에 now도 주지 않으면 실제 시계를 봐요. 파일이나 배열을 돌릴 때는 둘 가운데 하나를 꼭 주세요.

- **`.reset()`**

  따라가던 것을 모두 잊어요. 카메라가 움직였거나 다른 영상을 시작할 때 부르세요. 번호는 이어서 붙여요.

- **`.update(detections, image=None, now: float | None = None) -> list[Track]`**

  이번 화면에서 찾은 것을 넣어요. 잠깐 안 보이는 것도 visible=False로 함께, 번호 순서로 돌려줘요.

  움직임이나 색처럼 붙은 것을 한 덩어리로 찾는 인식기도 있어요. 따로 따라가던 것들이 붙었으면 덩어리를 나눠서 번호를 지켜요.
  처음부터 붙어서 나타난 것은 갈라질 때까지 하나로 봐요.

  image: 찾은 것과 같은 그림. 주면 색도 견주어서, 만나거나 가려진 뒤에 더 잘 이어 가요.
  now: 이 화면의 시각(초). 앞보다 크지 않으면 보통의 화면 간격만큼 지난 것으로 봐요.

## `spotcv.analytics`

추적 결과로 세고 재기: 선을 건넌 수, 구역에 머문 시간, 자주 지나는 곳, 속도.

```python
door = LineCounter((0, 300), (640, 300))
for frame in Pipeline("motion", tracker=Tracker()).run("video.mp4"):
    for event in door.update(frame.tracks):
        print(event.kind, event.label)
print(door.count_in, door.count_out)
```

update()에는 추적기가 준 목록을 그대로 넣으면 돼요. id가 있는 Detection도 받아요.
잠깐 안 보여서 추적기가 짐작한 자리(visible이 False)는 세는 데 쓰지 않아요.
anchor는 물건의 어디로 판단할지예요. "center"는 한가운데, "bottom"은 상자 아래 변의 가운데(바닥에 선 사람이나 차)예요.

### `Event`

```python
Event(kind: str, id: int, label: str, point: tuple[float, float], zone: str = , dwell: float | None = None) -> None
```

방금 일어난 일 하나

- **`.to_dict() -> dict`**

### `LineCounter`

```python
LineCounter(start, end, anchor: str = center)
```

선분을 건넌 것을 방향과 이름별로 세요.

```python
door = LineCounter((0, 300), (640, 300))
events = door.update(tracks)
door.count_in, door.count_out, door.counts      # 3, 1, {"컵": {"in": 3, "out": 1}}
```

start에 서서 end를 볼 때 왼쪽에서 오른쪽으로 건너면 "in"이에요. 화면 왼쪽에서 오른쪽으로 그은 선이면 위에서 아래예요.
draw()의 화살표가 "in" 방향이에요. 선 위에서 떠는 것은 세지 않으려고, 물건 크기의 15%만큼 선을 벗어나야 건넌 것으로 봐요.
처음부터 선에 걸쳐 나타난 것은 어느 쪽에서 왔는지 몰라서, 한 번 벗어난 다음부터 세요.

- **`.reset()`**

  센 것과 본 것을 모두 잊어요.

- **`.count_in`** 
- **`.count_out`** 
- **`.update(tracks) -> list[Event]`**

  이번 화면의 추적 결과를 넣고, 방금 건넌 것을 받아요.

- **`.draw(image) -> np.ndarray`**

  선, 들어오는 방향, 지금까지 센 수를 그린 새 그림

- **`.to_dict() -> dict`**

### `Zone`

```python
Zone(polygon, name: str = zone)
```

이름 붙인 다각형 구역. 오목해도 돼요.

zone = Zone([(0, 0), (200, 0), (200, 150), (0, 150)], "입구")
(50, 40) in zone        # True

- **`.distance(point) -> float`**

  둘레까지의 거리(px). 안쪽이면 +, 바깥쪽이면 -

### `ZoneCounter`

```python
ZoneCounter(zone, name: str = zone, anchor: str = center, lost_after: float = 2.0)
```

구역 하나에 누가 있는지, 몇이 드나들었는지, 얼마나 머물렀는지. 구역이 여럿이면 하나씩 만드세요.

```python
gate = ZoneCounter(Zone(polygon, "입구"))
for event in gate.update(tracks, now=frame.time): ...   # "enter", "leave"
gate.inside, gate.dwell                                 # {3: "컵"}, {3: 12.4}
```

경계에서 떠는 것이 여러 번 세어지지 않도록, 물건 크기의 30%만큼 벗어나야 나간 것으로 봐요.
추적기가 가려진 것을 기다리는 동안(visible이 False)에는 아직 안에 있는 것으로 봐요. 추적기가 준 목록에도 없고 lost_after초 넘게
안 보였으면 마지막으로 본 때에 나간 것으로 쳐요. 다시 나타나면 새로 들어온 것이에요.

- **`.reset()`**

  센 것과 안에 있는 것을 모두 잊어요.

- **`.inside`** 지금 안에 있는 것. {번호: 이름}
- **`.dwell`** 지금 안에 있는 것이 머문 시간. {번호: 초}
- **`.mean_dwell`** 이미 나간 것들이 평균 몇 초 머물렀는지. 나간 것이 없으면 None
- **`.update(tracks, now: float | None = None) -> list[Event]`**

  now는 초예요. 카메라면 비워 두고, 파일이면 영상의 시각을 주세요.

- **`.draw(image) -> np.ndarray`**

  구역(누가 있으면 초록), 지금 수와 드나든 수를 그린 새 그림

- **`.to_dict() -> dict`**

### `Heatmap`

```python
Heatmap(size, anchor: str = center)
```

물건이 자주, 오래 있던 곳일수록 뜨거워지는 지도.

heat = Heatmap((640, 480))      # (너비, 높이)
heat.update(tracks)
cv2.imwrite("heat.png", heat.draw(image))

- **`.reset()`**


- **`.values`** (높이, 너비) 배열. 가장 뜨거운 곳이 1, 아무것도 없던 곳이 0
- **`.peak`** 가장 뜨거운 자리 (x, y). 아직 아무것도 못 봤으면 None
- **`.update(tracks)`**

  보이는 물건마다 그 크기만큼 부드럽게 열을 더해요.

- **`.image() -> np.ndarray`**

  검은 바탕에 지도만 그린 그림

- **`.draw(image, opacity: float = 0.7) -> np.ndarray`**

  그림 위에 지도를 덧그린 새 그림. 그림 크기가 다르면 지도를 맞춰 늘려요.

- **`.to_dict() -> dict`**

### `SpeedMeter`

```python
SpeedMeter(plane_map=None, unit: str | None = None, window: float = 0.5, anchor: str = center)
```

떨림을 걸러 낸 속도. 최근 window초의 자리에 곧은 선을 맞춰서 재요.

```python
meter = SpeedMeter()                        # 1초에 몇 px
meter = SpeedMeter(floor, unit="cm")        # floor: 실제 좌표를 cm로 준 geometry.PlaneMap
speeds = meter.update(tracks, now=t)        # {번호: 속도}
```

바닥에서 재면 anchor="bottom"이 맞아요. window의 절반만큼 지켜보기 전에는 속도를 말하지 않아요.

- **`.reset()`**


- **`.speeds`** 지금 보이는 것의 속도. {번호: 1초에 몇 unit}
- **`.velocity(id) -> tuple[float, float] | None`**

  방향까지 담은 속도 (vx, vy). 아직 모르면 None

- **`.update(tracks, now: float | None = None) -> dict[int, float]`**

  now는 초예요. 카메라면 비워 두고, 파일이면 영상의 시각을 주세요.

- **`.draw(image) -> np.ndarray`**

  물건마다 속도를 적은 새 그림

- **`.to_dict() -> dict`**
