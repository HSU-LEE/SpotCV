"""추적 결과로 세고 재기: 선을 건넌 수, 구역에 머문 시간, 자주 지나는 곳, 속도.

    door = LineCounter((0, 300), (640, 300))
    for frame in Pipeline("motion", tracker=Tracker()).run("video.mp4"):
        for event in door.update(frame.tracks):
            print(event.kind, event.label)
    print(door.count_in, door.count_out)

update()에는 추적기가 준 목록을 그대로 넣으면 돼요. id가 있는 Detection도 받아요.
잠깐 안 보여서 추적기가 짐작한 자리(visible이 False)는 세는 데 쓰지 않아요.
anchor는 물건의 어디로 판단할지예요. "center"는 한가운데, "bottom"은 상자 아래 변의 가운데(바닥에 선 사람이나 차)예요.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .image import as_bgr
from .types import Detection

__all__ = ["Event", "LineCounter", "Zone", "ZoneCounter", "Heatmap", "SpeedMeter"]

JITTER = 0.15           # 물건 크기(넓이의 제곱근)의 이만큼은 가만히 있어도 떨릴 수 있다고 봐요.
MAX_IDS = 10000         # 기억하는 번호의 수. 넘으면 가장 오래 안 보인 것부터 잊어요.
HEAT_SPREAD = 0.25      # 열지도에서 물건 하나가 퍼지는 정도(시그마), 상자 변의 배수
HEAT_OPACITY = 0.7      # 가장 뜨거운 곳을 덧그리는 진하기
HEAT_FULL = 0.25        # 가장 뜨거운 곳의 이 비율부터는 같은 진하기로 그려요.
GREEN, ORANGE, WHITE, BLACK = (80, 200, 60), (0, 140, 255), (255, 255, 255), (0, 0, 0)


@dataclass(frozen=True)
class Event:
    """방금 일어난 일 하나"""
    kind: str                       # 선: "in", "out". 구역: "enter", "leave"
    id: int
    label: str
    point: tuple[float, float]      # 일어난 자리(px)
    zone: str = ""                  # 구역 이름
    dwell: float | None = None      # "leave"일 때 머문 시간(초)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "id": self.id, "label": self.label, "point": [round(v, 2) for v in self.point],
                "zone": self.zone, "dwell": None if self.dwell is None else round(self.dwell, 3)}


# ---------------------------------------------------------------- 선
class LineCounter:
    """선분을 건넌 것을 방향과 이름별로 세요.

        door = LineCounter((0, 300), (640, 300))
        events = door.update(tracks)
        door.count_in, door.count_out, door.counts      # 3, 1, {"컵": {"in": 3, "out": 1}}

    start에 서서 end를 볼 때 왼쪽에서 오른쪽으로 건너면 "in"이에요. 화면 왼쪽에서 오른쪽으로 그은 선이면 위에서 아래예요.
    draw()의 화살표가 "in" 방향이에요. 선 위에서 떠는 것은 세지 않으려고, 물건 크기의 15%만큼 선을 벗어나야 건넌 것으로 봐요.
    처음부터 선에 걸쳐 나타난 것은 어느 쪽에서 왔는지 몰라서, 한 번 벗어난 다음부터 세요.
    """

    def __init__(self, start, end, anchor: str = "center"):
        self.start, self.end = _points([start, end], 2, "선의 두 끝")
        self.length = float(np.hypot(*(self.end - self.start)))
        if self.length < 1e-6:
            raise ValueError("선의 두 끝이 같아요. 서로 다른 두 점을 주세요")
        self.anchor = _anchor(anchor)
        self.reset()

    def reset(self):
        """센 것과 본 것을 모두 잊어요."""
        self.counts: dict[str, dict[str, int]] = {}     # {"컵": {"in": 3, "out": 1}}
        self._seen: dict = {}       # id -> [확실한 쪽, 마지막 자리, 그 뒤로 선분을 지난 횟수(방향이 부호), 마지막으로 지난 자리]

    @property
    def count_in(self) -> int:
        return sum(c["in"] for c in self.counts.values())

    @property
    def count_out(self) -> int:
        return sum(c["out"] for c in self.counts.values())

    def update(self, tracks) -> list[Event]:
        """이번 화면의 추적 결과를 넣고, 방금 건넌 것을 받아요."""
        events = []
        for t, d in _visible(tracks):
            p = np.array(_place(d, self.anchor))
            offset = self._offset(p)
            certain = 0 if abs(offset) <= JITTER * _extent(d) else 1 if offset > 0 else -1
            side, before, net, spot = self._seen.pop(t.id, (0, p, 0, None))
            step = self._crossing(before, p)
            if step:
                net, spot = net + step[0], step[1]
            if certain:
                # 선분 밖으로 돌아간 것은 net에 들어 있지 않아서, 쪽이 바뀌어도 세지 않아요.
                if side == -certain and net * certain > 0:
                    kind = "in" if certain > 0 else "out"
                    self.counts.setdefault(t.label, {"in": 0, "out": 0})[kind] += 1
                    events.append(Event(kind, t.id, t.label, spot))
                side, net = certain, 0
            _remember(self._seen, t.id, (side, p, net, spot))
        return events

    def _offset(self, p) -> float:
        """선에서 떨어진 거리. 오른쪽(in 방향)이 +"""
        (ax, ay), (bx, by) = self.start, self.end
        return ((bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)) / self.length

    def _crossing(self, a, b):
        """a에서 b로 가며 선분을 지났으면 (방향, 자리)"""
        da, db = self._offset(a), self._offset(b)
        if (da > 0) == (db > 0):
            return None
        spot = a + (b - a) * (da / (da - db))
        along = float((spot - self.start) @ (self.end - self.start)) / self.length ** 2
        return (1 if db > 0 else -1, (float(spot[0]), float(spot[1]))) if 0 <= along <= 1 else None

    def draw(self, image) -> np.ndarray:
        """선, 들어오는 방향, 지금까지 센 수를 그린 새 그림"""
        out, k = _canvas(image)
        middle, normal = (self.start + self.end) / 2, np.array([self.start[1] - self.end[1], self.end[0] - self.start[0]]) / self.length
        cv2.line(out, _px(self.start), _px(self.end), ORANGE, 2 * k, cv2.LINE_AA)
        cv2.arrowedLine(out, _px(middle), _px(middle + normal * 24 * k), ORANGE, 2 * k, cv2.LINE_AA, tipLength=0.4)
        _write(out, f"IN {self.count_in}  OUT {self.count_out}", middle - normal * 14 * k, k)
        return out

    def __repr__(self):
        (ax, ay), (bx, by) = self.start, self.end
        return f"LineCounter(({ax:g}, {ay:g}), ({bx:g}, {by:g}), in={self.count_in}, out={self.count_out})"

    def to_dict(self) -> dict:
        return {"start": self.start.tolist(), "end": self.end.tolist(), "in": self.count_in, "out": self.count_out,
                "counts": {label: dict(c) for label, c in self.counts.items()}}


# ---------------------------------------------------------------- 구역
class Zone:
    """이름 붙인 다각형 구역. 오목해도 돼요.

        zone = Zone([(0, 0), (200, 0), (200, 150), (0, 150)], "입구")
        (50, 40) in zone        # True
    """

    def __init__(self, polygon, name: str = "zone"):
        self.polygon = _points(polygon, 3, "구역의 꼭짓점")
        self.name = str(name)
        self._contour = self.polygon.astype(np.float32)
        if cv2.contourArea(self._contour) <= 0:
            raise ValueError("구역의 넓이가 0이에요. 한 줄로 늘어서지 않은 꼭짓점을 차례대로 주세요")

    def distance(self, point) -> float:
        """둘레까지의 거리(px). 안쪽이면 +, 바깥쪽이면 -"""
        return float(cv2.pointPolygonTest(self._contour, (float(point[0]), float(point[1])), True))

    def __contains__(self, point) -> bool:
        return self.distance(point) >= 0

    def __repr__(self):
        return f"Zone({self.name!r}, 꼭짓점 {len(self.polygon)}개)"


class ZoneCounter:
    """구역 하나에 누가 있는지, 몇이 드나들었는지, 얼마나 머물렀는지. 구역이 여럿이면 하나씩 만드세요.

        gate = ZoneCounter(Zone(polygon, "입구"))
        for event in gate.update(tracks, now=frame.time): ...   # "enter", "leave"
        gate.inside, gate.dwell                                 # {3: "컵"}, {3: 12.4}

    경계에서 떠는 것이 여러 번 세어지지 않도록, 물건 크기의 30%만큼 벗어나야 나간 것으로 봐요.
    추적기가 가려진 것을 기다리는 동안(visible이 False)에는 아직 안에 있는 것으로 봐요. 추적기가 준 목록에도 없고 lost_after초 넘게
    안 보였으면 마지막으로 본 때에 나간 것으로 쳐요. 다시 나타나면 새로 들어온 것이에요.
    """

    def __init__(self, zone, name: str = "zone", anchor: str = "center", lost_after: float = 2.0):
        self.zone = zone if isinstance(zone, Zone) else Zone(zone, name)
        self.anchor = _anchor(anchor)
        self.lost_after = _finite(lost_after, "lost_after")
        if self.lost_after < 0:
            raise ValueError("lost_after는 0초 이상이어야 해요")
        self.reset()

    def reset(self):
        """센 것과 안에 있는 것을 모두 잊어요."""
        self.entered = self.left = 0
        self.counts: dict[str, int] = {}        # 이름별로 들어온 횟수
        self._inside: dict = {}                 # id -> _Visit
        self._now, self._stayed = None, 0.0

    @property
    def inside(self) -> dict[int, str]:
        """지금 안에 있는 것. {번호: 이름}"""
        return {i: v.label for i, v in self._inside.items()}

    @property
    def dwell(self) -> dict[int, float]:
        """지금 안에 있는 것이 머문 시간. {번호: 초}"""
        return {i: self._now - v.since for i, v in self._inside.items()}

    @property
    def mean_dwell(self) -> float | None:
        """이미 나간 것들이 평균 몇 초 머물렀는지. 나간 것이 없으면 None"""
        return self._stayed / self.left if self.left else None

    def update(self, tracks, now: float | None = None) -> list[Event]:
        """now는 초예요. 카메라면 비워 두고, 파일이면 영상의 시각을 주세요."""
        self._now = now = _clock(now, self._now)
        events, tracks = [], list(tracks)
        for t, d in _visible(tracks):
            point = _place(d, self.anchor)
            distance = self.zone.distance(point)
            visit = self._inside.get(t.id)
            if visit is None:
                if distance >= 0:
                    self._inside[t.id] = _Visit(t.label, now, now, point)
                    self.entered += 1
                    self.counts[t.label] = self.counts.get(t.label, 0) + 1
                    events.append(Event("enter", t.id, t.label, point, self.zone.name))
                continue
            visit.label, visit.seen, visit.point = t.label, now, point
            if distance >= 0:
                visit.out_since = None
            elif visit.out_since is None:
                visit.out_since = now
            if distance < -2 * JITTER * _extent(d):
                events.append(self._leave(t.id, visit.out_since))
        waiting = {t.id for t in tracks}
        for i, v in list(self._inside.items()):
            if i not in waiting and now - v.seen > self.lost_after:
                events.append(self._leave(i, v.seen if v.out_since is None else v.out_since))
        return events

    def _leave(self, i, when) -> Event:
        visit = self._inside.pop(i)
        stayed = when - visit.since
        self.left += 1
        self._stayed += stayed
        return Event("leave", i, visit.label, visit.point, self.zone.name, stayed)

    def draw(self, image) -> np.ndarray:
        """구역(누가 있으면 초록), 지금 수와 드나든 수를 그린 새 그림"""
        out, k = _canvas(image)
        color, contour = GREEN if self._inside else ORANGE, [np.array([_px(p) for p in self.zone.polygon], np.int32)]
        fill = out.copy()
        cv2.fillPoly(fill, contour, color)
        cv2.addWeighted(fill, 0.25, out, 0.75, 0, dst=out)
        cv2.polylines(out, contour, True, color, 2 * k, cv2.LINE_AA)
        for i, seconds in self.dwell.items():
            _write(out, f"#{i} {seconds:.1f}s", self._inside[i].point, k)
        _write(out, f"NOW {len(self._inside)}  IN {self.entered}  OUT {self.left}", self.zone.polygon.min(axis=0) + (0, -8 * k), k)
        return out

    def __repr__(self):
        return f"ZoneCounter({self.zone.name!r}, 안에 {len(self._inside)}, entered={self.entered}, left={self.left})"

    def to_dict(self) -> dict:
        return {"name": self.zone.name, "polygon": self.zone.polygon.tolist(), "entered": self.entered, "left": self.left,
                "counts": dict(self.counts), "mean_dwell": None if self.mean_dwell is None else round(self.mean_dwell, 3),
                "inside": [{"id": i, "label": self._inside[i].label, "dwell": round(s, 3)} for i, s in self.dwell.items()]}


@dataclass
class _Visit:
    label: str
    since: float
    seen: float
    point: tuple
    out_since: float | None = None      # 구역 밖으로 처음 벗어난 때


# ---------------------------------------------------------------- 열지도
class Heatmap:
    """물건이 자주, 오래 있던 곳일수록 뜨거워지는 지도.

        heat = Heatmap((640, 480))      # (너비, 높이)
        heat.update(tracks)
        cv2.imwrite("heat.png", heat.draw(image))
    """

    def __init__(self, size, anchor: str = "center"):
        if len(size) != 2 or not all(int(v) == v and v > 0 for v in size):
            raise ValueError(f"size는 (너비, 높이)예요. 그림이 있으면 (image.shape[1], image.shape[0])를 주세요: {tuple(size)}")
        self.size = int(size[0]), int(size[1])
        self.anchor = _anchor(anchor)
        self.reset()

    def reset(self):
        self.updates = 0
        self._heat = np.zeros((self.size[1], self.size[0]))

    @property
    def values(self) -> np.ndarray:
        """(높이, 너비) 배열. 가장 뜨거운 곳이 1, 아무것도 없던 곳이 0"""
        top = self._heat.max()
        return self._heat / top if top > 0 else self._heat.copy()

    @property
    def peak(self) -> tuple[int, int] | None:
        """가장 뜨거운 자리 (x, y). 아직 아무것도 못 봤으면 None"""
        y, x = np.unravel_index(self._heat.argmax(), self._heat.shape)
        return (int(x), int(y)) if self._heat[y, x] > 0 else None

    def update(self, tracks):
        """보이는 물건마다 그 크기만큼 부드럽게 열을 더해요."""
        self.updates += 1
        for _, d in _visible(tracks):
            (cx, cy), (_, _, w, h) = _place(d, self.anchor), d.box
            x, gx = _bell(cx, w, self.size[0])
            y, gy = _bell(cy, h, self.size[1])
            self._heat[y, x] += gy[:, None] * gx

    def image(self) -> np.ndarray:
        """검은 바탕에 지도만 그린 그림"""
        return self.draw(np.zeros((self.size[1], self.size[0], 3), np.uint8), opacity=1.0)

    def draw(self, image, opacity: float = HEAT_OPACITY) -> np.ndarray:
        """그림 위에 지도를 덧그린 새 그림. 그림 크기가 다르면 지도를 맞춰 늘려요."""
        out = as_bgr(image)
        heat = self.values.astype(np.float32)
        if heat.shape != out.shape[:2]:
            heat = cv2.resize(heat, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_LINEAR)
        color = cv2.applyColorMap(np.rint(heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
        alpha = np.minimum(heat / HEAT_FULL, 1) * float(np.clip(opacity, 0, 1))
        return cv2.blendLinear(color, out, alpha, 1 - alpha)

    def to_dict(self) -> dict:
        return {"size": list(self.size), "updates": self.updates, "peak": None if self.peak is None else list(self.peak)}


def _bell(center, side, limit):
    """한 축의 종 모양과 그것이 놓일 자리"""
    sigma = max(1.0, side * HEAT_SPREAD)
    lo, hi = (int(np.clip(v, 0, limit)) for v in (math.floor(center - 3 * sigma), math.ceil(center + 3 * sigma) + 1))
    return slice(lo, hi), np.exp(-0.5 * ((np.arange(lo, hi) - center) / sigma) ** 2)


# ---------------------------------------------------------------- 속도
class SpeedMeter:
    """떨림을 걸러 낸 속도. 최근 window초의 자리에 곧은 선을 맞춰서 재요.

        meter = SpeedMeter()                        # 1초에 몇 px
        meter = SpeedMeter(floor, unit="cm")        # floor: 실제 좌표를 cm로 준 geometry.PlaneMap
        speeds = meter.update(tracks, now=t)        # {번호: 속도}

    바닥에서 재면 anchor="bottom"이 맞아요. window의 절반만큼 지켜보기 전에는 속도를 말하지 않아요.
    """

    def __init__(self, plane_map=None, unit: str | None = None, window: float = 0.5, anchor: str = "center"):
        if plane_map is not None and not callable(getattr(plane_map, "to_world", None)):
            raise TypeError(f"plane_map에는 geometry.PlaneMap을 주세요: {plane_map!r}")
        self.plane_map = plane_map
        self.unit = unit or ("px" if plane_map is None else "unit")
        self.window = _finite(window, "window")
        if self.window <= 0:
            raise ValueError("window는 0초보다 길어야 해요")
        self.anchor = _anchor(anchor)
        self.reset()

    def reset(self):
        self._now, self._paths, self._velocity, self._spots = None, {}, {}, {}

    @property
    def speeds(self) -> dict[int, float]:
        """지금 보이는 것의 속도. {번호: 1초에 몇 unit}"""
        return {i: math.hypot(*v) for i, v in self._velocity.items()}

    def velocity(self, id) -> tuple[float, float] | None:
        """방향까지 담은 속도 (vx, vy). 아직 모르면 None"""
        return self._velocity.get(id)

    def update(self, tracks, now: float | None = None) -> dict[int, float]:
        """now는 초예요. 카메라면 비워 두고, 파일이면 영상의 시각을 주세요."""
        self._now = now = _clock(now, self._now)
        self._velocity, self._spots = {}, {}
        for t, d in _visible(tracks):
            spot = _place(d, self.anchor)
            path = self._paths.pop(t.id, None) or deque()
            _remember(self._paths, t.id, path)
            x, y = spot if self.plane_map is None else map(float, self.plane_map.to_world(spot))
            if not (math.isfinite(x) and math.isfinite(y)):         # 지평선 너머처럼 바닥에 없는 자리
                continue
            if path and path[-1][0] == now:
                path.pop()
            path.append((now, x, y))
            # 앞의 것은 window보다 오래됐거나, 오래 안 보이기 전의 것이면 버려요. 화면이 드문드문 와도 둘은 남겨요.
            while len(path) > 2 and (now - path[1][0] >= self.window or path[1][0] - path[0][0] > self.window):
                path.popleft()
            if now - path[0][0] >= self.window / 2:
                a = np.array(path)
                a -= a.mean(axis=0)
                vx, vy = a[:, 0] @ a[:, 1:] / (a[:, 0] @ a[:, 0])
                self._velocity[t.id], self._spots[t.id] = (float(vx), float(vy)), spot
        return self.speeds

    def draw(self, image) -> np.ndarray:
        """물건마다 속도를 적은 새 그림"""
        out, k = _canvas(image)
        for i, speed in self.speeds.items():
            cv2.circle(out, _px(self._spots[i]), 3 * k, GREEN, -1, cv2.LINE_AA)
            _write(out, f"#{i} {speed:.1f} {self.unit}/s", np.add(self._spots[i], (6 * k, -6 * k)), k)
        return out

    def to_dict(self) -> dict:
        return {"unit": self.unit, "speeds": {str(i): round(v, 3) for i, v in self.speeds.items()}}


# ---------------------------------------------------------------- 함께 쓰는 것
def _visible(tracks):
    """(추적, Detection)을 하나씩. 지금 보이는 것만"""
    for t in tracks:
        d = getattr(t, "detection", t)
        if not isinstance(d, Detection):
            raise TypeError(f"추적 결과가 아니에요: {t!r}. Tracker.update()가 준 목록을 넣으세요")
        if t.id is None:
            raise ValueError("id가 없는 결과예요. 먼저 Tracker.update()로 번호를 붙이세요")
        if getattr(t, "visible", True):
            yield t, d


def _place(d: Detection, anchor) -> tuple[float, float]:
    if anchor == "center":
        return d.center
    x, y, w, h = d.box
    return x + w / 2, y + h


def _extent(d: Detection) -> float:
    return math.sqrt(d.box[2] * d.box[3])


def _remember(book: dict, key, value):
    """맨 뒤에 넣고, 너무 많아지면 맨 앞(가장 오래 안 본 것)을 버려요."""
    book[key] = value
    if len(book) > MAX_IDS:
        del book[next(iter(book))]


def _clock(now, before) -> float:
    now = time.monotonic() if now is None else _finite(now, "now")
    if before is not None and now < before:
        raise ValueError(f"시간이 거꾸로 갔어요: {before:.3f}초 다음에 {now:.3f}초. 영상을 처음부터 다시 보면 reset()을 부르세요")
    return now


def _finite(value, name) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name}은(는) 유한한 수여야 해요: {value}")
    return float(value)


def _points(points, least, what) -> np.ndarray:
    a = np.array(points, float)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < least or not np.isfinite(a).all():
        raise ValueError(f"{what}은(는) (x, y)가 {least}개 이상이고 모두 유한한 수여야 해요")
    return a


def _anchor(anchor) -> str:
    if anchor not in ("center", "bottom"):
        raise ValueError(f"anchor는 'center'나 'bottom'이에요: {anchor!r}")
    return anchor


def _canvas(image):
    """(그려도 되는 그림, 굵기 배율)"""
    out = as_bgr(image).copy()
    return out, max(1, round(min(out.shape[:2]) / 480))


def _px(p) -> tuple[int, int]:
    x, y = np.clip(np.rint(p), -30000, 30000)       # 그림 밖 멀리 있는 점도 cv2가 받게
    return int(x), int(y)


def _write(out, text, at, k):
    """검은 바탕에 흰 글자. 그림 밖으로 나가지 않게 당겨요. cv2는 한글을 못 써서 숫자와 영어만 적어요."""
    (w, h), below = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, k)
    pad = 3 * k
    x = int(np.clip(_px(at)[0], pad, max(pad, out.shape[1] - w - pad)))
    y = int(np.clip(_px(at)[1], h + pad, max(h + pad, out.shape[0] - below - pad)))
    cv2.rectangle(out, (x - pad, y - h - pad), (x + w + pad, y + below), BLACK, -1)
    cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, WHITE, k, cv2.LINE_AA)
