"""찾은 것을 화면마다 이어서 번호를 붙이고, 속도와 멈춤을 알려 줘요.

    tracker = Tracker()
    for frame in frames:
        for t in tracker.update(detector.detect(frame), frame):
            print(t.id, t.label, t.center, t.velocity, t.steady)

이미 번호가 있는 것들이 스치며 한 덩어리로 찾아지면 나눠서, 다른 것에 가려지면 기다려서 번호를 지켜요.
어떤 인식기의 Detection이든 받아요. 거리와 흔들림은 모두 물건 크기에 견주기 때문에 작은 영상과 큰 영상에 같은 설정을 써요.
"""
from __future__ import annotations

import copy
import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .image import as_bgr
from .types import Detection

__all__ = ["assign", "Track", "Tracker"]

# --- 움직임. 길이의 단위는 물건 크기(상자 너비와 높이의 기하평균)예요.
SPOT = 0.08             # 인식기가 짚는 자리의 흔들림(표준편차)
FIRST_SPEED = 10.0      # 처음 본 물건이 가질 만한 속도(1초에 크기의 몇 배, 표준편차)
SWERVE = 2.0            # 1초 동안 속도가 저절로 달라지는 정도
FIRST = 2.0             # 두 번째로 볼 때는 아직 속도를 몰라서, 이 안이면 이어 붙여 봐요.
REACH = 3.0             # 짐작한 자리에서 이보다 멀면 언제나 다른 물건
SURPRISE = 6.0          # 벗어난 정도가 이보다 크면(5%) 움직임이 갑자기 바뀐 것으로 봐요.
BLUR = 16.0             # 두 물건이 겹쳐 하나로 보일 때, 짚은 자리의 분산을 이만큼 크게 봐요.
NEAR = 0.7              # 이 안이면 벗어난 정도가 GATE를 넘어도 이어 붙여요(인식기가 유난히 흔들릴 때).
GATE = 9.2              # 짐작한 자리에서 벗어난 정도의 한계. 자유도 2인 카이제곱의 99%
# --- 붙거나 가려진 것. 겹친 정도는 모두 상자로 재요.
APART = 0.05            # 찾은 것 하나를 추적 하나보다 여럿이 이만큼(IoU) 더 잘 설명하면 여럿이 붙은 덩어리예요.
TOGETHER = 0.6          # 단, 여럿을 합친 상자가 이만큼(IoU)은 맞아야 해요.
PULL = 0.3              # 덩어리의 끝에 맞춰 옮기는 한계(크기의 몇 배)
COVERED = 0.5           # 짐작한 자리가 다른 것에 이만큼 덮였으면 가려진 거예요.
HIDDEN = 3.0            # 가려진 동안은 lost_sec을 세지 않아요. 그래도 lost_sec의 이 배가 지나면 지워요.
# --- 짝의 값. 벗어난 정도(카이제곱)와 같은 단위라서 서로 더해요.
RESIZE = 0.15           # 크기가 이 비율(자연로그)쯤 달라지는 것은 보통이에요.
RESIZE_MAX = 6.0        # 겹치거나 가려지면 크기가 크게 달라지므로 이보다 더 따지지 않아요.
LOOK_SAME = 0.3         # 색 분포의 거리(0~1)가 이 안이면 같은 물건의 흔들림
LOOK_COST = 30.0        # 그보다 다르면 넘은 만큼 값을 더해요. 전혀 다른 색(1.0)이면 그것만으로 LIMIT을 넘어요.
UNSURE_MAX = 10.0       # 오래 안 보여 자리가 흐릿한 추적이 또렷한 추적의 짝을 빼앗지 않게 더하는 값의 한계
LIMIT = GATE + UNSURE_MAX   # 짝이 이보다 비싸면 이어 붙이지 않아요.
# --- 이름
SAME_PLACE = 0.5        # 이름이 달라도 이만큼(IoU) 겹치면 같은 물건을 다르게 부른 것일 수 있어요.
VOTES = 15              # 최근 이만큼의 이름을 보고
MAJORITY = 0.7          # 다른 이름이 이 비율을 넘으면 이름을 바꿔요.
# --- 그 밖
WEAK = 0.1              # 이보다 낮은 점수는 이어 가는 데도 쓰지 않아요.
STILL = 0.1             # 멈춘 물건이 흔들려도 되는 거리(크기의 몇 배)
USUAL_DT = 1 / 30       # 시계가 가지 않을 때 화면 사이의 시간(초). 앞에서 잰 것이 있으면 그것을 써요.
HISTORY = 300           # 기억하는 자리의 수
HUES, SATS, GRAYS = 12, 2, 6    # 색 분포의 칸: 색이 있는 픽셀은 색조와 진하기, 없는 픽셀은 밝기로 나눠요.
PATCH = 24              # 색 분포를 재기 전에 줄이는 크기(px)


def assign(cost, limit: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """값의 합이 가장 작은 짝짓기. (행 번호, 열 번호)를 행 순서로 돌려줘요. 행과 열의 수가 달라도 돼요.

    limit을 주면 짝을 안 짓는 값이 limit이라고 보고, 그보다 비싼 짝은 비워 둬요. 값에 inf가 있으면 limit이 필요해요.
    """
    cost = np.asarray(cost, float)
    if limit is not None:
        cost = np.where(cost < limit, cost - limit, 0.0)    # 0 = 짝이 없는 것과 같음
    if not np.isfinite(cost).all():
        raise ValueError("값에 inf나 nan이 있으면 limit을 함께 주세요")
    if cost.shape[0] <= cost.shape[1]:
        rows, cols = np.arange(cost.shape[0]), _shortest_paths(cost)
    else:
        cols, rows = np.arange(cost.shape[1]), _shortest_paths(cost.T)
        order = np.argsort(rows)
        rows, cols = rows[order], cols[order]
    if limit is not None:
        real = cost[rows, cols] < 0
        rows, cols = rows[real], cols[real]
    return rows, cols


def _shortest_paths(cost) -> np.ndarray:
    """행마다 짝이 된 열. 행이 열보다 많지 않아야 해요. 한 행씩 가장 짧은 길로 넣는 Jonker-Volgenant 방법이에요."""
    n, m = cost.shape
    u, v = np.zeros(n), np.zeros(m)
    row_of, col_of = np.full(m, -1), np.full(n, -1)
    for start in range(n):
        far, before = np.full(m, np.inf), np.full(m, -1)
        done, visited = np.zeros(m, bool), []
        row, low = start, 0.0
        while True:
            visited.append(row)
            d = low + cost[row] - u[row] - v
            better = ~done & (d < far)
            far[better], before[better] = d[better], row
            col = int(np.argmin(np.where(done, np.inf, far)))
            low = far[col]
            done[col] = True
            if row_of[col] < 0:
                break
            row = row_of[col]
        u[start] += low
        others = np.array(visited[1:], int)
        u[others] += low - far[col_of[others]]
        v[done] -= low - far[done]
        while True:             # 찾은 길을 거슬러 가며 짝을 바꿔요.
            row = before[col]
            row_of[col] = row
            col_of[row], col = col, col_of[row]
            if row == start:
                break
    return col_of


@dataclass(eq=False)
class Track:
    """이어서 따라가는 것 하나의 이번 화면 모습. 다음 update()가 고치지 않으니 화면마다 모아 두어도 돼요. 같은 것은 id로 알아봐요."""
    id: int | None                      # 다시 쓰지 않는 번호. 보고하기 전에는 None
    label: str                          # 이름. 가끔 다르게 불려도 흔들리지 않아요.
    detection: Detection                # 마지막으로 본 것. id가 붙은 사본이에요. 다른 것과 붙은 덩어리에서 나눈 것이면 data["merged"]가 True예요.
    center: tuple[float, float]         # 지금 있을 자리(px). 안 보이는 동안에는 짐작이에요.
    velocity: tuple[float, float] = (0.0, 0.0)      # 1초에 움직이는 px (x, y)
    age: float = 0.0                    # 처음 본 뒤로 지난 시간(초)
    hits: int = 1                       # 본 횟수
    missed: int = 0                     # 이어서 못 본 화면 수
    visible: bool = True                # 이번 화면에서 보였는지
    steady: bool = False                # 여러 번 보였고 제자리에 멈춰 있는지
    history: deque = field(default_factory=lambda: deque(maxlen=HISTORY))      # 본 것마다 (추적기의 시각(초), (x, y))
    _unseen: float = 0.0                # 마지막으로 본 뒤로 지난 시간(초)
    _behind: float = 0.0                # 그 가운데 다른 것에 가려져 있던 시간
    _whole: _Seen | None = None         # 혼자 온전히 보였을 때의 모습
    _size: float = 1.0
    _var: tuple = (0.0, 0.0, 0.0)       # 자리, 자리와 속도, 속도의 분산. x와 y가 같아요.
    _look: np.ndarray | None = None
    _names: deque = field(default_factory=lambda: deque(maxlen=VOTES))

    def __repr__(self):
        x, y = self.center
        state = ("" if self.visible else ", 안 보임") + (", 멈춤" if self.steady else "")
        return f"Track({self.id}, {self.label!r}, center=({x:.0f}, {y:.0f}){state})"

    def _snapshot(self) -> "Track":
        t = copy.copy(self)
        t.history = self.history.copy()
        return t

    def _box(self):
        """온전한 모습을 지금 자리로 옮긴 상자 (x0, y0, x1, y1)"""
        (x0, y0, x1, y1), (ax, ay), (bx, by) = self._whole.corners, self._whole.center, self.center
        return x0 + bx - ax, y0 + by - ay, x1 + bx - ax, y1 + by - ay

    # ---- 등속 칼만 필터
    def _predict(self, dt):
        p, c, s = self._var
        q = (SWERVE * self._size) ** 2
        self._var = p + 2 * dt * c + dt * dt * s + q * dt ** 3 / 3, c + dt * s + q * dt * dt / 2, s + q * dt
        self.center = self.center[0] + dt * self.velocity[0], self.center[1] + dt * self.velocity[1]

    def _correct(self, seen, dt, shared):
        p, c, s = self._var
        off = seen[0] - self.center[0], seen[1] - self.center[1]
        square = off[0] ** 2 + off[1] ** 2
        spot = _spot(self._size) * (BLUR if shared else 1)
        if square > SURPRISE * (p + spot) and not shared:     # 튕기거나 급히 돌아섰어요. 속도가 갑자기 달라진 만큼 앞의 짐작을 덜 믿어요.
            p, c, s = p + square / 2, c + square / 2 / dt, s + square / 2 / dt ** 2
        total = p + spot
        k, kv = p / total, c / total
        self.center = self.center[0] + k * off[0], self.center[1] + k * off[1]
        self.velocity = self.velocity[0] + kv * off[0], self.velocity[1] + kv * off[1]
        self._var = (1 - k) * p, (1 - k) * c, s - kv * c


@dataclass(eq=False)
class _Seen:
    """이번 화면에서 찾은 것 하나와, 짝지을 때 쓰는 값"""
    detection: Detection
    center: tuple
    size: float
    corners: tuple                      # 상자 (x0, y0, x1, y1)
    look: np.ndarray | None = None

    @property
    def name(self):
        return self.detection.kind, self.detection.label


class Tracker:
    """화면마다 update()에 찾은 것을 넣으면, 따라가고 있는 Track 목록을 돌려줘요."""

    def __init__(self, min_hits: int = 2, lost_sec: float = 1.0, new_score: float = 0.5, still_px: float | None = None,
                 window_sec: float = 1.0, need: int = 3, fps: float | None = None):
        """min_hits: 화면마다 이어서 이만큼 보여야 알려 줘요. 한 장짜리 사진에는 1을 쓰세요.
        lost_sec: 이만큼 안 보이면 지워요. 다른 것에 가려진 동안은 세지 않지만, 그래도 세 배가 지나면 지워요. new_score: 이보다 점수가 낮으면 이미 있는 것을 이어 가는 데만 써요.
        still_px: 멈춘 것으로 보는 흔들림. None이면 물건 크기의 10%예요.
        window_sec, need: 멈췄다고 하려면 최근 window_sec초 안에 need번 이상, 그 시간의 절반이 넘게 제자리에서 보여야 해요.
        fps: 화면 간격이 일정하면 적어요. Pipeline.run()도 source의 시각 대신 이것을 써요.
            적지 않고 update()에 now도 주지 않으면 실제 시계를 봐요. 파일이나 배열을 돌릴 때는 둘 가운데 하나를 꼭 주세요.
        """
        if min_hits < 1 or need < 2:
            raise ValueError("min_hits는 1 이상, need는 2 이상이어야 해요")
        if not lost_sec >= 0 or not window_sec > 0 or (still_px is not None and not still_px >= 0) or (fps is not None and not fps > 0):
            raise ValueError("lost_sec과 still_px는 0 이상, window_sec과 fps는 0보다 커야 해요")
        self.min_hits, self.lost_sec, self.new_score, self.still_px = min_hits, lost_sec, new_score, still_px
        self.window_sec, self.need, self.fps = window_sec, need, fps
        self._next = 1
        self.reset()

    def reset(self):
        """따라가던 것을 모두 잊어요. 카메라가 움직였거나 다른 영상을 시작할 때 부르세요. 번호는 이어서 붙여요."""
        self._tracks: list[Track] = []
        self._clock, self._last = 0.0, None     # 추적기의 시각은 거꾸로 가지 않아요.
        self._dt = 1 / self.fps if self.fps else USUAL_DT

    def update(self, detections, image=None, now: float | None = None) -> list[Track]:
        """이번 화면에서 찾은 것을 넣어요. 잠깐 안 보이는 것도 visible=False로 함께, 번호 순서로 돌려줘요.

        움직임이나 색처럼 붙은 것을 한 덩어리로 찾는 인식기도 있어요. 따로 따라가던 것들이 붙었으면 덩어리를 나눠서 번호를 지켜요.
        처음부터 붙어서 나타난 것은 갈라질 때까지 하나로 봐요.

        image: 찾은 것과 같은 그림. 주면 색도 견주어서, 만나거나 가려진 뒤에 더 잘 이어 가요.
        now: 이 화면의 시각(초). 앞보다 크지 않으면 보통의 화면 간격만큼 지난 것으로 봐요.
        """
        dt = self._elapsed(now)
        for t in self._tracks:
            t._predict(dt)
            t.age += dt
            t._unseen += dt
        seen = [_see(d) for d in detections if d.score >= WEAK]
        if image is not None and seen:
            bgr = as_bgr(image)
            for s in seen:
                s.look = _look(bgr, s.detection)

        strong = [s for s in seen if s.detection.score >= self.new_score]
        weak = [s for s in seen if s.detection.score < self.new_score]
        rest, strong = self._divide(self._tracks, strong)
        rest, strong = self._match(rest, strong, _cost)
        rest, weak = self._match(rest, weak, _cost)
        rest, strong = self._match(rest, strong, _renamed)
        for t in rest:
            t.visible, t.missed = False, t.missed + 1
        if rest and seen:
            for i in np.flatnonzero((_overlaps([t._box() for t in rest], [s.corners for s in seen])[0] >= COVERED).any(axis=1)):
                rest[i]._behind += self._dt
        self._tracks = [t for t in self._tracks if t.visible or (
            t.id is not None and t._unseen - t._behind <= self.lost_sec and t._unseen <= HIDDEN * self.lost_sec)]
        self._tracks += [self._start(s) for s in strong]
        for t in self._tracks:
            if t.id is None and t.hits >= self.min_hits:
                t.id, self._next = self._next, self._next + 1
            t.detection.id = t.id
            t.steady = self._is_steady(t)
        return sorted((t._snapshot() for t in self._tracks if t.id is not None), key=lambda t: t.id)

    def _elapsed(self, now):
        if now is None and self.fps is None:
            now = time.monotonic()
        dt = 0.0
        if now is not None:
            if not math.isfinite(now):
                raise ValueError(f"now는 초로 나타낸 시각이어야 해요: {now}")
            dt, self._last = (0.0 if self._last is None else now - self._last), now
        if dt > 0:
            self._dt = dt
        self._clock += self._dt
        return self._dt

    def _divide(self, tracks, seen):
        """여러 추적이 붙어 한 덩어리로 찾아진 것을 나눠서 이어 가고, 남은 추적과 찾은 것을 돌려줘요."""
        known = [t for t in tracks if t.id is not None]
        if len(known) < 2 or not seen:
            return tracks, seen
        boxes = np.array([t._box() for t in known])
        covered, same = _overlaps(boxes, [s.corners for s in seen])
        alone = same > SAME_PLACE       # 따로 찾아진 것은 덩어리에 넣지 않아요.
        inside = (covered >= COVERED) & (alone.sum(axis=1, keepdims=True) - alone == 0)
        divided, left = set(), []
        for j, s in enumerate(seen):
            free = [i for i in np.flatnonzero(inside[:, j]) if i not in divided and (known[i].detection.kind, known[i].label) == s.name]
            parts, fit = [], 0.0
            while len(free) + len(parts) > 1 and free:      # 덩어리를 가장 잘 설명하는 것부터 하나씩 더해요.
                unions = [(*boxes[[*parts, i], :2].min(axis=0), *boxes[[*parts, i], 2:].max(axis=0)) for i in free]
                fits = _overlaps(unions, [s.corners])[1][:, 0]
                k = int(fits.argmax())
                if fits[k] < fit + APART:
                    break
                fit = fits[k]
                parts.append(free.pop(k))
            if len(parts) < 2 or fit < TOGETHER:
                left.append(s)
                continue
            divided.update(parts)
            for i, pull in zip(parts, _pulls(boxes[parts], s.corners)):
                t = known[i]
                x, y = (c + float(np.clip(p, -PULL * t._size, PULL * t._size)) for c, p in zip(t.center, pull))
                whole = t._whole.detection
                part = replace(whole, score=s.detection.score, polygon=whole.polygon + np.subtract((x, y), t._whole.center),
                               data={**s.detection.data, "merged": True})
                self._follow(t, replace(s, detection=part, center=(x, y), size=t._size), True)
        taken = {id(known[i]) for i in divided}
        return [t for t in tracks if id(t) not in taken], left

    def _match(self, tracks, seen, price):
        """짝을 지어 추적을 고치고, 짝이 없는 것들을 돌려줘요."""
        if not tracks or not seen:
            return tracks, seen
        rows, cols = (x.tolist() for x in assign(price(tracks, seen, self._dt), LIMIT))
        rest = [t for i, t in enumerate(tracks) if i not in rows]
        for i, j in zip(rows, cols):
            s = seen[j]
            shared = any(t.label == tracks[i].label and math.dist(t.center, s.center) < s.size / 2 for t in rest if t.id is not None)
            self._follow(tracks[i], s, shared)
        return rest, [s for j, s in enumerate(seen) if j not in cols]

    def _start(self, s) -> Track:
        t = Track(None, s.detection.label, replace(s.detection), s.center, _size=s.size, _look=s.look, _whole=s,
                  _var=(_spot(s.size), 0.0, (FIRST_SPEED * s.size) ** 2))
        t.history.append((self._clock, s.center))
        t._names.append(t.label)
        return t

    def _follow(self, t, s, shared):
        """shared: 짝을 못 찾은 다른 추적도 여기 있음. 겹친 둘이 하나로 보이는 것이라 자리, 크기, 색을 덜 믿어요."""
        t._correct(s.center, max(t._unseen, self._dt), shared)
        t._unseen = t._behind = 0.0
        if not shared:
            if abs(math.log(s.size / t._size)) < RESIZE:        # 갑자기 커지거나 작아졌으면 붙거나 가려지는 중일 수 있어요.
                t._whole = s
            t._size += 0.3 * (s.size - t._size)
        if s.look is not None and not shared:
            t._look = s.look if t._look is None else 0.9 * t._look + 0.1 * s.look
        t.detection, t.visible, t.missed, t.hits = replace(s.detection), True, 0, t.hits + 1
        t.history.append((self._clock, s.center))
        t._names.append(s.detection.label)
        name, votes = Counter(t._names).most_common(1)[0]
        if len(t._names) >= VOTES // 2 and votes >= MAJORITY * len(t._names):
            t.label = name

    def _is_steady(self, t):
        recent = [(when, p) for when, p in t.history if self._clock - when <= self.window_sec]
        if len(recent) < self.need or recent[-1][0] - recent[0][0] < self.window_sec / 2:
            return False
        p = np.array([p for _, p in recent])
        still = STILL * t._size if self.still_px is None else self.still_px
        half = len(p) // 2
        crept = np.hypot(*(p[:half].mean(axis=0) - p[-half:].mean(axis=0)))     # 천천히 기어가는 것은 흔들림보다 작아도 한쪽으로 쏠려요.
        return bool(crept <= still / 2 and np.hypot(*(p - np.median(p, axis=0)).T).max() <= still)


def _see(d) -> _Seen:
    x, y, w, h = d.box
    return _Seen(d, d.center, max(math.sqrt(max(w, 1.0) * max(h, 1.0)), 1.0), (x, y, x + w, y + h))


def _overlaps(a, b):
    """상자 (x0, y0, x1, y1)들 사이의 (a가 b에 덮인 비율, IoU). 각각 (a의 수, b의 수)"""
    a, b = np.array(a, float)[:, None], np.array(b, float)
    both = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None).prod(axis=-1)
    area, area_b = ((x[..., 2:] - x[..., :2]).prod(axis=-1) for x in (a, b))
    return both / np.maximum(area, 1e-9), both / np.maximum(area + area_b - both, 1e-9)


def _pulls(boxes, blob):
    """상자마다 덩어리의 끝에 맞추려면 옮길 거리 (x, y). 덩어리의 왼쪽 끝은 가장 왼쪽에 있는 것의 끝이에요. 끝에 있지 않으면 0"""
    off = [[[], []] for _ in boxes]
    for side in range(4):
        k = int((boxes[:, side].argmin if side < 2 else boxes[:, side].argmax)())
        off[k][side % 2].append(blob[side] - boxes[k, side])
    return [[sum(v) / len(v) if v else 0.0 for v in o] for o in off]


def _spot(size):
    """자리의 분산. 아주 작은 물건도 픽셀 하나의 절반쯤은 흔들려요."""
    return max(SPOT * size, 0.5) ** 2


def _cost(tracks, seen, dt):
    """추적과 찾은 것 사이의 값. 이어 붙일 수 없으면 inf"""
    size = np.array([t._size for t in tracks])[:, None]
    other = np.array([s.size for s in seen])
    away = np.array([t.center for t in tracks])[:, None] - np.array([s.center for s in seen])
    away = (away ** 2).sum(axis=2)
    var = np.array([t._var[0] for t in tracks])[:, None] + np.maximum(SPOT * np.maximum(size, other), 0.5) ** 2
    off = away / var
    unsure = np.log(var / np.maximum(SPOT * size, 0.5) ** 2)
    cost = np.minimum(off, GATE) + np.clip(unsure, 0, UNSURE_MAX) + np.minimum((np.log(other / size) / RESIZE) ** 2, RESIZE_MAX) + _look_cost(tracks, seen)
    names = {}
    a = np.array([names.setdefault((t.detection.kind, t.label), len(names)) for t in tracks])[:, None]
    b = np.array([names.setdefault(s.name, len(names)) for s in seen])
    # 튕기거나 돌아서면 짐작한 자리에서 그동안 간 거리의 두 배까지 벗어나요.
    turned = np.array([NEAR * t._size + 2 * (dt if t._look is None else t._unseen) * math.hypot(*t.velocity) if t.hits > 1 else FIRST * t._size for t in tracks])[:, None]
    reach = np.where(off <= GATE, REACH * np.maximum(size, other), turned)
    return np.where((away <= reach ** 2) & (a == b), cost, np.inf)


def _renamed(tracks, seen, dt):
    """같은 자리에 있는데 이름만 다른 것의 값"""
    cost = np.full((len(tracks), len(seen)), np.inf)
    for i, t in enumerate(tracks):
        for j, s in enumerate(seen):
            if s.detection.kind == t.detection.kind and math.dist(t.center, s.center) < max(t._size, s.size):
                same = t.detection.iou(s.detection)
                if same >= SAME_PLACE:
                    cost[i, j] = 1 - same
    return cost


def _look_cost(tracks, seen):
    if all(s.look is None for s in seen) or all(t._look is None for t in tracks):
        return 0.0
    none = np.full(HUES * SATS + GRAYS, np.nan)
    a, b = (np.sqrt([none if x is None else x for x in xs]) for xs in ([t._look for t in tracks], [s.look for s in seen]))
    far = np.sqrt(np.clip(1 - a @ b.T, 0, 1))       # 헬링거 거리
    return LOOK_COST * np.maximum(np.nan_to_num(far) - LOOK_SAME, 0)


def _look(bgr, d):
    """물건 안쪽의 색 분포(합이 1). 화면 밖이면 None"""
    crop = d.crop(bgr)
    if not crop.size:
        return None
    H, W = bgr.shape[:2]
    left, top = max(math.floor(d.box[0]), 0), max(math.floor(d.box[1]), 0)
    small = cv2.resize(crop, (PATCH, PATCH), interpolation=cv2.INTER_AREA)
    shape = (d.polygon + 0.5 - (left, top)) * (PATCH / crop.shape[1], PATCH / crop.shape[0]) - 0.5
    inside = np.zeros((PATCH, PATCH), np.uint8)
    cv2.fillPoly(inside, [np.rint(np.clip(shape, -1e4, 1e4)).astype(np.int32)], 1)
    h, s, v = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.int32))
    bins = np.where((s >= 50) & (v >= 40), (h * HUES // 180) * SATS + (s >= 130), HUES * SATS + v * GRAYS // 256)
    count = np.bincount(bins[inside > 0], minlength=HUES * SATS + GRAYS).astype(float)
    return count / count.sum() if count.any() else None
