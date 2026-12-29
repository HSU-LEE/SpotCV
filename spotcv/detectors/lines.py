"""곧은 선과 가장자리 찾기.

LSD(cv2.createLineSegmentDetector)로 토막을 찾고, 가장자리 자리를 소수점까지 다시 재고, 끊긴 토막과 선의 양쪽 가장자리를 하나로 합쳐요.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..enhance import _noise
from ..image import fit_within, to_original
from ..registry import Detector, register
from ..types import Detection

__all__ = ["LineDetector"]

WORK_SIDE = 1600        # 토막은 긴 변을 이만큼 줄여서 찾아요. 자리는 원래 그림에서 다시 재요.
SHORTEST = 9.0          # 합치기 전 토막은 이 길이(px)부터 봐요.
MOST = 3000             # 토막이 이보다 많으면 긴 것부터 이만큼만 봐요.
REACH = 3.0             # 가장자리를 다시 잴 때 양옆으로 보는 거리(px)
SAMPLES = 48            # 토막 하나에서 가장자리를 재는 곳의 수
CONTRAST = 10.0         # 양쪽 밝기 차이가 이보다 작으면 선이 아니에요.
CLEAR = 60.0            # 양쪽 밝기 차이가 이만큼이면 점수를 다 받아요.
WANDER = 0.8            # 잰 자리가 곧은 선에서 벗어난 정도(px)가 이보다 크면 굽었거나 잡음이에요.
BEND = 0.02             # 가운데가 길이의 이만큼(적어도 0.5px) 넘게 부풀었으면 곡선의 일부예요.
SAME_LINE = 1.6         # 토막의 끝이 다른 선에서 이 안(px)에 있으면 한 직선이에요.
SAME_ANGLE = 6.0        # 짧은 토막의 각도는 부정확해서 넉넉하게 봐요(도).


def _lsd_segments(gray):
    found = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    return np.zeros((0, 4)) if found is None else found.reshape(-1, 4).astype(float)


def _hough_segments(gray):
    """LSD가 없는 OpenCV를 위한 것. 조금 덜 정확하지만 뒤에서 다시 재니 결과는 비슷해요."""
    edges = cv2.Canny(gray, 40, 100)
    found = cv2.HoughLinesP(edges, 1, np.pi / 360, 25, minLineLength=15, maxLineGap=3)
    return np.zeros((0, 4)) if found is None else found.reshape(-1, 4).astype(float)


@register("line")
class LineDetector(Detector):
    """곧은 선과 물건의 곧은 가장자리를 찾아요.

        for d in LineDetector(min_length=80).detect(image):
            print(d.data["start"], d.data["end"], d.angle)

    min_length      이보다 짧은 선은 버려요(px).
    max_gap         한 직선 위에서 이만큼까지 끊긴 것은 이어요(px).
    max_thickness   두 가장자리가 이보다 가까우면 그어 놓은 선 하나로 봐요(px). 0이면 가장자리를 따로 돌려줘요.
    결과: angle은 0 이상 180 미만(반시계 방향, 가로선이 0). data의 start, end는 양 끝, length는 길이,
    thickness는 그어 놓은 선의 굵기(가장자리면 0). polygon은 선을 감싼 가느다란 네모예요.
    밝기가 같고 색만 다른 경계는 찾지 못해요.
    """
    _segments = staticmethod(_lsd_segments if hasattr(cv2, "createLineSegmentDetector") else _hough_segments)

    def __init__(self, min_length: float = 40.0, max_gap: float = 8.0, max_thickness: float = 8.0):
        if min_length <= 0 or max_gap < 0 or max_thickness < 0:
            raise ValueError("min_length는 0보다, max_gap과 max_thickness는 0 이상이어야 해요")
        self.min_length, self.max_gap, self.max_thickness = float(min_length), float(max_gap), float(max_thickness)

    def _detect(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if min(gray.shape) < 8:
            return []
        noise = _noise(gray)
        if noise > 4:           # 잡음이 많으면 토막이 잘게 끊겨요.
            gray = cv2.GaussianBlur(gray, (0, 0), min(0.6 + noise / 16, 2.5))
        small = fit_within(gray, WORK_SIDE)[0]
        found = to_original(self._segments(small).reshape(-1, 2), small.shape, gray.shape).reshape(-1, 4)
        found = found[np.argsort(-_length(found), kind="stable")]
        found = found[_length(found) >= min(SHORTEST, self.min_length)][:MOST]
        if not len(found):
            return []
        found, contrast = _measure(gray, found, max(CONTRAST, 1.2 * noise))
        found, contrast = self._join(found, contrast)
        enough = _length(found) >= self.min_length / 2      # 너무 짧은 것은 짝이 있어도 min_length가 안 돼요.
        lines = self._pair(found[enough], contrast[enough])
        return [self._result(*line) for line in lines if _length(line[0][None])[0] >= self.min_length]

    def _join(self, found, contrast):
        """한 직선 위에 있는 토막을 이어요. 긴 것부터, 더 이을 것이 없을 때까지."""
        out, strength = [], []
        left = np.ones(len(found), bool)
        length = _length(found)
        way = (found[:, 2:] - found[:, :2]) / length[:, None]
        # 각도가 비슷한 것끼리만 견주도록 각도 순서로 세워 둬요. 0도와 180도는 이어져 있으니 세 번 되풀이해요.
        turn = np.degrees(np.arctan2(way[:, 1], way[:, 0])) % 180
        order = np.argsort(turn, kind="stable")
        ring, order = np.concatenate([turn[order] - 180, turn[order], turn[order] + 180]), np.tile(order, 3)
        ends_of = found.reshape(-1, 2, 2)
        for i in range(len(found)):
            if not left[i]:
                continue
            left[i] = False
            line, members = found[i], [i]
            alike = order[np.searchsorted(ring, turn[i] - SAME_ANGLE):np.searchsorted(ring, turn[i] + SAME_ANGLE)]
            while True:
                alike = alike[left[alike]]
                size = _length(line[None])[0]
                d = (line[2:] - line[:2]) / size
                ends = ends_of[alike] - line[:2]
                off, along = np.abs(ends @ (-d[1], d[0])).max(axis=1), ends @ d
                gap = np.maximum(along.min(axis=1) - size, -along.max(axis=1))
                more = alike[(off < SAME_LINE) & (gap <= self.max_gap)]
                if not len(more):
                    break
                left[more] = False
                members += more.tolist()
                line = _through(found[members])
            # contrast의 부호는 토막이 나아가는 쪽에 매여 있어서, 이은 선의 방향에 맞춰요.
            signed = contrast[members] * np.sign(way[members] @ (line[2:] - line[:2])) * length[members]
            out.append(line)
            strength.append(np.copysign(np.abs(signed).sum() / length[members].sum(), signed.sum()))
        return np.array(out).reshape(-1, 4), np.array(strength)

    def _pair(self, found, contrast):
        """그어 놓은 선은 양쪽 가장자리가 따로 보여요. 나란하고 밝기가 바뀌는 쪽이 반대인 둘을 가운데 선 하나로 바꿔요."""
        order = np.argsort(-_length(found), kind="stable")
        left = np.ones(len(found), bool)
        reach = found[:, 2:] - found[:, :2]
        for i in order:
            if not left[i]:
                continue
            left[i] = False
            line, size = found[i], _length(found[i][None])[0]
            d = (line[2:] - line[:2]) / size
            n = np.array([-d[1], d[0]])
            alike = np.flatnonzero(left & (np.abs(reach @ n) < SAME_LINE) & (contrast * (reach @ d) * contrast[i] < 0))     # 나란하고 부호가 반대인 것
            ends = found[alike].reshape(-1, 2, 2) - line[:2]
            off, along = ends @ n, ends @ d
            lo, hi = np.sort(along, axis=1).T
            both = np.minimum(hi, size) - np.maximum(lo, 0)
            near = np.flatnonzero((np.abs(off).max(axis=1) <= self.max_thickness) & (both > 0.6 * size))
            if len(near):
                k = near[np.argmin(np.abs(off[near]).mean(axis=1))]
                j, off, along = alike[k], off[k], along[k]
                left[j] = False
                shift = off.mean()
                a, b = min(along.min(), 0), max(along.max(), size)
                # 두 가장자리의 가운데를 지나는 선. 기울기는 둘의 평균이에요.
                turn = (off[1] - off[0]) / (along[1] - along[0])
                at = lambda t: line[:2] + d * t + n * (shift + turn * (t - along.mean())) / 2
                yield np.concatenate([at(a), at(b)]), (abs(contrast[i]) + abs(contrast[j])) / 2, abs(shift)
            else:
                yield line, abs(contrast[i]), 0.0

    def _result(self, line, contrast, thickness):
        a, b = line[:2], line[2:]
        if (a[0], a[1]) > (b[0], b[1]):
            a, b = b, a         # 늘 왼쪽에서 오른쪽으로
        length = float(np.hypot(*(b - a)))
        d = (b - a) / length
        side = np.array([-d[1], d[0]]) * max(thickness, 2.0) / 2
        angle = float(np.degrees(np.arctan2(-d[1], d[0])) % 180)
        point = lambda p: [round(float(v), 2) for v in p]
        return Detection("line", 0.5 + 0.5 * min(contrast / CLEAR, 1), [a + side, b + side, b - side, a - side], angle=0.0 if angle >= 180 else angle,
                         data={"start": point(a), "end": point(b), "length": round(length, 2), "thickness": round(float(thickness), 2)})


def _length(segments):
    return np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])


def _through(segments):
    """여러 토막을 지나는 선분 하나. 긴 토막일수록 더 믿어요."""
    points = segments.reshape(-1, 2)
    weight = np.repeat(_length(segments), 2)
    middle = np.average(points, axis=0, weights=weight)
    q = points - middle
    d = np.linalg.eigh((q * weight[:, None]).T @ q)[1][:, 1]
    along = q @ d
    return np.concatenate([middle + d * along.min(), middle + d * along.max()])


def _measure(gray, segments, least):
    """토막마다 수직으로 밝기를 읽어 가장 가파른 자리로 옮겨요. (토막, 밝기 차이)를 돌려주고, 흐릿하거나 굽은 것은 빼요."""
    length = _length(segments)
    a, d = segments[:, :2], (segments[:, 2:] - segments[:, :2]) / length[:, None]
    n = np.stack([-d[:, 1], d[:, 0]], axis=1)
    step = 0.5
    across = np.arange(-REACH - step, REACH + step * 1.5, step)
    t = np.linspace(0.04, 0.96, SAMPLES)                # 끝은 모서리와 섞이니 조금 안쪽만
    spots = (a[:, None, None] + d[:, None, None] * (t[:, None, None] * length[:, None, None, None]) + n[:, None, None] * across[:, None])
    flat = spots.reshape(len(segments), -1, 2).astype(np.float32)
    light = np.concatenate([cv2.remap(gray, part[..., 0], part[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for part in np.array_split(flat, len(flat) // 2000 + 1)])
    light = light.reshape(len(segments), SAMPLES, len(across)).astype(np.float32)
    slope = (light[..., 2:] - light[..., :-2]) / 2          # step마다의 밝기 변화
    where = across[1:-1]
    # 토막 전체의 평균에서 가장 가파른 곳과 방향을 정하고, 그 둘레만 봐요.
    mean = slope.mean(axis=1)
    peak = np.argmax(np.abs(mean) * (np.abs(where) <= 1.5), axis=1)
    sign = np.sign(mean[np.arange(len(mean)), peak])
    window = np.abs(where - where[peak][:, None]) <= 1.6
    rise = np.maximum(slope * sign[:, None, None], 0) * window[:, None]
    total = rise.sum(axis=2)
    seen = total > 0.35 * np.median(total, axis=1, keepdims=True)
    seen &= total > 0
    place = (rise * where).sum(axis=2) / np.maximum(total, 1e-6)
    bow = (t - 0.5) ** 2 - np.mean((t - 0.5) ** 2)
    bulge = np.abs((seen * bow * place).sum(axis=1) / np.maximum((seen * bow * bow).sum(axis=1), 1e-9)) / 4
    # 자리들을 지나는 직선. 벗어난 것은 빼고 한 번 더 맞춰요.
    for _ in range(3):
        w = seen.astype(float)
        k = np.maximum(w.sum(axis=1), 1)
        mt, mp = (w * t).sum(axis=1) / k, (w * place).sum(axis=1) / k
        dt = t - mt[:, None]
        tilt = (w * dt * place).sum(axis=1) / np.maximum((w * dt * dt).sum(axis=1), 1e-9)
        rest = np.abs(place - mp[:, None] - tilt[:, None] * dt)
        spread = np.sqrt((w * rest ** 2).sum(axis=1) / k)
        seen &= rest <= np.maximum(2.5 * spread, 0.1)[:, None]
    ends = np.stack([mp - tilt * mt, mp + tilt * (1 - mt)], axis=1)
    contrast = np.median(total, axis=1)
    good = (contrast >= least) & (spread < WANDER) & (bulge < np.maximum(BEND * length, 0.5)) & (np.abs(ends).max(axis=1) < REACH) & (w.sum(axis=1) > SAMPLES / 2)
    moved = np.concatenate([a + n * ends[:, :1], segments[:, 2:] + n * ends[:, 1:]], axis=1)
    return moved[good], (contrast * sign)[good]
