"""본 그림(template) 찾기: 작은 그림이 큰 그림의 어디에 있는지 크기와 각도를 바꿔 가며 찾아요.

화면 갈무리의 단추와 아이콘, 인쇄물의 로고, 기판의 부품처럼 정면에서 본 납작한 것에 맞아요.
기울여 찍거나 일부가 가려진 물건은 사진으로 등록해서 찾는 Recognizer가 훨씬 잘 찾아요.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

from ..errors import LearnError
from ..image import as_bgr
from ..registry import Detector, register
from ..types import Detection, suppress

__all__ = ["TemplateDetector"]

MIN_SIDE = 8                # 본 그림의 짧은 변이 이보다 작으면 아무 데나 맞아요.
MIN_CONTRAST = 4.0          # 본 그림 밝기의 표준편차. 이보다 고르면 무늬가 없는 거예요.
FLAT = 2.5                  # 찾는 그림에서 표준편차가 이보다 작은 곳은 빈 곳으로 보고 건너뛰어요.
ONE_WAY = 0.01              # 두 방향 무늬 세기의 비. 이보다 작으면 줄무늬라서 줄을 따라 어디든 맞아요.

COARSE = 24                 # 처음 훑을 때 본 그림의 크기(넓이의 제곱근, px). 작을수록 빠르지만 헷갈려요.
FINE = 112                  # 마지막에 다듬을 때의 크기. 이보다 자세히 봐도 결과가 거의 같아요.
SLIP = 1.3                  # 훑는 크기와 각도 간격: 본 그림 끝이 이만큼(px)까지 어긋나게
SOFTEN = 0.8                # 견주기 전의 흐림(px). 크기, 각도, 초점이 조금 달라도 맞게 해 줘요.
COARSE_DROP = 0.3           # 훑을 때는 기준보다 이만큼 낮아도 남겨요. 크기와 각도가 아직 덜 맞은 상태라서요.
MIDDLE_DROP = 0.1           # 다듬는 중간에는 이만큼 낮아도 남겨요.
DETAIL = 0.68               # 큰 명암을 빼고 잔무늬끼리만 견준 상관. 흐린 사진에서도 진짜는 0.79 이상, 진한 선만 닮은 가짜는 0.7 이하였어요.
DETAIL_SIZE = 10            # 잔무늬: 본 그림 크기의 1/10보다 잘게 바뀌는 것
MIN_DETAIL = 2.0            # 잔무늬의 표준편차. 이보다 약하면 하늘이나 그림자처럼 어디에나 맞는 흐릿한 그림이에요.
AGREE = 0.62                # 본 그림을 칸으로 나눠 잔무늬가 닮은 정도의 평균. 진한 선 하나만 맞은 곳을 걸러요. (진짜 0.71 이상, 가짜 0.54 이하)
CELLS, CELL_SIDE = 6, 6     # 한 변을 6칸으로, 한 칸은 6px 이상
MAX_CANDIDATES = 300        # 다듬어 볼 후보의 수
STEPS = 8                   # 한 크기에서 다듬는 횟수
SETTLED = 2e-3              # 마지막 크기가 아니면 점수가 이만큼도 안 오를 때 다음 크기로 넘어가요. 나머지는 거기서 다듬어요.
EDGE_SLACK = 0.06, 3.0      # 찾은 크기(비율)와 각도(도)가 준 범위를 이만큼 벗어나는 것은 재는 오차로 보고 잰 값을 그대로 알려 줘요.
MAX_LEVELS = 100            # 줄여 둔 본 그림을 이만큼만 보관해요. 다듬을 때의 크기는 화면마다 달라서, 영상에서 끝없이 늘 수 있어요.
OVERLAP = 0.3               # 이보다 많이 겹치면 점수가 높은 하나만


@dataclass
class _Pose:
    x: float                # 본 그림 한가운데가 놓인 자리(px)
    y: float
    scale: float
    angle: float            # 반시계 방향 라디안
    score: float

    def matrix(self, w, h):
        """본 그림(w x h)의 px를 찾는 그림의 px로 옮기는 2x3"""
        a, b = self.scale * np.cos(self.angle), self.scale * np.sin(self.angle)
        cx, cy = (w - 1) / 2, (h - 1) / 2
        return np.array([[a, b, self.x - a * cx - b * cy], [-b, a, self.y + b * cx - a * cy]])


@register("template")
class TemplateDetector(Detector):
    """본 그림과 같은 곳을 찾아요. 밝기와 대비가 달라도 되고, 여러 개도 찾아요.

    template: 찾을 그림. 투명한 곳이 있는 그림(BGRA, PNG)이면 투명한 곳은 보지 않아요.
    scales: 찾을 배율의 (최소, 최대). angles: 찾을 각도의 (최소, 최대), 반시계 방향 도(度).
    threshold: 닮은 정도(색까지 본 정규화 상관, 0~1)의 기준. mask: 볼 곳만 0이 아닌, 본 그림과 크기가 같은 배열.
    결과의 score는 닮은 정도, angle은 본 그림이 돌아간 각도, data["scale"]은 배율이에요.

        for d in TemplateDetector("단추.png").detect("화면.png"): print(d.center, d.data["scale"])
        TemplateDetector("로고.png", scales=(0.8, 1.2), angles=(0, 360))
    """

    def __init__(self, template, label: str = "template", scales=(0.5, 2.0), angles=(0, 0), threshold: float = 0.7, mask=None):
        self.label = str(label)
        self.scales, self.angles = _span("scales", scales), _span("angles", angles)
        if self.scales[0] <= 0:
            raise ValueError(f"scales는 0보다 커야 해요: {scales}")
        if self.angles[1] - self.angles[0] > 360:
            raise ValueError(f"angles의 폭은 360도 이하여야 해요: {angles}")
        if not 0 < threshold <= 1:
            raise ValueError(f"threshold는 0보다 크고 1 이하여야 해요: {threshold}")
        self.threshold = float(threshold)
        self._learn(template, mask)

    def _learn(self, template, mask):
        bgr = as_bgr(template)
        if isinstance(template, (str, os.PathLike)):        # as_bgr()은 투명한 곳을 흰색으로 채워요. 투명도가 있으면 색까지 함께 다시 읽어요.
            raw = cv2.imdecode(np.fromfile(os.fspath(template), np.uint8), cv2.IMREAD_UNCHANGED)
            if _alpha(raw) is not None:
                template, bgr = raw, as_bgr(raw)            # 사진 속 회전 표시(EXIF)는 한쪽에만 적용될 수 있어서 짝을 맞춰요.
        alpha = _alpha(template)
        h, w = bgr.shape[:2]
        self._size = w, h
        self._masked = mask is not None or (alpha is not None and alpha.min() < 250)
        if mask is not None:
            mask = np.asarray(mask)
            if mask.shape[:2] != (h, w) or mask.ndim != 2:
                raise ValueError(f"mask는 본 그림과 크기가 같은 2차원 배열이어야 해요: {mask.shape}, 본 그림 {(h, w)}")
            alpha = (mask != 0).astype(np.uint8) * 255
        weight = np.ones((h, w), np.float32) if not self._masked else alpha.astype(np.float32) / 255
        ys, xs = np.nonzero(weight > 0.5)
        if not len(ys):
            raise LearnError("본 그림에서 볼 곳이 없어요. mask나 투명도를 확인하세요")
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        self._image, self._weight = bgr[y0:y1, x0:x1].astype(np.float32), weight[y0:y1, x0:x1]
        h, w = self._weight.shape
        if min(h, w) < MIN_SIDE:
            raise LearnError(f"본 그림이 너무 작아요: {w}x{h}. 짧은 변이 {MIN_SIDE}px 이상이어야 해요")
        flat = self._image - _mean(self._image, self._weight)
        if np.sqrt(_mean(flat ** 2, self._weight).max()) < MIN_CONTRAST:
            raise LearnError("본 그림에 무늬가 없어요. 단색이면 색이나 도형 인식기를 쓰거나, 테두리까지 넉넉히 오려 주세요")
        soft = cv2.GaussianBlur(self._image, (0, 0), 1.0)
        core = (_inner(self._weight) > 0.5)[..., None]
        gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0) * core, cv2.Sobel(soft, cv2.CV_32F, 0, 1) * core
        low, high = np.linalg.eigvalsh([[(gx * gx).sum(), (gx * gy).sum()], [(gx * gy).sum(), (gy * gy).sum()]])
        if low <= ONE_WAY * high:
            raise LearnError("본 그림의 무늬가 한 방향뿐이라 자리를 정할 수 없어요. 모서리나 글자가 들어가게 다시 오려 주세요")
        if self._masked:
            c = max(cv2.findContours((self._weight > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2], key=cv2.contourArea)
            self._outline = cv2.approxPolyDP(c, 0.5, True).reshape(-1, 2).astype(float)
        if not self._masked or len(self._outline) < 3:
            self._outline = np.array([(0, 0), (w, 0), (w, h), (0, h)]) - 0.5
        self._levels = {}
        image, weight = self._level(min(1.0, FINE / np.sqrt(w * h)))
        fine = _detail(image, weight)
        if np.sqrt(_mean(fine ** 2, weight).max()) < MIN_DETAIL:
            raise LearnError("본 그림의 무늬가 너무 흐릿해서 엉뚱한 곳과 헷갈려요. 글자나 모서리처럼 또렷한 것이 들어가게 다시 오려 주세요")

    # ---------------------------------------------------------------- 찾기
    def _detect(self, bgr):
        pyramid = _Pyramid(bgr)
        poses = self._scan(pyramid)
        side = np.sqrt(self._weight.size)
        size = min(COARSE, side)
        while poses:
            last = size >= min(FINE, side)
            poses = [q for q in (self._refine(pyramid, p, size, last) for p in poses) if q]
            poses = _thin(poses, side)
            if last:
                break
            size = min(size * 2, FINE, side)
        found = [self._to_detection(p) for p in poses if p.score >= self.threshold]
        return suppress(found, OVERLAP)

    def _scan(self, pyramid):
        """작은 본 그림으로 모든 크기와 각도를 훑어 후보를 모아요. 배율이 클수록 그림을 더 줄이므로 빨라요."""
        h, w = self._weight.shape
        c = min(1.0, max(COARSE / np.sqrt(w * h), MIN_SIDE / min(w, h)))
        slip = 2 * SLIP / (c * max(w, h))           # 끝이 SLIP px 어긋나는 크기의 비율이자 각도(라디안)
        H, W = pyramid.shape
        least = max(0.3, self.threshold - COARSE_DROP)
        poses = []
        for s in _grid(np.log(self.scales[0]), np.log(self.scales[1]), 2 * slip):
            s = float(np.exp(s))
            f = min(1.0, c / s)                     # 찾는 그림을 줄이는 배율
            t = f * s                               # 본 그림의 배율
            if min(w, h) * t < MIN_SIDE * 0.7 or min(W, H) * f < 4:
                continue
            image, fx, fy = pyramid.at(f)
            if image.shape[0] < 4 or image.shape[1] < 4:
                continue
            image = cv2.GaussianBlur(image, (0, 0), SOFTEN)
            image = cv2.copyMakeBorder(image, 1, 1, 1, 1, cv2.BORDER_REPLICATE)        # 가장자리에 딱 붙은 것도 찾게
            slide = _Slide(image)
            low, high = np.radians(self.angles)
            whole = self.angles[1] - self.angles[0] >= 360
            angles, spreads = _grid(low, high, 2 * slip, wrap=whole), {}
            for i, a in enumerate(angles):
                template, weight = self._turned(t, a)
                th, tw = weight.shape
                if th > image.shape[0] or tw > image.shape[1]:
                    continue
                # 네모는 반 바퀴 돌려도 같은 자리를 덮어서, 그 자리의 대비를 다시 재지 않아도 돼요.
                turn = i % (len(angles) // 2) if whole and not self._masked else i
                if turn not in spreads:
                    spreads[turn] = slide.spread(weight)
                score = slide.score(template, weight, spreads[turn])
                r = max(1, int(min(w, h) * t / 4))
                peak = (score >= least) & (score >= cv2.dilate(score, np.ones((2 * r + 1, 2 * r + 1), np.uint8)))
                for y, x in zip(*np.nonzero(peak)):
                    # 1을 빼는 것은 위에서 붙인 테두리, 0.5는 픽셀 한가운데 규칙이에요.
                    cx, cy = x - 1 + (tw - 1) / 2, y - 1 + (th - 1) / 2
                    poses.append(_Pose((cx + .5) / fx - .5, (cy + .5) / fy - .5, s, float(a), float(score[y, x])))
        return _thin(poses, np.sqrt(w * h), keep=3)[:MAX_CANDIDATES]

    def _turned(self, t, angle):
        """t배로 줄이고 angle만큼 돌린 (평균을 뺀 본 그림, 볼 곳의 무게). 꼭 맞는 크기로 잘라요."""
        template, weight = self._level(t)
        h, w = weight.shape
        template = _soften(template, weight, SOFTEN)
        ca, sa = abs(np.cos(angle)), abs(np.sin(angle))
        tw, th = max(1, int(np.ceil(w * ca + h * sa - 0.1))), max(1, int(np.ceil(w * sa + h * ca - 0.1)))
        if (tw, th) != (w, h) or angle:
            M = _Pose((tw - 1) / 2, (th - 1) / 2, 1.0, angle, 0).matrix(w, h)
            template = cv2.warpAffine(template, M, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            weight = cv2.warpAffine(weight, M, (tw, th), flags=cv2.INTER_LINEAR)
        return (template - _mean(template, weight)) * weight[..., None], weight

    def _level(self, t):
        """본 그림을 t배로 줄인 (그림, 무게). 투명한 곳의 색이 섞이지 않게 줄여요."""
        h, w = self._weight.shape
        size = max(1, round(w * t)), max(1, round(h * t))
        if size == (w, h):
            return self._image, self._weight
        level = self._levels.get(size)
        if level is None:
            how = cv2.INTER_AREA if t < 1 else cv2.INTER_LINEAR
            weight = cv2.resize(self._weight, size, interpolation=how)
            image = cv2.resize(self._image * self._weight[..., None], size, interpolation=how)
            level = image / np.maximum(weight, 1e-3)[..., None], weight
            if len(self._levels) < MAX_LEVELS:
                self._levels[size] = level
        return level

    def _refine(self, pyramid, pose, size, last):
        """본 그림을 크기 size로 줄여 견주며 자리·크기·각도를 소수점까지 다듬어요(Gauss-Newton). 가망이 없으면 None"""
        full_h, full_w = self._weight.shape
        t = min(1.0, size / np.sqrt(full_w * full_h), max(pose.scale, 0.25))        # 찾는 그림보다 자세히 볼 필요는 없어요.
        template, weight = self._level(t)
        weight = _inner(weight)
        h, w = weight.shape
        image, fx, fy = pyramid.near(t / pose.scale)
        # 찍힌 그림은 본 그림보다 조금 흐려요. 둘 다 살짝 흐리게 하면 그 차이가 작아져요.
        template = _soften(template, weight, SOFTEN)
        T = template - _mean(template, weight)
        W = weight[..., None]
        power = np.sqrt((T * T * W).sum())
        x = (np.arange(w, dtype=np.float32) - (w - 1) / 2)[None, :, None]
        y = (np.arange(h, dtype=np.float32) - (h - 1) / 2)[:, None, None]
        free = [True, True, self.scales[1] > self.scales[0], self.angles[1] > self.angles[0]]
        rx, ry = full_w / w, full_h / h
        to_full = np.array([[rx, 0, (rx - 1) / 2], [0, ry, (ry - 1) / 2], [0, 0, 1.0]])
        # 아래의 x, y와 움직임은 줄인 본 그림의 px로 재요. 가로세로를 줄인 비율은 반올림 때문에 조금 달라요.
        best, now = None, pose
        for _ in range(STEPS):
            # 줄인 본 그림의 px -> 본 그림 -> 찾는 그림 -> 줄인 찾는 그림의 px
            M = now.matrix(full_w, full_h) @ to_full
            M = np.diag([fx, fy]) @ M + [[0, 0, (fx - 1) / 2], [0, 0, (fy - 1) / 2]]
            seen = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            seen = _soften(seen, weight, SOFTEN)
            I = seen - _mean(seen, weight)
            energy = np.sqrt((I * I * W).sum())
            if energy < FLAT * np.sqrt(weight.sum()):
                return None
            score = float((I * T * W).sum() / (energy * power))
            if best is None or score > best.score:
                gain = 1.0 if best is None else score - best.score
                best, best_seen = _Pose(now.x, now.y, now.scale, now.angle, score), seen
                if gain < (1e-5 if last else SETTLED):
                    break
            elif score < best.score - 0.05:
                break
            I = I * (power / energy)
            both = (I + T) / 2          # 두 그림의 기울기를 평균 내면 더 빨리 맞아요(ESM).
            gx = cv2.Sobel(both, cv2.CV_32F, 1, 0, scale=1 / 8, borderType=cv2.BORDER_REPLICATE)
            gy = cv2.Sobel(both, cv2.CV_32F, 0, 1, scale=1 / 8, borderType=cv2.BORDER_REPLICATE)
            J = np.stack([g for g, use in zip((gx, gy, gx * x + gy * y, gx * y - gy * x), free) if use])
            J = J - (J * W).sum(axis=(1, 2), keepdims=True) / weight.sum()
            J = J.reshape(len(J), -1)
            JW = J * np.repeat(weight.ravel(), 3)
            A = (JW @ J.T).astype(float)
            move = np.zeros(4)
            move[free] = np.linalg.lstsq(A + np.eye(len(A)) * 1e-6 * np.trace(A), JW @ (T - I).ravel(), rcond=None)[0]
            limit = max(1.0, np.abs(move[:2]).max() / 2, abs(move[2]) / 0.1, abs(move[3]) / 0.15)      # 한 번에 너무 멀리 가지 않게
            dx, dy, ds, da = move / limit
            c, s = np.cos(now.angle) * now.scale * np.sqrt(rx * ry), np.sin(now.angle) * now.scale * np.sqrt(rx * ry)
            now = _Pose(now.x + c * dx + s * dy, now.y - s * dx + c * dy, now.scale * (1 + ds), now.angle + da, 0)
        if best.score < self.threshold - (0 if last else MIDDLE_DROP):
            return None
        if not self._allowed(best):
            return None
        if size > COARSE or last:
            whole, cells = _agreement(_detail(template, weight), _detail(best_seen, weight), weight)
            if whole < DETAIL - (0 if last else MIDDLE_DROP) or (last and cells < AGREE):
                return None
        return best

    def _allowed(self, pose):
        (low, high), (over, turn) = self.scales, EDGE_SLACK
        middle, half = sum(self.angles) / 2, (self.angles[1] - self.angles[0]) / 2
        return low * (1 - over) <= pose.scale <= high * (1 + over) and abs((np.degrees(pose.angle) - middle + 180) % 360 - 180) <= half + turn

    def _to_detection(self, pose):
        h, w = self._weight.shape
        M = pose.matrix(w, h)
        middle = sum(self.angles) / 2
        angle = middle + (np.degrees(pose.angle) - middle + 180) % 360 - 180
        return Detection(self.label, pose.score, self._outline @ M[:, :2].T + M[:, 2], angle=round(float(angle), 3),
                         data={"scale": round(float(pose.scale), 4)})


class _Pyramid:
    """찾는 그림을 여러 크기로 줄여 두고 다시 써요."""

    def __init__(self, bgr):
        self.shape = bgr.shape[:2]
        self._bgr = bgr
        self._made = {}

    def at(self, f):
        """f배로 줄인 (float32 그림, 가로 배율, 세로 배율)"""
        h, w = self.shape
        size = max(1, round(w * f)), max(1, round(h * f))
        if size not in self._made:
            image = self._bgr if size == (w, h) else cv2.resize(self._bgr, size, interpolation=cv2.INTER_AREA)
            self._made[size] = image.astype(np.float32)
        return self._made[size], size[0] / w, size[1] / h

    def near(self, f):
        """f보다 조금 크거나 같은, 미리 정한 배율(√2 간격)"""
        return self.at(min(1.0, 2 ** (np.ceil(np.log2(f) * 2 - 1e-6) / 2)))


class _Slide:
    """그림 하나 위로 본 그림 여럿을 밀어 가며 견줘요. 그림의 푸리에 변환을 한 번만 해서 cv2.matchTemplate을 거듭 부르는 것보다 빨라요."""

    def __init__(self, image):
        self.shape = image.shape[:2]
        self._size = tuple(cv2.getOptimalDFTSize(n) for n in self.shape)
        self._image = image - np.float32(cv2.mean(image)[:3])       # 상관은 그대로이고, 값이 작아져서 더 정확해요.
        self._square = (self._image ** 2).sum(axis=2)
        self._waves = [self._wave(i) for i in cv2.split(self._image)]
        self._square_wave = None        # 네모가 돌아간 때만 필요해요.

    def _wave(self, plane):
        h, w = plane.shape
        return cv2.dft(cv2.copyMakeBorder(plane, 0, self._size[0] - h, 0, self._size[1] - w, cv2.BORDER_CONSTANT, value=0), nonzeroRows=h)

    def _back(self, wave, shape):
        """본 그림(shape)이 그림 안에 다 들어오는 자리마다의 곱의 합"""
        h, w = (n - k + 1 for n, k in zip(self.shape, shape))
        return cv2.idft(wave, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT, nonzeroRows=h)[:h, :w]

    def spread(self, weight):
        """자리마다 weight 아래에 놓인 그림의 (가중) 편차 제곱의 합"""
        h, w = weight.shape
        if weight.min() == 1:       # 돌리지 않은 네모는 상자 합이라 훨씬 빨라요.
            inside = np.s_[:self.shape[0] - h + 1, :self.shape[1] - w + 1]
            square, *means = (cv2.boxFilter(i, cv2.CV_64F, (w, h), anchor=(0, 0), normalize=False)[inside] for i in (self._square, *cv2.split(self._image)))
        else:
            if self._square_wave is None:
                self._square_wave = self._wave(self._square)
            wave = self._wave(weight)
            square, *means = (self._back(cv2.mulSpectrums(i, wave, 0, conjB=True), (h, w)) for i in (self._square_wave, *self._waves))
        return square - sum(m * m for m in means) / float(weight.sum())

    def score(self, template, weight, spread):
        """자리마다의 가중 정규화 상관(-1~1). template은 평균을 빼고 weight를 곱한 것이에요. 고른 곳은 0이에요."""
        power = float((template ** 2 / np.maximum(weight, 1e-6)[..., None]).sum())
        if power <= 0:
            return np.zeros(spread.shape, np.float32)
        top = self._back(sum(cv2.mulSpectrums(i, self._wave(t), 0, conjB=True) for i, t in zip(self._waves, cv2.split(template))), weight.shape)
        return np.where(spread > FLAT ** 2 * float(weight.sum()), top / np.sqrt(np.maximum(spread, 1e-6) * power), 0).astype(np.float32)


def _thin(poses, side, keep=1):
    """점수가 높은 것부터, 같은 자리에는 keep개까지만 남겨요. side는 본 그림의 크기예요."""
    out, spots = [], []
    for p in sorted(poses, key=lambda p: -p.score):
        if spots:
            q = np.array(spots)
            near = np.hypot(q[:, 0] - p.x, q[:, 1] - p.y) < 0.25 * side * np.minimum(q[:, 2], p.scale)
            if near.sum() >= keep:
                continue
        out.append(p)
        spots.append((p.x, p.y, p.scale))
        if len(out) >= MAX_CANDIDATES:
            break
    return out


def _inner(weight):
    """맨 바깥 1px을 뺀 무게. 바깥 픽셀에는 배경이 섞여 있어서, 넣으면 크기를 작게 재요."""
    return cv2.erode(weight, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _mean(image, weight):
    """채널마다의 가중 평균"""
    return (image * weight[..., None]).sum(axis=(0, 1)) / weight.sum()


def _soften(image, weight, sigma):
    """볼 곳 안에서만 흐리게 해요. 바깥 색이 섞이지 않아요."""
    around = cv2.GaussianBlur(weight, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    return cv2.GaussianBlur(image * weight[..., None], (0, 0), sigma, borderType=cv2.BORDER_REPLICATE) / np.maximum(around, 1e-3)[..., None]


def _detail(image, weight):
    """큰 명암을 뺀 잔무늬"""
    side = np.sqrt(weight.size)
    fine = _soften(image, weight, max(side / FINE, 0.5)) - _soften(image, weight, side / DETAIL_SIZE)
    return fine - _mean(fine, weight)


def _agreement(a, b, weight):
    """평균을 뺀 두 잔무늬의 (전체 상관, 칸마다 잰 상관의 평균). a에 무늬가 없는 칸은 세지 않아요."""
    h, w = weight.shape
    side = max(np.sqrt(h * w) / CELLS, CELL_SIDE)
    size = max(1, round(w / side)), max(1, round(h / side))
    average = lambda v: cv2.resize(v, size, interpolation=cv2.INTER_AREA)
    share = np.maximum(average(weight), 1e-6)
    dot = lambda p, q: average((p * q).sum(axis=2) * weight) / share
    ab, aa, bb = dot(a, b), dot(a, a), dot(b, b)
    whole = (ab * share).sum() / np.sqrt(max((aa * share).sum() * (bb * share).sum(), 1e-12))
    ma, mb = (average(v * weight[..., None]).reshape(*share.shape, 3) / share[..., None] for v in (a, b))
    inner = lambda pq, p, q: pq - (p * q).sum(axis=2)
    ab, aa, bb = inner(ab, ma, mb), inner(aa, ma, ma), inner(bb, mb, mb)
    use = (aa > 3 * MIN_DETAIL ** 2) & (share > 0.3)
    return float(whole), float((ab / np.sqrt(np.maximum(aa * bb, 1e-6)))[use].mean()) if use.any() else float(whole)


def _grid(low, high, step, wrap=False):
    """low부터 high까지 step 이하의 고른 간격. wrap이면 양 끝이 같은 각도라서 하나만 쓰고, 반대 방향끼리 짝이 맞게 짝수로 나눠요."""
    n = int(np.ceil((high - low) / step - 1e-9))
    n += n % 2 if wrap else 0
    return np.linspace(low, high, n + 1)[:n if wrap else None] if n else np.array([(low + high) / 2])


def _span(name, pair):
    try:
        low, high = (float(v) for v in pair)
    except (TypeError, ValueError):
        raise ValueError(f"{name}는 (최소, 최대)여야 해요: {pair!r}") from None
    if not (np.isfinite([low, high]).all() and low <= high):
        raise ValueError(f"{name}는 (최소, 최대)이고 최소가 더 클 수 없어요: {pair!r}")
    return low, high


def _alpha(image):
    """투명도(uint8). 없으면 None"""
    if hasattr(image, "getbands"):
        if "A" not in image.getbands() and "transparency" not in getattr(image, "info", {}):
            return None
        image = image.convert("RGBA")
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[2] != 4:
        return None
    a = a[..., 3]
    if a.dtype == np.uint16:
        return (a >> 8).astype(np.uint8)
    if a.dtype.kind == "f":
        a = a * (255 if a.max() <= 1 else 1)
    return np.clip(a, 0, 255).astype(np.uint8)
