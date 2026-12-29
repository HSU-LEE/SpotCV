"""도형 인식기. 색을 몰라도 가장자리만 보고 삼각형, 사각형, 원 등을 찾아요.

    for d in spotcv.detect(image, "shape"):
        print(d.label, d.center, d.data)

1. 가장자리로 그림을 조각내고, 조각의 둘레를 후보로 삼아요.
2. 후보에 변이나 타원을 맞추고, 원본 그림에서 가장자리를 픽셀보다 촘촘히 다시 재서 고쳐요.
3. 둘레의 거의 전부에 진짜 가장자리가 있을 때만 답해요. 가려지거나 잘린 도형은 말하지 않아요.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ..image import fit_within
from ..registry import Detector, register
from ..types import Detection

__all__ = ["ShapeDetector"]

SHAPES = ("triangle", "square", "rectangle", "pentagon", "hexagon", "circle", "ellipse", "star")
ALIASES = {"triangle": "삼각형 세모", "square": "정사각형", "rectangle": "직사각형", "pentagon": "오각형", "hexagon": "육각형", "circle": "원 동그라미",
           "ellipse": "타원", "star": "별"}
_CANONICAL = {word: (name,) for name, words in ALIASES.items() for word in (name, *words.split())}
_CANONICAL.update({word: ("square", "rectangle") for word in ("사각형", "네모")})

WORK_SIDE = 1280        # 더 큰 그림은 줄여서 후보를 찾고, 자리는 원본에서 재요.
MIN_SHARE = 0.0005      # 기본 min_area: 그림 넓이의 0.05% (960x720에서 약 19x19px)
MIN_WIDTH = 9           # 짧은 쪽이 이보다 짧으면(px) 어떤 도형인지 말할 만큼 점이 없어요.

# 가장자리. 매끈하게 한 그림에서 계단 h의 Sobel 값은 약 2.2h예요.
SMOOTH = 1.2
MIN_EDGE = 13.0         # 밝기 6단계짜리 계단
NOISE_EDGE = 3.5        # 잡음의 Sobel 값(표준편차)의 몇 배부터 가장자리로 볼지. 정규분포에서 우연히 넘을 확률은 0.2%
EDGE_LEVELS = 1.0, 2.5, 6.0     # 약한 테두리는 낮은 문턱에서, 그림자나 무늬가 붙은 뚜렷한 테두리는 높은 문턱에서 닫혀요.

# 맞추기와 확인
REACH = 5.0, 2.5        # 둘레에서 이만큼(px) 안팎으로 가장자리를 찾아요. 두 번째는 고친 자리에서 다시
MAX_POINTS = 180        # 후보 하나에서 재는 둘레 점의 수
STEP = 0.5              # 둘레를 가로질러 재는 간격(px)
BESIDE, FAR = 2.5, 6.0  # 가장자리 양옆으로 이만큼(px) 떨어진 곳의 색을 견줘요.
SHARP = 0.5             # 가까운 차이/먼 차이. 고르게 변하는 그러데이션은 0.42, 많이 흐린(σ=2.7px) 가장자리도 0.65
MIN_CONTRAST = 5.0      # 양옆의 밝기 차이(0~255)
NOISE_CONTRAST = 2.5    # 잡음(표준편차)의 몇 배까지는 우연으로 볼지
CORNER_SHARE = 0.08     # 변의 양 끝 8%는 이웃 변과 섞여서 재지 않아요.
TIP_SHARE = 0.2         # 별의 끝은 뾰족해서 흐리면 더 많이 섞여요.
STRAY, MAX_ROUNDS = 1.0, 10             # 변에 직선을 맞출 때 이만큼(px) 벗어난 점은 절반만 믿어요. 되풀이하는 횟수의 한계
SETTLED = 0.2           # 고친 둘레가 이만큼(px)도 안 움직였으면 다 맞은 거예요.
FIT_PX, FIT_SHARE = 1.0, 0.008          # 맞은 점으로 볼 거리: 1px, 큰 도형은 크기의 0.8% (렌즈에 휜 만큼)
MIN_COVER, MIN_SIDE_COVER = 0.85, 0.7   # 가장자리가 있어야 하는 비율: 전체, 가장 나쁜 변

# 이름
RIGHT_ANGLE = 8         # 직각에서 이만큼(도)까지는 사각형. 넘으면 사다리꼴이나 평행사변형이라 답하지 않아요.
SQUARE_RATIO, ROUND_RATIO = 0.93, 0.93  # 짧은 쪽/긴 쪽이 이보다 크면 정사각형, 원
THIN = 0.18             # 짧은 쪽/긴 쪽이 이보다 작으면 도형이 아니라 선
SIDE_RATIO = 0.4        # 오각형·육각형의 가장 짧은 변/평균 변
CORNER_ANGLES = {3: (20, 130), 5: (70, 145), 6: (85, 155)}      # 안쪽 각의 범위(도). 정오각형 108, 정육각형 120
SAME_EDGE = 3           # 후보 둘레는 진짜 가장자리에서 2px쯤 안이나 밖에 생겨요. 3px 안이면 같은 가장자리
SEE_THROUGH = 12        # 안쪽 색과 바깥 배경색이 이만큼도 다르지 않으면 고리의 구멍
OPEN_SHARE = 0.25       # 도형 바로 바깥의 색이 조금 떨어진 둘레에서도 이만큼 보이면 바탕색이에요.
LETTER_SIDE = 60        # 이보다 큰(px) 것은 글자가 아니라 도형으로 봐요.
CRISP = 0.9             # 이 점수를 넘으면 또렷이 맞은 것. 작아도 이만큼 또렷한 사각형은 글자보다 칸이나 단추예요.
SAME_CENTER, SAME_SIZE = 0.12, 0.8      # 가운데가 크기의 12% 안이고 크기가 80% 이상이면 같은 것의 안팎 테두리


@register("shape")
class ShapeDetector(Detector):
    """삼각형, 정사각형, 직사각형, 오각형, 육각형, 원, 타원, 별(꼭짓점 다섯)을 찾아요.

    shapes    None(전부), 이름 하나, 또는 이름 목록. "원", "사각형" 같은 한국어도 돼요.
    min_area  이보다 작은 도형은 버려요(px²). None이면 그림 넓이의 0.05%

    결과: polygon은 다각형이면 꼭짓점, 원과 타원이면 둘레 점. score는 둘레가 얼마나 또렷하고 잘 맞는지.
    angle은 직사각형과 타원은 긴 쪽의 방향(0~180도), 다른 다각형은 변의 방향을 한 번 겹치는 각(정사각형 90도,
    오각형 72도 등)으로 나눈 나머지, 원은 None. 모두 반시계 방향이에요.
    data는 sides(변의 수, 둥글면 0), bgr(안쪽 색), 원의 radius, 타원의 axes [긴 지름, 짧은 지름], 사각형의 width와 height.
    화면 가장자리에 잘린 도형과 가려진 도형은 답하지 않아요.
    """

    def __init__(self, shapes=None, min_area=None):
        if min_area is not None and not min_area > 0:
            raise ValueError(f"min_area는 0보다 커야 해요: {min_area}")
        self.shapes = _names(shapes)
        self.min_area = min_area

    def _detect(self, bgr):
        least = MIN_SHARE * bgr.shape[0] * bgr.shape[1] if self.min_area is None else self.min_area
        if min(bgr.shape[:2]) < MIN_WIDTH + 4:
            return []
        small, _ = fit_within(bgr, WORK_SIDE)
        scale = np.array([bgr.shape[1] / small.shape[1], bgr.shape[0] / small.shape[0]])
        contrast = max(MIN_CONTRAST, NOISE_CONTRAST * _noise(bgr))
        found, tried = [], np.empty((0, 6))
        for contour in _regions(small, 0.7 * least / scale.prod()):
            # 같은 테두리가 문턱마다, 안팎으로 거듭 나와요. 이미 해 본 것은 건너뛰어요.
            x, y, w, h = cv2.boundingRect(contour)
            place = np.array([x, y, x + w - 1, y + h - 1, np.sqrt(cv2.contourArea(contour)) / 2])
            if (np.abs(tried[:, :5] - place).max(1) <= tried[:, 5]).any():
                continue
            fits = [_refine(bgr, _scaled(m, scale), contrast, scale.max(), 0.95 * least) for m in _guesses(contour)]
            named = [(f, d) for f, d in ((f, _describe(bgr, f)) for f in fits if f) if d]
            if named:
                best = max(named, key=lambda n: n[1].score)
                found.append(best)
            sure = named and best[1].score > CRISP          # 어설프게 맞았으면 반대쪽 둘레로도 해 보고 나은 것을 골라요.
            tried = np.vstack([tried, [*_place(best[1].polygon, scale), SAME_EDGE] if sure else [*place, 1]])
        return [d for f, d in _distinct(found) if d.label in self.shapes and d.area >= least and not _is_letter(bgr, d, f.outside)]


def _place(outline, scale):
    p = (outline + 0.5) / scale - 0.5
    return np.array([*p.min(0), *p.max(0), np.sqrt(cv2.contourArea(p.astype(np.float32))) / 2])


def _names(shapes):
    if shapes is None:
        return SHAPES
    try:
        words = [str(s).strip().lower() for s in ([shapes] if isinstance(shapes, str) else shapes)]
    except TypeError:
        raise ValueError(f"shapes에는 도형 이름이나 이름 목록을 주세요: {shapes!r}") from None
    if not words:
        raise ValueError("찾을 도형을 하나 이상 적어 주세요. 전부 찾으려면 shapes를 비워 두세요")
    for w in words:
        if w not in _CANONICAL:
            raise ValueError(f"{w!r}은(는) 모르는 도형이에요. 쓸 수 있는 이름: {', '.join(SHAPES)}")
    return tuple(dict.fromkeys(name for w in words for name in _CANONICAL[w]))


# ---------------------------------------------------------------- 1. 후보
def _noise(bgr):
    """잡음의 표준편차. 경계와 완만한 변화는 상쇄하는 필터(Immerkaer)의 중앙값으로 재요."""
    y, x = (max(0, (n - 1000) // 2) for n in bgr.shape[:2])     # 큰 그림은 가운데 1000px만. 줄이면 잡음도 줄어들어서요.
    gray = cv2.cvtColor(bgr[y:y + 1000, x:x + 1000], cv2.COLOR_BGR2GRAY)
    d = np.abs(cv2.filter2D(gray, cv2.CV_16S, np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])))
    # 정수라서 세어 보면 돼요. 줄 세우는 것보다 몇 배 빨라요.
    count = cv2.calcHist([d.astype(np.uint16)], [0], None, [2048], [0, 2048]).ravel().cumsum()
    return float(np.searchsorted(count, d.size / 2)) / 0.6745 / 6


def _regions(bgr, least):
    """가장자리로 둘러싸인 조각의 바깥 둘레와 구멍 둘레"""
    smooth = cv2.GaussianBlur(bgr, (0, 0), SMOOTH)
    dx, dy = (cv2.Sobel(smooth, cv2.CV_16S, *order) for order in ((1, 0), (0, 1)))
    # 픽셀마다 가장 많이 변한 채널을 써요. 밝기가 같고 색만 다른 경계도 보여요.
    (dx, *more_x), (dy, *more_y) = cv2.split(dx), cv2.split(dy)
    strength = np.abs(dx) + np.abs(dy)
    for x, y in zip(more_x, more_y):
        size = np.abs(x) + np.abs(y)
        better = cv2.compare(size, strength, cv2.CMP_GT)
        cv2.copyTo(x, better, dx)
        cv2.copyTo(y, better, dy)
        strength = cv2.max(strength, size)
    size = np.hypot(*(d[::2, ::2].astype(np.float32) for d in (dx, dy)))
    base = max(MIN_EDGE, NOISE_EDGE * float(np.median(size)) / 1.177)      # 1.177: 레일리 분포의 중앙값/σ
    h, w = dx.shape
    for level in EDGE_LEVELS:
        edges = cv2.Canny(dx, dy, 0.5 * base * level, base * level, L2gradient=True)
        flat = cv2.bitwise_not(cv2.dilate(edges, np.ones((3, 3), np.uint8)))
        for c in cv2.findContours(flat, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[-2]:
            if len(c) < 20:
                continue
            x, y, cw, ch = cv2.boundingRect(c)
            cut = x <= 1 or y <= 1 or x + cw >= w - 1 or y + ch >= h - 1
            if not cut and min(cw, ch) >= MIN_WIDTH - 4 and cv2.contourArea(c) >= least - 2 * len(c):
                yield c


@dataclass(eq=False)
class _Model:
    corners: np.ndarray = None      # 다각형: 꼭짓점 (N, 2). 화면에서 시계 방향
    ellipse: tuple = None           # 타원: (cx, cy, 반지름 a, 반지름 b, 기울기 라디안)

    def sample(self):
        """(둘레 점, 바깥쪽 단위벡터, 변 번호)"""
        if self.ellipse is not None:
            cx, cy, a, b, turn = self.ellipse
            n = int(np.clip(np.pi * (a + b), 24, MAX_POINTS))
            t = np.arange(n) * 2 * np.pi / n
            local, out = np.stack([a * np.cos(t), b * np.sin(t)], 1), np.stack([np.cos(t) / a, np.sin(t) / b], 1)
            R = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
            return local @ R + (cx, cy), (out / np.linalg.norm(out, axis=1, keepdims=True)) @ R, t * 0
        p = self.corners
        d = _next(p) - p
        length = np.hypot(*d.T)
        end = TIP_SHARE if len(p) == 10 else CORNER_SHARE
        n = np.maximum(length * (1 - 2 * end) / max(1.0, length.sum() / MAX_POINTS), 5).astype(int)     # 변마다 점의 수
        sides = np.repeat(np.arange(len(p)), n)
        t = end + (1 - 2 * end) * (np.arange(len(sides)) - (n.cumsum() - n)[sides]) / (n - 1)[sides]
        out = np.stack([d[:, 1], -d[:, 0]], 1) / np.maximum(length, 1e-6)[:, None]
        return p[sides] + t[:, None] * d[sides], out[sides], sides

    def distance(self, q, sides):
        """점마다 이 도형의 둘레까지 거리(부호 있음)"""
        if self.ellipse is not None:
            cx, cy, a, b, turn = self.ellipse
            x, y = (q - (cx, cy)).T
            u, v = x * np.cos(turn) + y * np.sin(turn), -x * np.sin(turn) + y * np.cos(turn)
            return ((u / a) ** 2 + (v / b) ** 2 - 1) / np.maximum(2 * np.hypot(u / a ** 2, v / b ** 2), 1e-6)
        d = _next(self.corners) - self.corners
        n = np.stack([d[:, 1], -d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        return ((q - self.corners[sides]) * n[sides]).sum(1)

    @property
    def outline(self):
        return self.sample()[0] if self.ellipse is not None else self.corners

    @property
    def size(self):
        """(긴 변, 짧은 변)"""
        if self.ellipse is not None:
            return 2 * max(self.ellipse[2:4]), 2 * min(self.ellipse[2:4])
        sides = cv2.minAreaRect(self.corners.astype(np.float32))[1]
        return max(sides), min(sides)

    @property
    def area(self):
        return math.pi * self.ellipse[2] * self.ellipse[3] if self.ellipse is not None else abs(_signed_area(self.corners))


def _scaled(model, scale):
    if model.ellipse is not None:       # 가로세로 배율 차이는 반올림 때문이라 아주 작아요.
        cx, cy, a, b, turn = model.ellipse
        k = float(np.sqrt(scale.prod()))
        return _Model(ellipse=((cx + 0.5) * scale[0] - 0.5, (cy + 0.5) * scale[1] - 0.5, a * k, b * k, turn))
    return _Model(corners=(model.corners + 0.5) * scale - 0.5)


def _guesses(contour):
    """둘레 하나를 설명할 수 있는 도형들. 여기서는 넉넉하게 고르고 _refine이 걸러요."""
    length = cv2.arcLength(contour, True)
    solid = cv2.contourArea(contour) / max(cv2.contourArea(cv2.convexHull(contour)), 1)
    if solid > 0.9:
        wanted = 3, 4, 5, 6
        (cx, cy), (w, h), turn = cv2.fitEllipse(contour)
        if min(w, h) > 0 and np.isfinite([cx, cy, w, h]).all():
            m = _Model(ellipse=(cx, cy, w / 2, h / 2, np.radians(turn)))
            if np.mean(np.abs(m.distance(contour[:, 0].astype(float), None)) < max(2.0, 0.012 * length)) > 0.9:
                yield m
    elif 0.35 < solid < 0.8:
        wanted = 10,
    else:
        return
    seen = set()
    for share in (0.012, 0.02, 0.03, 0.045):
        p = cv2.approxPolyDP(contour, max(2.0, share * length), True).reshape(-1, 2).astype(np.float64)
        if len(p) < wanted[0]:
            break
        if len(p) not in wanted or len(p) in seen:
            continue
        seen.add(len(p))
        yield _Model(corners=p if _signed_area(p) > 0 else p[::-1].copy())


def _next(a):
    """하나씩 다음 것. np.roll(a, -1, 0)과 같고 열 배쯤 빨라요."""
    return np.concatenate([a[1:], a[:1]])


def _signed_area(p):
    x, y = p.T
    return float((x * _next(y) - _next(x) * y).sum() / 2)


# ---------------------------------------------------------------- 2. 원본에서 다시 재기
@dataclass(eq=False)
class _Fit:
    model: _Model
    score: float
    inside: np.ndarray      # 둘레 바로 안쪽과 바깥쪽의 색
    outside: np.ndarray


def _apart(a, b):
    """두 색의 차이: 세 채널 중 가장 큰 것"""
    d = np.abs(a - b)
    return np.maximum(np.maximum(d[..., 0], d[..., 1]), d[..., 2])


def _measure(bgr, model, reach):
    """둘레를 가로질러 읽고, 색이 가장 크게 바뀌는 자리를 찾아요. (자리, 변 번호, 양옆 차이, 또렷함, 안쪽 색, 바깥쪽 색)"""
    points, normals, sides = model.sample()
    half = reach + FAR + 1
    t = np.arange(-half, half + STEP / 2, STEP)
    x, y = ((p[:, None] + t * n[:, None]).astype(np.float32) for p, n in zip(points.T, normals.T))
    strip = cv2.remap(bgr, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    strip = cv2.GaussianBlur(strip, (0, 0), sigmaX=0.8 / STEP, sigmaY=1.2)
    one = int(1 / STEP)
    near = np.flatnonzero(np.abs(t) <= reach)
    st, first, last = t[near], near[0], near[-1] + 1
    slope = _apart(strip[:, first + one:last + one], strip[:, first - one:last - one])
    k = (slope * np.exp(-0.5 * (st / reach) ** 2).astype(np.float32)).argmax(1)      # 비슷하면 짐작한 자리에 가까운 쪽
    rows, k = np.arange(len(k)), np.minimum(np.maximum(k, 1), len(st) - 2)
    a, b, c = slope[rows, k - 1], slope[rows, k], slope[rows, k + 1]
    bend = a - 2 * b + c
    peaked = bend < -1e-6
    offset = st[k] + np.where(peaked, np.minimum(np.maximum(0.5 * (a - c) / np.where(peaked, bend, -1), -1), 1), 0) * STEP
    column = np.rint((offset + half + np.array([[-FAR], [-BESIDE], [BESIDE], [FAR]])) / STEP).astype(int)
    far_in, inside, outside, far_out = strip[rows, np.minimum(np.maximum(column, 0), len(t) - 1)]
    step, wide = _apart(inside, outside), _apart(far_in, far_out)
    return points + offset[:, None] * normals, sides, step, step / np.maximum(wide, 1e-3), inside, outside


def _refine(bgr, model, contrast, scale, least):
    """가장자리에 맞춰 고친 _Fit. 둘레에 가장자리가 모자라거나 넓이가 least보다 작으면 None"""
    for i, reach in enumerate(REACH):
        reach = min(reach * (scale if i == 0 else 1), max(1.5, 0.2 * model.size[1]))
        spots, sides, step, sharp, inside, outside = _measure(bgr, model, reach)
        good = step >= contrast
        if good.mean() < 0.6 * MIN_COVER:
            return None
        before, model = model, _solve(model, spots, sides, good)
        if model is None or model.size[1] < MIN_WIDTH or model.area < least:
            return None
    off = model.distance(spots, sides)
    if np.abs(off - before.distance(spots, sides)).max() > SETTLED:     # 마지막에 거의 안 움직였으면 다시 재도 같아요.
        spots, sides, step, sharp, inside, outside = _measure(bgr, model, REACH[-1])
        off = model.distance(spots, sides)
    if np.median(sharp) < SHARP:
        return None
    off = np.abs(off)
    limit = max(FIT_PX, FIT_SHARE * model.size[0])
    good = (step >= contrast) & (off <= limit)
    cover = good.mean()
    worst = min(good[sides == s].mean() for s in np.unique(sides))
    if cover < MIN_COVER or worst < MIN_SIDE_COVER:
        return None
    tight = 1 - float(np.sqrt((off[good] ** 2).mean())) / limit
    score = cover * (0.6 + 0.4 * tight) * (0.8 + 0.2 * min(1.0, float(np.median(step)) / 40))
    return _Fit(model, float(score), np.median(inside, axis=0), np.median(outside, axis=0))


def _solve(model, spots, sides, good):
    if model.ellipse is not None:
        keep = good
        for _ in range(2):          # 두 번째에는 동떨어진 점을 빼요.
            if keep.sum() < 12:
                return None
            origin = spots[keep].mean(0)        # 큰 좌표에서 float32가 정밀도를 잃지 않게
            (cx, cy), (w, h), turn = cv2.fitEllipse((spots[keep] - origin).astype(np.float32))
            if not np.isfinite([cx, cy, w, h]).all() or min(w, h) < MIN_WIDTH or max(w, h) > 1.5 * model.size[0]:
                return None
            fit = _Model(ellipse=(cx + origin[0], cy + origin[1], w / 2, h / 2, np.radians(turn)))
            off = np.abs(fit.distance(spots, sides))
            keep = good & (off <= max(FIT_PX, 2.5 * np.median(off[good])))
        return fit
    # 변마다 제 방향으로 간 거리(x)와 옆으로 벗어난 거리(y)에 직선을 맞춰요. 모든 변을 한꺼번에 풀어요.
    p = model.corners
    d = _next(p) - p
    d = d / np.hypot(*d.T)[:, None]
    normal = np.stack([d[:, 1], -d[:, 0]], 1)
    own = (sides == np.arange(len(p))[:, None]) & good
    if own.sum(1).min() < 4:
        return None
    q = spots - p[sides]
    x, y = (q * d[sides]).sum(1), (q * normal[sides]).sum(1)
    # 옆 물건의 가장자리에 붙은 점이 변의 한쪽 끝에 몰려 있어도 끌려가지 않게, 가운데 값에 가까운 점에서 시작해요.
    off = y - np.array([np.median(y[o]) for o in own])[sides]
    terms, own = np.stack([np.ones_like(x), x, x * x, y, x * y], 1), own.astype(float)
    for _ in range(MAX_ROUNDS):
        last = off
        n, sx, sxx, sy, sxy = ((own / (1 + (off / STRAY) ** 2)) @ terms).T
        tilt = (n * sxy - sx * sy) / (n * sxx - sx * sx)
        shift = (sy - tilt * sx) / n
        off = y - shift[sides] - tilt[sides] * x
        if np.abs(off - last).max() < 0.02:
            break
    a = d + tilt[:, None] * normal
    a = np.stack([-a[:, 1], a[:, 0]], 1) / np.hypot(*a.T)[:, None]
    c = (a * (p + shift[:, None] * normal)).sum(1)
    b, f = np.concatenate([a[-1:], a[:-1]]), np.concatenate([c[-1:], c[:-1]])       # 앞 변. 이 변과 만나는 곳이 꼭짓점이에요.
    det = b[:, 0] * a[:, 1] - b[:, 1] * a[:, 0]
    if np.abs(det).min() < 0.17:        # 두 변이 거의 나란하면(10도 안쪽) 꼭짓점이 없어요.
        return None
    corners = np.stack([f * a[:, 1] - b[:, 1] * c, b[:, 0] * c - f * a[:, 0]], 1) / det[:, None]
    if np.linalg.norm(corners - model.corners, axis=1).max() > 0.25 * model.size[0]:
        return None
    return _Model(corners=corners)


# ---------------------------------------------------------------- 3. 고르고 이름 붙이기
def _distinct(found):
    """한 물건의 안팎 테두리처럼 가운데와 크기가 같은 것을 하나로 줄여요."""
    kept = []
    for fit, d in sorted(found, key=lambda n: -n[1].area):      # 큰 것부터
        center, size = d.center, d.size[0]
        for other in kept:
            outer, big, big_center, big_size = other
            if math.dist(center, big_center) > SAME_CENTER * big_size:
                continue
            hole = d.label == big.label and np.abs(fit.inside - outer.outside).max() < SEE_THROUGH
            if not hole and size < SAME_SIZE * big_size:
                continue
            if hole or d.score <= 1.08 * big.score:     # 점수가 비슷하면 바깥 테두리
                break
            kept = [k for k in kept if k is not other]
        else:
            kept.append((fit, d, center, size))
    return [k[:2] for k in kept]


def _is_letter(bgr, d, outside):
    """글 속의 O, 0, 8, D 같은 것인지. 안쪽에 바깥 바탕이 비치는 작은 것 옆에 다른 획이 띄엄띄엄 있으면 글자로 봐요."""
    long, short = d.size
    if long > LETTER_SIDE or (d.label in ("square", "rectangle") and d.score > CRISP):
        return False
    near = d.crop(bgr, margin=0.8)
    corner = np.maximum(np.floor(d.polygon.min(0) - 0.8 * np.array(d.box[2:])), 0)
    outline = [np.rint(d.polygon - corner).astype(np.int32)]
    away = cv2.distanceTransform(cv2.polylines(np.full(near.shape[:2], 255, np.uint8), outline, True, 0), cv2.DIST_L2, 3)
    inside = cv2.fillPoly(np.zeros(near.shape[:2], np.uint8), outline, 1) > 0
    beyond = ~inside & (away > 3 + 0.3 * short)     # 제 획이 아닌 곳
    if not beyond.any():
        return False
    near = near.astype(np.float32)
    # 바탕색: 제 획 너머를 둘러봐서 도형 바로 바깥의 색이 이어지면 그 색. 거의 안 보이면 그것은 가느다란 획이었어요.
    # 촘촘히 늘어선 점들에서는 이웃 점이 넓이의 절반을 넘어서, 넓이만 보면 점의 색을 바탕으로 착각해요.
    around = beyond & (away < 6 + 0.3 * short)
    same = _apart(near[around], outside) < SEE_THROUGH
    ground = outside if same.size and same.mean() > OPEN_SHARE else np.median(near[beyond], axis=0)
    unlike = _apart(near, ground)
    stroke = unlike > np.percentile(unlike[inside | (away <= 3)], 90) / 2
    see_through = 1 - stroke[inside & (away > 2)].mean()
    return bool(see_through > 0.08 and 0.01 < stroke[beyond].mean() < 0.5)


def _describe(bgr, fit):
    """_Fit을 Detection으로. 목록에 있는 도형이 아니면 None"""
    m, long, short = fit.model, *fit.model.size
    outline, data, angle = m.outline, {}, None
    if short < THIN * long:
        return None
    if m.ellipse is not None:
        cx, cy, a, b, turn = m.ellipse
        data["sides"] = 0
        if short >= ROUND_RATIO * long:
            label, data["radius"] = "circle", round((a + b) / 2, 3)
        else:
            label, data["axes"] = "ellipse", [round(long, 3), round(short, 3)]
            angle = np.degrees(-(turn if a >= b else turn + np.pi / 2)) % 180
    else:
        n = len(m.corners)
        d = _next(m.corners) - m.corners
        length = np.linalg.norm(d, axis=1)
        heading = np.arctan2(-d[:, 1], d[:, 0])
        inner = 180 - np.degrees((heading - np.roll(heading, -1) + np.pi) % (2 * np.pi) - np.pi)
        label = _polygon_name(m.corners, length, inner)
        if label is None:
            return None
        data["sides"] = n
        if label == "rectangle":
            pair = [length[[0, 2]].mean(), length[[1, 3]].mean()]
            data["width"], data["height"] = round(float(max(pair)), 3), round(float(min(pair)), 3)
            along = d[0] - d[2] if pair[0] >= pair[1] else d[1] - d[3]
            angle = np.degrees(np.arctan2(-along[1], along[0])) % 180
        else:
            if label == "square":
                data["width"] = data["height"] = round(float(length.mean()), 3)
            if label == "star":         # 별은 가운데에서 뾰족한 끝을 보는 방향
                tips = m.corners[::2] if inner[0] < 180 else m.corners[1::2]
                arm = tips - m.corners.mean(0)
                n, heading, length = 5, np.arctan2(-arm[:, 1], arm[:, 0]), np.ones(5)
            turn = 2 * np.pi / n
            angle = np.degrees(np.angle((length * np.exp(1j * n * heading)).sum()) / n) % np.degrees(turn)
    if outline.min() < -0.5 or (outline.max(0) > np.array(bgr.shape[1::-1]) - 0.5).any():
        return None
    data["bgr"] = [int(np.clip(round(float(v)), 0, 255)) for v in fit.inside]
    return Detection(label, fit.score, outline, angle=angle, data=data)


def _polygon_name(corners, length, inner):
    n = len(corners)
    if n == 10:
        tips = inner[::2] if inner[0] < 180 else inner[1::2]
        dents = inner[1::2] if inner[0] < 180 else inner[::2]
        arms = np.linalg.norm(corners - corners.mean(0), axis=1)
        even = arms[::2].std() < 0.1 * arms[::2].mean() and arms[1::2].std() < 0.1 * arms[1::2].mean()
        return "star" if (tips < 90).all() and (dents > 190).all() and even else None
    if n == 4:
        if np.abs(inner - 90).max() > RIGHT_ANGLE:
            return None
        pair = sorted((length[[0, 2]].mean(), length[[1, 3]].mean()))
        return "square" if pair[0] >= SQUARE_RATIO * pair[1] else "rectangle"
    low, high = CORNER_ANGLES[n]
    if inner.min() < low or inner.max() > high or (n > 3 and length.min() < SIDE_RATIO * length.mean()):
        return None
    return {3: "triangle", 5: "pentagon", 6: "hexagon"}[n]
