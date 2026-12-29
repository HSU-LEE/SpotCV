"""사진 한 장에서 등록할 물건만 오려 내요.

    view = cut_out(photo, box=(x, y, w, h))         # 물건을 넉넉히 감싼 상자
    view = cut_out(photo, background=empty)         # 같은 자리의 빈 배경 사진
    view = cut_out(photo)                           # 단순한 배경에 물건 하나만 있는 사진
    view = cut_out(photo, polygon=points)           # 사람이 그린 둘레. mask=도 돼요.

하는 일은 넷이에요. (1) 상자 둘레를 보고 배경의 색을 배우고, (2) 배경과 다른 곳을 여러 방법으로 골라 보고,
(3) 고른 둘레가 사진의 가장자리와 가장 잘 맞는 것을 뽑고, (4) 돌려줄 크기에서 둘레를 다시 다듬어요.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..errors import LearnError
from ..image import as_bgr, fit_within
from .base import View

VIEW_SIDE = 640         # 돌려주는 그림의 긴 변(px). 엔진은 이보다 자세한 그림이 필요 없어요.
BOXED_SIDE = 200        # 상자만 있을 때 모양을 고르는 그림의 긴 변(px). 잡음이 줄고, 후보가 많아도 0.5초 안에 끝나요.
RAYS, REACH = 120, np.linspace(0.08, 1.06, 50, dtype=np.float32)       # 상자 한가운데에서 뻗는 방향의 수, 상자의 변을 1로 본 거리
WORK_SIDE = 360         # 물건을 고르는 그림의 긴 변(px). GrabCut이 0.1초쯤 걸리는 크기예요.
SEEK_SIDE = 640         # 상자가 없을 때 물건의 자리를 찾는 그림의 긴 변(px)
MIN_SIDE = 24           # 물건의 긴 변이 이보다 짧으면 알아볼 모양이 남지 않아요.
MARGIN, MIN_MARGIN = 0.10, 8        # 물건 둘레에 남기는 배경: 긴 변의 몇 배, 최소 몇 px
RING = 0.18             # 배경을 배우는 띠의 너비: 상자 긴 변의 몇 배
RING_GAP = 0.02         # 상자를 조금 안쪽에 그려도 물건이 띠에 덜 들어오게 띄우는 거리

NOISE = 3.5             # 카메라 잡음과 압축으로 배경이 흔들리는 정도(밝기 단계). 이보다 작게는 믿지 않아요.
FAR = 5.0               # 배경 색에서 표준편차의 몇 배만큼 멀면 배경이 아닌지
FAR_MAX = 9.0           # 배경 띠가 들쭉날쭉할 때 FAR를 여기까지만 올려요.
ROUGH = 30.0            # 배경의 흔들림(표준편차)이 이보다 크면 한 가지 배경으로 보지 않아요.
SHADOW = 0.55           # 그림자는 배경을 이 배율까지만 어둡게 해요.
EDGE = 24.0             # 둘레 안팎의 색 차이(BGR 거리)가 이만큼이면 진짜 가장자리. 그림자의 흐린 경계는 16쯤이에요.
PRINT = 0.12            # 구멍 안에 배경과 다른 색이 이보다 많으면 구멍이 아니라 글자가 있는 이름표예요.
SPECK = 0.02            # 가장 큰 조각의 이만큼보다 작은 조각은 티끌
RIVAL = 0.25            # 떨어진 조각이 가장 큰 조각의 이만큼 이상이면 다른 물건
PLAIN = 0.85            # 배경 띠의 이만큼이 한 가지 바탕이면 단순한 배경
LOOSE = 0.15            # 상자의 한쪽에 이보다 넓은(상자 변의 몇 배) 빈 자리가 남으면, 사람이 감싼 물건이 아닐 거예요.
BARS, BAR_SIZES = 3, (0.86, 0.93, 1.0)         # 비스듬한 막대 후보의 수, 상자가 넉넉한 정도마다 하나씩 대 봐요.
CRISP, SLACK = 0.5, 0.03    # 단순한 배경에서 색으로 찾은 깔끔한 둘레와 견줄 때, 가장자리에 더 얹는 무게와 봐주는 점수
HUES = 20               # 안팎의 색 구성을 견줄 때 쓰는 대표 색의 수
# _Boxed.looks()의 무게: 가장자리, 두고 온 물건 색, 변에 안 닿음, 볼록함, 안팎의 색이 닮음, 상자의 변을 따라감, 안쪽이 배경 색.
# 실제 사진 324장의 후보 18가지에서, 고른 후보와 정답의 평균 겹침이 가장 커지게 맞췄어요. 물건 넷씩 빼고 맞춰도 무게가 거의 같아요.
LOOKS = (0.45, -0.32, -0.5, 0.41, -0.28, -0.3, -0.07)
SQUARE = 0.75           # 네 변의 이만큼이 가장자리와 맞아야 네모난 물건. 배경과 색이 같은 무늬가 닿은 곳은 어긋날 수 있어요.
SURE_SQUARE = 0.9       # 네 변이 이만큼 맞으면 무늬가 파먹힌 것이라 보고 네모를 믿어요. 진짜 책은 0.93이 넘고, 머그컵을 네모로 본 것은 0.83이에요.
GOOD = 0.5              # 이보다 낮은 점수는 물건을 가려내지 못한 것
AGREE = 0.75            # 두 방법의 모양이 이만큼 겹치면 같은 것을 본 거예요.
THIN = 6                # 상자의 짧은 변이 이보다 짧으면(줄인 그림의 px) 안을 가를 수 없어요.
GROW = 7                # 고른 모양을 3px 넓혀요. 물건을 잃는 것이 배경을 조금 담는 것보다 나빠요.
FAINT = 0.25            # 둘레가 가장자리와 맞는 몫이 우연보다 이만큼도 낫지 않으면 물건을 가려내지 못한 것. 잔디나 자갈에서는 0.17까지 나와요.
ASK_BOX = "물건을 감싸는 상자(box=(x, y, w, h))를 주세요"


def cut_out(image, box=None, polygon=None, mask=None, background=None) -> View:
    """물건만 오린 View를 돌려줘요. 오릴 수 없으면 이유를 담은 LearnError를 내요.

    box         물건을 감싼 상자 (x, y, w, h). 조금 넉넉해도, 딱 맞아도 돼요.
    polygon     물건의 둘레 점 (N, 2). 그대로 믿어요.
    mask        사진과 같은 크기의 배열. 물건이 True(또는 255)예요. 그대로 믿어요.
    background  물건만 치우고 같은 자리에서 찍은 사진. box와 함께 줘도 돼요.
    box, polygon, mask는 하나만 줘요. 돌려주는 그림의 긴 변은 640px 이하로 줄어요.
    """
    return cut_out_with_quality(image, box, polygon, mask, background)[0]


def cut_out_with_quality(image, box=None, polygon=None, mask=None, background=None):
    """cut_out()과 같지만 (View, 믿을 만한 정도 0~1, 설명)을 돌려줘요. 0.5 미만이면 상자를 통째로 쓴 거예요."""
    cut = _cut(as_bgr(image), box, polygon, mask, background)
    return cut.view, cut.quality, cut.note


@dataclass(eq=False)
class _Cut:
    view: View
    quality: float
    note: str
    place: tuple        # View가 사진에서 차지하는 자리 (x0, y0, x1, y1)


def _cut(photo, box, polygon, mask, background) -> _Cut:
    _check_size(*photo.shape[1::-1])
    if sum(v is not None for v in (box, polygon, mask)) > 1:
        raise LearnError("box, polygon, mask 중 하나만 주세요")
    if mask is not None or polygon is not None:
        given = _given_mask(mask, photo.shape) if mask is not None else _given_polygon(polygon, photo.shape)
        return _finish(photo, given, (0, 0, photo.shape[1], photo.shape[0]), None, 1.0, "직접 준 둘레를 썼어요", refine=False)
    empty = None
    if background is not None:
        empty = as_bgr(background)
        if empty.shape != photo.shape:
            raise LearnError(f"배경 사진의 크기가 달라요: 사진 {photo.shape[1]}x{photo.shape[0]}, 배경 {empty.shape[1]}x{empty.shape[0]}. "
                             "같은 자리에서 같은 카메라로 찍어 주세요")
        empty = _match_background(photo, empty)
    alone = box is None
    x0, y0, x1, y1 = _seek(photo, empty) if alone else _given_box(box, photo.shape)
    return _cut_in_box(photo, (x0, y0, x1, y1), empty, alone)


# ---------------------------------------------------------------- 받은 값 살피기
def _given_box(box, shape):
    """화면 안으로 자른 정수 상자 (x0, y0, x1, y1)"""
    try:
        x, y, w, h = (float(v) for v in box)
    except (TypeError, ValueError):
        raise LearnError(f"상자는 (x, y, w, h) 숫자 네 개로 주세요: {box!r}") from None
    if not np.isfinite([x, y, w, h]).all():
        raise LearnError(f"상자에 숫자가 아닌 값이 있어요: {box!r}")
    if w <= 0 or h <= 0:
        raise LearnError(f"상자의 너비와 높이는 0보다 커야 해요: {box!r}. 왼쪽 위 점과 크기 (x, y, w, h)로 주세요")
    H, W = shape[:2]
    x0, x1 = (int(v) for v in np.clip([np.floor(x), np.ceil(x + w)], 0, W))
    y0, y1 = (int(v) for v in np.clip([np.floor(y), np.ceil(y + h)], 0, H))
    if x1 <= x0 or y1 <= y0:
        raise LearnError(f"상자가 사진 밖에 있어요: {box!r}, 사진은 {W}x{H}예요")
    _check_size(x1 - x0, y1 - y0)
    return x0, y0, x1, y1


def _given_polygon(polygon, shape):
    try:
        p = np.asarray(polygon, float)
    except (TypeError, ValueError):
        p = np.empty(0)
    if p.ndim == 3 and p.shape[1] == 1:         # cv2.findContours가 주는 모양
        p = p[:, 0]
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise LearnError("둘레는 점 (x, y)를 3개 이상 이어서 주세요")
    out = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(out, [np.rint(np.clip(p, -1e5, 1e5)).astype(np.int32)], 1)
    if not out.any():
        raise LearnError("둘레가 사진 밖에 있거나 넓이가 없어요. 사진의 px 좌표로 주세요")
    return _check_mask(out)


def _given_mask(mask, shape):
    m = np.asarray(mask)
    if m.ndim == 3 and m.shape[2] == 1:
        m = m[..., 0]
    if m.shape != tuple(shape[:2]):
        raise LearnError(f"마스크의 크기가 사진과 달라요: 마스크 {m.shape}, 사진 {tuple(shape[:2])}")
    m = m > (127 if m.dtype != bool and m.max() > 1 else 0)     # 0~255 마스크의 흐린 가장자리는 반을 기준으로 잘라요.
    if not m.any():
        raise LearnError("마스크가 비어 있어요. 물건이 있는 곳을 True로 칠해 주세요")
    return _check_mask(m.astype(np.uint8))


def _check_mask(m):
    _check_size(*cv2.boundingRect(m)[2:])
    return m


def _check_size(w, h):
    if max(w, h) < MIN_SIDE or min(w, h) < 3:
        raise LearnError(f"물건이 너무 작아요({w:.0f}x{h:.0f}px). 긴 쪽이 {MIN_SIDE}px보다 크게 나오도록 가까이에서 찍어 주세요")


# ---------------------------------------------------------------- 배경 배우기
class _Background:
    """배경의 색. 자리마다 다른 바탕(field) 하나와, 바탕으로 설명되지 않는 색 무리(blobs)예요."""

    def __init__(self, image, known, field=None):
        """image: float32 BGR, known: 배경이라고 믿는 곳(bool). field를 주면 그것을 바탕으로 써요(빈 배경 사진)."""
        self.blobs, self.field, self.slack = [], field, None
        colors = image[known]
        rest = np.ones(len(colors), bool)
        if field is None:
            self.field, close = _smooth_field(image, known)
            residual = colors - self.field[known]
        else:           # 카메라가 살짝 움직여도 되게, 이웃 px의 색 범위까지는 같은 것으로 봐요.
            near = np.ones((3, 3), np.uint8)
            self.slack = cv2.erode(field, near), cv2.dilate(field, near)
            residual = self._off(image)[known]
            size = np.abs(residual).max(axis=1)
            close = size <= max(3 * NOISE, 3 * np.median(size))
        spread = np.cov(residual[close].T) if close.sum() > 10 else np.eye(3) * 1e4
        self.uniform = 0.0                      # 띠에서 바탕 하나로 설명되는 만큼
        if close.mean() < 0.5 or np.sqrt(np.linalg.eigvalsh(spread)[-1]) > ROUGH:
            self.field = None
        else:
            self.whiten = _whitener(spread)
            rest = self._field_distance(image, SHADOW)[known] > FAR
            self.uniform = float(1 - rest.mean())
        if field is None and rest.sum() > max(0.03 * len(colors), 30):
            self._learn_blobs(colors[rest], len(colors))
        d = self.distance(image, SHADOW)[known]
        self.far = float(np.clip(1.15 * np.quantile(d, 0.98), FAR, FAR_MAX)) if len(d) else FAR

    def _learn_blobs(self, colors, total):
        some = np.ascontiguousarray(colors[::max(len(colors) // 4000, 1)], np.float32)
        k = min(8, len(some) // 10)
        if k < 1:
            return
        cv2.setRNGSeed(0)       # 같은 사진은 늘 같은 결과
        _, ids, centers = cv2.kmeans(some, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 2, cv2.KMEANS_PP_CENTERS)
        for i, c in enumerate(centers):
            own = some[ids.ravel() == i]
            if len(own) / len(some) * len(colors) >= 0.01 * total and len(own) > 5:
                self.blobs.append((c, _whitener(np.cov(own.T))))

    def _off(self, image):
        """바탕과의 차이. 바탕이 사진이면 이웃 px의 범위를 벗어난 만큼"""
        if self.slack is None:
            return image - self.field
        lo, hi = self.slack
        return np.maximum(image - hi, 0) + np.minimum(image - lo, 0)

    def _field_distance(self, image, darkest):
        d = _length(self._off(image) @ self.whiten)
        return d if darkest >= 1 else np.minimum(d, _shadow_distance(image, self.field, self.whiten, darkest))

    def distance(self, image, darkest=1.0):
        """배경에서 얼마나 먼지(표준편차의 배수). darkest가 1보다 작으면 그만큼까지 어두워진 배경도 배경이에요."""
        maps = [] if self.field is None else [self._field_distance(image, darkest)]
        for c, whiten in self.blobs:
            maps.append(_length((image - c) @ whiten) if darkest >= 1 else _shadow_distance(image, c, whiten, darkest))
        return np.min(maps, axis=0) if maps else np.full(image.shape[:2], FAR_MAX * 2, np.float32)


def _length(v):
    return np.sqrt(np.einsum("...i,...i", v, v))


def _whitener(spread):
    """곱하면 배경의 흔들림이 어느 쪽으로든 1이 되는 행렬"""
    values, axes = np.linalg.eigh(spread)
    return (axes / np.sqrt(np.maximum(values, 0) + NOISE ** 2)).astype(np.float32)


def _shadow_distance(image, color, whiten, darkest):
    """밝기만 darkest~1배로 바뀐 배경까지의 거리"""
    p, c = image @ whiten, np.asarray(color, np.float32) @ whiten
    k = np.clip(np.einsum("...i,...i", p, c) / np.maximum(np.einsum("...i,...i", c, c), 1e-6), darkest, 1)
    return _length(p - k[..., None] * c)


def _smooth_field(image, known):
    """배경의 띠를 지나는 매끈한 색 면(2차식). (면, 띠에서 면과 잘 맞는 곳)"""
    h, w = image.shape[:2]
    x, y = np.meshgrid(np.linspace(-1, 1, w, dtype=np.float32), np.linspace(-1, 1, h, dtype=np.float32))
    terms = np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], -1)
    A, b = terms[known], image[known]
    good = _length(b - np.median(b, axis=0)) < 2 * ROUGH        # 가장 흔한 색에서 시작해서 맞는 곳만 남겨요.
    for limit in (2 * ROUGH, 1.5 * ROUGH, 1.5 * ROUGH):
        if good.sum() < 30:
            break
        AtA = A[good].T @ A[good] + np.diag([0, 1, 1, 9, 9, 9]).astype(np.float32) * 1e-3 * good.sum()     # 휘는 쪽은 조금 억눌러요.
        coef = np.linalg.solve(AtA.astype(float), (A[good].T @ b[good]).astype(float)).astype(np.float32)
        off = _length(b - A @ coef)
        good = off < min(limit, max(3.5 * np.median(off[good]), 4 * NOISE))
    if good.sum() < 30:
        return np.full_like(image, np.median(b, axis=0)), good
    return terms @ coef, good


def _match_background(photo, empty):
    """빈 배경 사진의 밝기와 자리를 사진에 맞춰요."""
    small, k = fit_within(photo, SEEK_SIDE)
    small0, _ = fit_within(empty, SEEK_SIDE)
    gray, gray0 = (cv2.GaussianBlur(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32) for p in (small, small0))
    gain = np.median((small.astype(np.float32) + 1) / (small0.astype(np.float32) + 1), axis=(0, 1))
    if np.any(gain < 0.4) or np.any(gain > 2.5):
        raise LearnError("사진과 배경 사진의 밝기가 너무 달라요. 같은 자리에서 같은 조명으로 다시 찍어 주세요")
    dx = dy = 0.0
    if min(gray.shape) >= MIN_SIDE:         # 가는 띠 같은 사진에서는 밀린 만큼을 잴 수 없어요.
        (dx, dy), _ = cv2.phaseCorrelate(gray0 * float(gain.mean()), gray, cv2.createHanningWindow(gray.shape[::-1], cv2.CV_32F))
    if 0.2 < np.hypot(dx, dy) < 0.03 * max(gray.shape):         # 카메라가 살짝 밀린 만큼. 정말 더 잘 맞을 때만 옮겨요.
        move = lambda g, s: cv2.warpAffine(g, np.float32([[1, 0, dx * s], [0, 1, dy * s]]), g.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        off = lambda g: np.abs(gray - g * float(gain.mean())).clip(0, 40).mean()
        if off(move(gray0, 1)) < 0.9 * off(gray0):
            empty = move(empty, 1 / k)
    return np.clip(empty.astype(np.float32) * gain.astype(np.float32), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 상자가 없을 때 자리 찾기
def _seek(photo, empty):
    """물건 하나가 있는 자리 (x0, y0, x1, y1). 없거나, 여럿이거나, 분명하지 않으면 LearnError"""
    small, k = fit_within(photo, SEEK_SIDE)
    image = _smooth(small)
    h, w = image.shape[:2]
    if empty is None:
        band = max(4, round(0.05 * min(h, w)))
        known = np.ones((h, w), bool)
        known[band:-band, band:-band] = False
        model = _Background(image, known)
        if model.uniform < 0.9:         # 물건 한 귀퉁이가 닿는 정도는 괜찮지만, 이보다 많이 다르면 배경을 알 수 없어요.
            raise LearnError(f"배경이 복잡해서 어느 것이 물건인지 알 수 없어요. {ASK_BOX}")
    else:
        model = _Background(image, np.ones((h, w), bool), _smooth(fit_within(empty, SEEK_SIDE)[0]))
        if model.uniform < 0.4:
            raise LearnError("사진과 배경 사진이 서로 맞지 않아요. 카메라를 움직이지 말고 물건만 놓거나 치워 다시 찍어 주세요")
    other = (model.distance(image) > model.far).astype(np.uint8)     # 그림자도 들어와요. 상자가 조금 넉넉해질 뿐이라 괜찮아요.
    other = cv2.morphologyEx(other, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    join = 2 * max(2, round(0.015 * max(h, w))) + 1             # 줄무늬나 광택으로 끊긴 한 물건은 이어 줘요.
    joined = cv2.dilate(other, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (join, join)))
    n, ids = cv2.connectedComponents(joined)
    area = np.bincount(ids[other > 0], minlength=n)
    area[0] = 0
    order = np.argsort(-area)
    top = area[order[0]]
    if top / k ** 2 < MIN_SIDE ** 2 / 4:
        raise LearnError("배경과 다른 물건이 보이지 않아요. 물건 색과 다른 배경에서 찍거나, 물건의 둘레(polygon)를 주세요" if empty is None else
                         "사진과 배경 사진이 거의 같아요. 물건을 놓은 사진과 치운 사진이 맞는지 확인하세요")
    if n > 2 and area[order[1]] >= RIVAL * top:
        raise LearnError(f"떨어진 물건이 둘 이상 보여요. 하나만 놓고 찍거나, {ASK_BOX}")
    x, y, bw, bh = cv2.boundingRect(((ids == order[0]) & (other > 0)).astype(np.uint8))
    sides = (x <= 1) + (y <= 1) + (x + bw >= w - 1) + (y + bh >= h - 1)
    if sides >= 2:
        raise LearnError(f"물건이 사진 밖으로 나갔거나 배경이 고르지 않아요. 물건 둘레에 배경이 보이게 찍거나, {ASK_BOX}")
    pad = max(4, 0.04 * max(bw, bh))
    lo = np.floor((np.array([x, y]) - pad) / k)
    hi = np.ceil((np.array([x + bw, y + bh]) + pad) / k)
    size = np.array(photo.shape[1::-1])
    x0, y0, x1, y1 = (int(v) for v in (*np.clip(lo, 0, size), *np.clip(hi, 0, size)))
    return x0, y0, x1, y1


def _smooth(image):
    """잡음을 조금 눌러요. 가장자리가 밀리지 않을 만큼만"""
    return cv2.GaussianBlur(image, (0, 0), 0.8).astype(np.float32)


# ---------------------------------------------------------------- 상자 안에서 고르기
def _cut_in_box(photo, box, empty, alone):
    H, W = photo.shape[:2]
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0)
    ring = max(int(RING * side), 10)
    region = max(x0 - ring, 0), max(y0 - ring, 0), min(x1 + ring, W), min(y1 + ring, H)
    part = photo[region[1]:region[3], region[0]:region[2]]
    small, k = fit_within(part, WORK_SIDE)
    image = _smooth(small)
    h, w = image.shape[:2]
    bx = np.clip(np.rint((np.array([x0 - region[0], y0 - region[1], x1 - region[0], y1 - region[1]])) * k), 0, [w, h, w, h]).astype(int)
    inside = np.zeros((h, w), bool)
    inside[bx[1]:bx[3], bx[0]:bx[2]] = True
    known = cv2.dilate(inside.astype(np.uint8), np.ones((2 * max(1, round(RING_GAP * side * k)) + 1,) * 2, np.uint8)) == 0

    field = None if empty is None else _smooth(cv2.resize(empty[region[1]:region[3], region[0]:region[2]], (w, h), interpolation=cv2.INTER_AREA))
    whole = np.array([(bx[0], bx[1]), (bx[2] - 1, bx[1]), (bx[2] - 1, bx[3] - 1), (bx[0], bx[3] - 1)], np.float64)
    if known.sum() < 60:            # 상자가 사진 전체. 배경이 없으니 상자를 믿어요.
        if empty is None:
            return _finish(photo, inside.astype(np.uint8), region, whole, 0.4, "상자 둘레에 배경이 보이지 않아 상자를 통째로 썼어요", refine=False)
        known = np.ones((h, w), bool)
    model = _Background(image, known, field)
    plain, shade = model.distance(image), model.distance(image, SHADOW)
    if empty is not None and ((plain > model.far) & inside).sum() < 30:
        raise LearnError("상자 안에 배경 사진과 다른 것이 없어요. 상자의 자리와 두 사진을 확인하세요")

    simple = model.uniform >= PLAIN
    if empty is None and not alone and not simple:
        return _cut_boxed(photo, region, small, image, bx, whole, None)
    slopes = np.maximum(_length(image[:, 3:] - image[:, :-3])[1:-2], _length(image[3:] - image[:-3])[:, 1:-2])     # 3px 사이의 색 차이
    around = slopes[~inside[1:-2, 1:-2]]
    luck = float(_edge_like(around).mean()) if around.size else 0.0      # 배경 아무 데나 그어도 가장자리로 보이는 몫
    best = None
    for attempts in (_attempts, _color_groups):         # 단순한 배경에서는 앞의 것으로 안 될 때만 색 무리까지 봐요.
        if best is not None and best[0] >= GOOD and simple:
            break
        for start in attempts(small, inside, plain, shade, model.far):
            m = _tidy(start, shade, model.far, simple)
            if m is None:
                continue
            score = _score(image, m, shade, model.far, inside, bx, luck, None if simple else slopes)
            if best is None or score > best[0]:
                best = score, m
    if empty is None and not alone:
        return _cut_boxed(photo, region, small, image, bx, whole, best)
    quad, support = _best_quad(image, None if best is None else best[1], whole, (shade > model.far) & inside)
    if quad is not None and (best is None or support > 0.75 * best[0]):
        flat = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), np.rint(quad).astype(np.int32), 1)
        return _finish(photo, flat, region, quad, support, "")          # 네모난 것 안의 배경 색은 구멍보다 흰 종이나 이름표일 때가 많아서 뚫지 않아요.
    if best is None or best[0] < GOOD:
        if alone:
            raise LearnError(f"물건과 배경을 가르지 못했어요. 물건 색과 다른 배경에서 찍거나, {ASK_BOX}")
        return _finish(photo, inside.astype(np.uint8), region, whole, min(0.45, 0.0 if best is None else float(best[0])),
                       "물건과 배경을 가르지 못해 상자를 통째로 썼어요. 단순한 배경에서 찍거나 둘레(polygon)를 주면 더 정확해요", refine=False)
    if simple:
        return _finish(photo, best[1], region, None, best[0], "")
    # 배경에 여러 색이 있으면, 둘레가 가장자리와 맞아도 옆 물건의 가장자리일 수 있어요.
    return _finish(photo, best[1], region, None, max(0.7 * best[0], GOOD), "배경이 복잡해서 둘레가 틀렸을 수 있어요. 오린 그림을 확인하세요")


def _attempts(small, inside, plain, shade, far):
    """물건일 만한 곳을 여러 방법으로. 뒤에서 가장 잘 맞는 것을 골라요."""
    lit, dark = (shade > far) & inside, (plain > far) & inside
    yield lit                                   # 그림자는 배경으로
    yield dark                                  # 배경보다 어두운 것도 물건으로 (흰 배경의 회색 물건)
    if dark.sum() > 30:                         # 어두운 물건과 그 그림자를 가르는 자리
        level = np.minimum(plain * (255 / max(float(np.quantile(plain[dark], 0.98)), 1.0)), 255).astype(np.uint8)
        split, _ = cv2.threshold(level[dark], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        yield dark & (level > split)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2Lab)
    for seed in (lit, dark):
        if seed.sum() < 30 or (inside & ~seed).sum() < 30:
            continue
        m = np.where(seed, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        m[~inside] = cv2.GC_BGD
        cv2.setRNGSeed(0)
        try:
            cv2.grabCut(lab, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
        except cv2.error:                       # 색이 한 가지뿐이면 GrabCut이 무리를 만들지 못해요.
            continue
        yield (m == cv2.GC_PR_FGD) | (m == cv2.GC_FGD)


def _color_groups(small, inside, *_):
    """상자 안의 색 무리 하나씩, 그리고 둘씩. 배경이 복잡하면 배경에 없는 색이라도 물건이 아닐 수 있어서 따로 봐요."""
    flat = cv2.medianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2Lab), 5).astype(np.float32)
    colors = flat[inside]
    if len(colors) < 8:
        return
    cv2.setRNGSeed(0)
    centers = cv2.kmeans(np.ascontiguousarray(colors[::max(len(colors) // 4000, 1)]), 8, None,
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 2, cv2.KMEANS_PP_CENTERS)[2]
    ids = np.full(inside.shape, -1)
    ids[inside] = ((colors[:, None] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
    for i in range(len(centers)):
        for j in range(i, len(centers)):
            yield (ids == i) | (ids == j)


def _tidy(mask, shade, far, simple):
    """티끌을 버리고 구멍을 메워요. 배경이 비치는 구멍은 남겨요. 남는 것이 없으면 None"""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, ids, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    area = stats[:, 4].copy()
    area[0] = 0
    if area.max() < 30:
        return None
    m = (area >= (SPECK if simple else 1) * area.max())[ids].astype(np.uint8)      # 복잡한 배경의 떨어진 조각은 남의 것이기 쉬워요.
    solid = _filled(m)
    return _keep_holes(solid, solid & (1 - m), shade, far)


def _filled(m):
    out = np.zeros_like(m)
    cv2.drawContours(out, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2], -1, 1, cv2.FILLED)
    return out


def _hull(m):
    points = np.concatenate(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2])
    return cv2.fillConvexPoly(np.zeros_like(m), cv2.convexHull(points), 1)


def _keep_holes(solid, holes, shade, far):
    """solid에서, 배경 색이고 글자 획보다 두꺼운 구멍만 뚫어요."""
    out = solid.copy()
    least = max(2.0, 0.02 * np.sqrt(solid.sum()))       # 구멍 안에 들어가는 가장 큰 동그라미의 반지름
    n, ids, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        own = ids[y:y + h, x:x + w] == i
        deep = cv2.distanceTransform(cv2.copyMakeBorder(own.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 3).max()
        middle = cv2.erode(_hull(own.astype(np.uint8)), np.ones((5, 5), np.uint8), borderValue=0) > 0
        printed = middle.any() and (shade[y:y + h, x:x + w][middle] > far).mean() > PRINT
        if deep >= least and not printed and np.median(shade[y:y + h, x:x + w][own]) < 0.6 * far:
            out[y:y + h, x:x + w][own] = 0
    return out


def _border(m, rim=3):
    """둘레의 점과 바깥을 보는 방향. 그림 끝에서 rim px 안에 있는 점은 빼요."""
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)
    gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    p = np.concatenate(cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[-2]).reshape(-1, 2)
    n = -np.stack([gx[p[:, 1], p[:, 0]], gy[p[:, 1], p[:, 0]]], 1)
    size = np.linalg.norm(n, axis=1)
    h, w = m.shape
    ok = (size > 1e-3) & (p >= rim).all(axis=1) & (p[:, 0] < w - rim) & (p[:, 1] < h - rim)
    return p[ok].astype(np.float32), n[ok] / size[ok, None]


def _at(image, points):
    p = np.asarray(points, np.float32)
    return cv2.remap(image, p[None, ..., 0] if p.ndim == 2 else p[..., 0], p[None, ..., 1] if p.ndim == 2 else p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _edge_like(step):
    """색 차이가 진짜 가장자리만큼 큰지, 0~1"""
    return np.clip(step / EDGE - 0.35, 0, 0.65) / 0.65


def _score(image, m, shade, far, inside, box, luck, slopes):
    """둘레가 진짜 가장자리 위에 있고, 바깥에 설명되지 않는 것이 남지 않고, 상자를 채울수록 1에 가까워요.

    luck은 우연히 가장자리와 맞는 몫, slopes는 3px 사이의 색 차이예요. slopes는 복잡한 배경일 때만 줘요.
    """
    p, n = _border(m)
    if len(p) < 20:
        return 0.0
    step = _length(_at(image, p + 2.5 * n) - _at(image, p - 2 * n))[0]
    outside = _at(shade, p + 2.5 * n)[0] < far
    on_edge = np.maximum(_edge_like(step) - luck, 0) / (1 - min(luck, 0.99))
    left = min(((shade > far) & inside & (m == 0)).sum() / m.sum(), 0.5)
    x, y, w, h = cv2.boundingRect(m)
    gaps = (x - box[0]) / (box[2] - box[0]), (box[2] - x - w) / (box[2] - box[0]), (y - box[1]) / (box[3] - box[1]), (box[3] - y - h) / (box[3] - box[1])
    empty = sum(max(g - LOOSE, 0) for g in gaps)
    if slopes is None:
        return float((on_edge * np.where(outside, 1, 0.5)).mean() - left - 0.2 * empty)
    # 복잡한 배경에서는 남는 것이 있기 마련이고, 안에 뚜렷한 가장자리가 많으면 옆 물건까지 묶은 거예요.
    core = cv2.erode(m, np.ones((7, 7), np.uint8)) > 0
    inner = ((slopes > EDGE) & core[1:-2, 1:-2]).sum() / 3 / len(p)
    return float(on_edge.mean() - 0.1 * left - empty - 0.3 * min(inner, 1))


# ---------------------------------------------------------------- 상자만 있을 때: 실제 사진
class _Boxed:
    """상자 안에서 물건일 만한 정도를 재는 지도. 좌표는 상자 한가운데가 0, 상자의 변이 1이에요.

    사람이 그린 상자는 물건에 가까우니, 상자 바로 밖의 색은 그 방향의 배경이고 한가운데의 색은 물건이라고 봐요.
    한 px의 색이 같은 방향의 배경과 물건 가운데 어디에 더 가까운지가 like(-1 배경 ~ 1 물건)예요.
    """

    def __init__(self, image, box):
        self.image = cv2.bilateralFilter(cv2.medianBlur(image, 3), 7, 45, 3)       # 어두운 실내 사진의 굵은 잡음
        self.lab = cv2.cvtColor(self.image.astype(np.float32) / 255, cv2.COLOR_BGR2Lab) * np.float32([0.7, 1, 1])     # 그늘에 덜 흔들리게
        h, w = image.shape[:2]
        self.half = half = np.array([box[2] - box[0], box[3] - box[1]], np.float32) / 2
        self.stub = max(3, int(0.06 * max(half))) | 1           # 이보다 가는 것은 잡음으로 봐요(px).
        self.center = center = np.array([box[0] + box[2] - 1, box[1] + box[3] - 1], np.float32) / 2
        grid = np.stack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)), -1)
        self.u, self.v = np.moveaxis((grid - center) / half, -1, 0)
        reach = np.maximum(np.abs(self.u), np.abs(self.v))
        self.inside, self.round = reach <= 1, np.hypot(self.u, self.v)

        angle = np.arange(RAYS) * 2 * np.pi / RAYS
        self.rays = np.stack([np.cos(angle), np.sin(angle)], 1).astype(np.float32)
        self.rays /= np.abs(self.rays).max(axis=1, keepdims=True)       # 끝이 상자의 변에 닿는 방향
        at = lambda r: center + self.rays[:, None] * half * np.asarray(r, np.float32)[None, :, None]
        spots = at(REACH)
        here, ring, core = _at(self.lab, spots), _at(self.lab, at((1.04, 1.1, 1.17, 1.25))), _at(self.lab, at(np.linspace(0.1, 0.75, 8)))
        back = _color_gap(here, ring, 10, 2)
        fore = _color_gap(here, core, 16, 2)
        apart = _color_gap(core, ring, 10, 2)
        fore2 = _color_gap(here, core, 30, 4, apart >= np.median(apart))        # 가늘고 비스듬한 물건은 한가운데에도 배경이 섞여요.
        self.polar = [(back - f) / (back + f + 6) for f in (fore, fore2)]       # 6: 이만한 색 차이(Lab)는 잡음
        turn = (np.arctan2(self.v, self.u) / (2 * np.pi) * RAYS) % RAYS
        step = np.clip((reach - REACH[0]) / (REACH[1] - REACH[0]), 0, len(REACH) - 1)
        self.like, self.like2 = (cv2.remap(np.vstack([p, p[:1]]).astype(np.float32), step, turn.astype(np.float32), cv2.INTER_LINEAR) for p in self.polar)
        out = self.rays * half
        out = (out / np.linalg.norm(out, axis=1, keepdims=True))[:, None]
        self.edge = sum(_clear(_at(self.lab, spots + s * out) - _at(self.lab, spots - s * out)) / 2 for s in (2.0, 3.5))
        self.spots = spots
        out = ~self.inside[:, 9:] & ~self.inside[:, :-9]
        self.luck = float(np.median(_clear((self.lab[:, 9:] - self.lab[:, :-9])[out]))) if out.any() else 0.0       # 배경 아무 데나 그어도 뚜렷한 몫
        self.hue = _color_numbers(self.lab)

    def path(self, like, full):
        """한가운데를 한 바퀴 도는 매끈한 둘레 가운데 가장 좋은 것(동적 계획법). 구멍이나 파먹힌 자리가 생기지 않아요."""
        n, area = len(REACH), like * REACH * (REACH[1] - REACH[0]) * 2
        within = np.cumsum(np.where(area > 0, area, 0.35 * area), axis=1)       # 안쪽에 배경 색이 있는 것은 흔한 일이라 조금만 깎아요.
        beyond = np.cumsum(area[:, ::-1], axis=1)[:, ::-1] - area
        gain = within - beyond + 0.5 * self.edge - full * np.maximum(0.9 - REACH, 0)
        bend = 0.03 * np.minimum(np.abs(np.subtract.outer(np.arange(n), np.arange(n))), 12)
        turns = RAYS + 40                       # 시작한 자리의 영향이 사라지게 한 바퀴보다 조금 더 돌아요.
        total, back = np.zeros(n), np.zeros((turns, n), int)
        for t in range(turns):
            both = total - bend
            back[t] = both.argmax(axis=1)
            total = both[np.arange(n), back[t]] + gain[t % RAYS]
        k, r = int(total.argmax()), np.zeros(RAYS, int)
        for t in range(turns - 1, 19, -1):
            r[t % RAYS] = k
            k = back[t, k]
        m = np.zeros(self.inside.shape, np.uint8)
        return cv2.fillPoly(m, [np.rint(self.spots[np.arange(RAYS), r] * 16).astype(np.int32)], 1, cv2.LINE_8, 4)

    def grab(self, thing, sure, never=None, fine=False):
        """thing에서 시작하는 GrabCut. sure는 틀림없는 물건, never와 상자 밖은 틀림없는 배경. 안 되면 None

        fine이면 가늘게 튀어나온 곳도 남겨요."""
        m = np.where(self.inside, np.where(thing, cv2.GC_PR_FGD, cv2.GC_PR_BGD), cv2.GC_BGD).astype(np.uint8)
        if never is not None:
            m[never] = cv2.GC_BGD
        m[sure & self.inside] = cv2.GC_FGD
        cv2.setRNGSeed(0)
        try:
            cv2.grabCut(self.image, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 2 if fine else 1, cv2.GC_INIT_WITH_MASK)
        except cv2.error:                       # 색이 한 가지뿐이거나 남은 px가 너무 적어요.
            return None
        return _rounded(m & 1, 3 if fine else self.stub)

    def bars(self):
        """상자의 네 변에 닿는 기울어진 막대 가운데 둘레가 가장 뚜렷한 것들. 펜이나 자루처럼 곧고 가는 물건은 색으로 고르기 어려워요."""
        quads = np.array([q for loose in BAR_SIZES for q in _tilted_inside(self.center - self.half * loose, self.center + self.half * loose, 3, 0.08, 88)], np.float32)
        if not len(quads):
            return []
        along = np.roll(quads, -1, axis=1) - quads
        length = np.linalg.norm(along, axis=2, keepdims=True)
        out = np.stack([along[..., 1], -along[..., 0]], -1) / length
        out *= np.sign(((quads - quads.mean(axis=1, keepdims=True)) * out).sum(axis=2, keepdims=True))
        t = (np.arange(24, dtype=np.float32) + 0.5) / 24
        p, n = (quads[:, :, None] + t[:, None] * along[:, :, None]).reshape(len(quads), -1, 2), np.repeat(out, 24, axis=1)
        side = _clear(_at(self.lab, p + 4 * n) - _at(self.lab, p - 3 * n)).reshape(len(quads), 4, 24).mean(axis=2)
        score = (side * length[..., 0]).sum(axis=1) / length.sum(axis=(1, 2)) + side.min(axis=1)       # 한 변이라도 흐리면 막대가 아니기 쉬워요.
        found = []
        for i in np.argsort(-score, kind="stable")[:60]:
            m = cv2.fillPoly(np.zeros(self.inside.shape, np.uint8), [np.rint(quads[i] * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
            if m.any() and all(_overlap(m, other) < AGREE for other in found):
                found.append(m)
                if len(found) == BARS:
                    break
        return found

    def guesses(self):
        """물건일 만한 모양들. 색이 배경과 비슷한 물건, 가는 물건, 무늬가 많은 물건에서 저마다 다른 것이 잘 맞아요."""
        first = self.path(self.polar[0], 0.6)
        k = np.ones((max(3, int(0.24 * min(self.half))) | 1,) * 2, np.uint8)
        diagonal = lambda s, width: np.abs(self.u - s * self.v) < width         # 연필처럼 비스듬히 놓인 가는 것
        grabbed = [self.grab(self.round < 1.05, self.round < 0.6), self.grab(first > 0, cv2.erode(first, k) > 0, cv2.dilate(first, k) == 0),
                   self.grab(self.like > 0, self.like > 0.5), self.grab(self.like2 > 0, self.like2 > 0.6)]
        good = [m for m in [first, self.path(self.polar[1], 0.3)] + grabbed if m is not None and m.any()]
        vote = np.mean(good, axis=0)
        slanted = [self.grab(diagonal(s, 0.35), diagonal(s, 0.08)) for s in (1, -1)]
        hulls = [_hull(m) for m in (grabbed[0], grabbed[3]) if m is not None]
        plain = (self.u ** 4 + self.v ** 4 < 0.93 ** 4).astype(np.uint8)        # 아무것도 못 가릴 때: 모서리가 둥근 상자
        bars, core = self.bars(), np.ones((max(3, int(0.12 * min(self.half)) | 1),) * 2, np.uint8)
        fine = [self.grab(vote > 0.5, vote > 0.95, fine=True)] + [self.grab(m > 0, cv2.erode(m, core) > 0, fine=True) for m in bars[:2]]
        return [m for m in good + [_rounded(vote > 0.4, self.stub)] + slanted + hulls + [plain] + bars + fine if m is not None and m.sum() >= 30]

    def looks(self, m):
        """(점수, 가장자리와 맞는 몫). 점수가 클수록 물건다운 모양이에요."""
        hull_points = np.concatenate(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2])
        p, n = _border(m, 0)
        if len(p) < 24:
            return -9.0, 0.0
        edge = float(_clear(_at(self.lab, p + 5 * n) - _at(self.lab, p - 4 * n)).mean())
        just_in = _at(self.like2, p - 5 * n)[0]
        worst_in = float(np.sort([part.mean() for part in np.array_split(just_in, 24)])[:5].mean())         # 둘레를 24토막 냈을 때 안쪽이 가장 배경 같은 토막들
        left = float((self.like2 * (self.inside & (m == 0))).sum() / self.inside.sum())         # 밖에 두고 온 물건 색
        x, y, w, h = cv2.boundingRect(m)
        far = np.abs([x - 0.5, y - 0.5] - self.center) / self.half, np.abs([x + w - 0.5, y + h - 0.5] - self.center) / self.half
        gap = float(np.maximum((1 - np.array(far)) / 2 - 0.05, 0).sum())                        # 상자의 변에 닿지 않는 만큼
        along = float((np.abs((p - self.center) / self.half).max(axis=1) > 0.97).mean())        # 둘레가 상자의 변을 그대로 따라간 몫
        solid = min(float(m.sum()) / max(cv2.contourArea(cv2.convexHull(hull_points)), 1), 1.1)
        near = cv2.dilate(m, np.ones((2 * max(3, int(0.1 * max(self.half))) + 1,) * 2, np.uint8)) > m
        inner, outer = (np.bincount(self.hue[part], minlength=HUES) + 0.01 for part in (m > 0, near))
        same = float(np.sqrt(inner / inner.sum() * outer / outer.sum()).sum())                  # 안과 바로 밖의 색 구성이 닮은 정도
        return float(np.dot(LOOKS, (edge, left, gap, solid, same, along, worst_in))), edge


def _clear(step):
    """색 차이(Lab)가 물건의 둘레만큼 뚜렷한지, 0~1"""
    return np.minimum(_length(step) / 20, 1)


def _color_numbers(lab):
    """px마다 가장 가까운 대표 색의 번호"""
    colors = lab.reshape(-1, 3)
    cv2.setRNGSeed(0)
    centers = cv2.kmeans(np.ascontiguousarray(colors[::max(len(colors) // 3000, 1)]), HUES, None,
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 0.5), 1, cv2.KMEANS_PP_CENTERS)[2]
    return ((centers ** 2).sum(axis=1) - 2 * colors @ centers.T).argmin(axis=1).reshape(lab.shape[:2])


def _color_gap(colors, samples, span, step, usable=None):
    """colors(방향, 거리, 3)가 비슷한 방향의 samples와 얼마나 먼지. 가장 가까운 8%까지의 평균"""
    near = (np.arange(RAYS)[:, None] + np.arange(-span, span + 1, step)) % RAYS
    s = samples[near].reshape(RAYS, -1, 3)
    d = (colors ** 2).sum(-1)[:, :, None] + (s ** 2).sum(-1)[:, None] - 2 * colors @ s.transpose(0, 2, 1)
    if usable is not None:
        d = d + 1e4 * ~usable[near].reshape(RAYS, 1, -1)
    k = max(1, int(0.08 * d.shape[-1]))
    return np.sqrt(np.maximum(np.partition(d, k, axis=-1)[..., :k + 1], 0)).mean(-1)


def _rounded(mask, k):
    """너비 k px보다 가는 가시와 틈을 없앤 가장 큰 조각. 구멍은 메워요. 없으면 None"""
    disk, pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), 2 * k
    m = cv2.copyMakeBorder(np.asarray(mask, np.uint8), pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, disk), cv2.MORPH_OPEN, disk)[pad:-pad, pad:-pad].copy()
    parts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    if not parts or cv2.contourArea(max(parts, key=cv2.contourArea)) < 30:
        return None
    return cv2.drawContours(np.zeros_like(m), [max(parts, key=cv2.contourArea)], -1, 1, cv2.FILLED)


def _cut_boxed(photo, region, small, image, box, whole, known):
    """상자와 그 둘레만으로 골라요. known은 단순한 배경에서 배경 색과 다른 곳으로 찾은 (점수, 마스크)"""
    h, w = image.shape[:2]
    tiny, k = fit_within(small, BOXED_SIDE)
    view = _Boxed(tiny, np.asarray(box) * k) if min(whole[2] - whole[0]) * k >= THIN else None
    guesses = [] if view is None else view.guesses()
    score, edge, m = max([(*view.looks(m), m) for m in guesses], key=lambda r: r[0], default=(0.0, 0.0, None))
    clear = 0.0 if view is None else max(edge - view.luck, 0.0) / (1.001 - view.luck)       # 무늬가 있는 바닥에서도, 우연을 넘어선 몫만 봐요.
    if clear < FAINT:
        return _finish(photo, cv2.fillConvexPoly(np.zeros((h, w), np.uint8), whole.astype(np.int32), 1), region, whole, 0.45 * clear / FAINT,
                       "물건과 배경을 가르지 못해 상자를 통째로 썼어요. 단순한 배경에서 찍거나 둘레(polygon)를 주면 더 정확해요", refine=False)
    m = (cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
    chosen = m

    def fits(other):
        """다른 방법으로 찾은 깔끔한 모양이, 같은 잣대로 견줘 뒤지지 않는지. 색만 보면 그늘진 쪽을 잃고, 네 변만 보면 머그컵도 네모예요."""
        look = view.looks(cv2.resize(other, tiny.shape[1::-1], interpolation=cv2.INTER_NEAREST))
        return _overlap(other, chosen) >= AGREE and look[0] + CRISP * look[1] >= score + CRISP * edge - SLACK

    if known is not None and known[0] >= GOOD and fits(_filled(known[1])):
        m, quality, note = known[1], known[0], ""
    else:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GROW, GROW)))
        quality, note = float(np.clip(score + 0.05, 0.5, 0.9)), "배경이 복잡해서 둘레가 조금 틀렸을 수 있어요. 오린 그림을 확인하세요"
    quad, support = _best_quad(image, m, whole)
    if quad is not None and support >= 0.75 * quality:
        flat = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), np.rint(quad).astype(np.int32), 1)
        if _overlap(flat, _filled(m)) >= AGREE and (support >= SURE_SQUARE or fits(flat)):
            return _finish(photo, flat, region, quad, support, "")
    return _finish(photo, m, region, None, quality, note)


def _overlap(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


# ---------------------------------------------------------------- 네모난 것
def _best_quad(image, mask, whole, other=None):
    """책이나 상자처럼 네모난 것. 배경과 색이 비슷한 인쇄가 파먹히지 않게 네 변을 직접 찾아요."""
    best = None, 0.0
    tries = [whole]
    if mask is not None:
        hull = cv2.convexHull(np.concatenate(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]))
        tries += [cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float64)]
        four = _four_corners(hull)
        if four is not None:
            tries.append(four)
    if other is None:
        lo, hi = whole.min(axis=0), whole.max(axis=0)
        slack = 0.035 * (hi - lo)               # 사람이 그린 상자는 조금 넉넉해요.
        tries += _tilted_inside(lo + slack, hi - slack)
    for start in tries:
        quad, support = _fit_quad(image, start)
        if quad is None or support <= max(best[1], SQUARE):
            continue
        flat = cv2.fillConvexPoly(np.zeros(image.shape[:2], np.uint8), np.rint(quad).astype(np.int32), 1)
        if other is not None:       # 배경과 다른 것을 거의 다 담고, 그 안을 대부분 채워야 해요.
            both = (flat & other).sum()
            if both < 0.97 * other.sum() or both < 0.7 * flat.sum():
                continue
        best = quad, support
    return best


def _tilted_inside(lo, hi, every=4, thinnest=0.15, most=42):
    """상자 lo~hi의 네 변에 닿는 기울어진 직사각형들. 복잡한 배경에서 기울어진 책이나 펜을 찾는 출발점이에요."""
    center, (W, H) = (lo + hi) / 2, hi - lo
    out = []
    for angle in range(-most, most + 1, every):
        c, s = np.cos(np.radians(abs(angle))), np.sin(np.radians(abs(angle)))
        if abs(c * c - s * s) < 0.05:           # 45도에서는 네 변에 닿는 것이 하나로 정해지지 않아요.
            continue
        w, h = (W * c - H * s) / (c * c - s * s), (H * c - W * s) / (c * c - s * s)
        if min(w, h) > thinnest * max(W, H):
            out.append(cv2.boxPoints(((float(center[0]), float(center[1])), (float(w), float(h)), float(angle))).astype(np.float64))
    return out


def _four_corners(hull):
    length = cv2.arcLength(hull, True)
    for eps in np.arange(0.01, 0.12, 0.01):
        p = cv2.approxPolyDP(hull, eps * length, True)
        if len(p) <= 4:
            return p.reshape(-1, 2).astype(np.float64) if len(p) == 4 else None
    return None


def _fit_quad(image, quad):
    """네 변을 가까운 가장자리에 맞춰요. (네 꼭짓점, 변이 가장자리와 맞는 몫). 한 변이라도 어긋나면 (None, 0)"""
    if cv2.contourArea(quad.astype(np.float32), True) < 0:
        quad = quad[::-1]
    size = np.sqrt(abs(cv2.contourArea(quad.astype(np.float32))))
    reach = max(5.0, 0.06 * size)
    offsets = np.arange(reach, -reach - 0.1, -0.5)          # 바깥에서 안쪽으로
    lines, supports = [], []
    for a, b in zip(quad, np.roll(quad, -1, axis=0)):
        along = b - a
        length = np.hypot(*along)
        if length < 12:
            return None, 0.0
        along /= length
        out = np.array([along[1], -along[0]])
        t = np.linspace(0.06, 0.94, int(np.clip(length / 2, 12, 120))) * length
        grid = a + t[:, None, None] * along + offsets[None, :, None] * out
        step = _length(_at(image, grid + 1.5 * out) - _at(image, grid - 1.5 * out))
        h, w = image.shape[:2]
        off_photo = ((grid < 1) | (grid > [w - 2, h - 2])).any(axis=2)
        step[off_photo] = 0
        line = _outer_line(t, offsets, step, float(np.clip(0.02 * size, 0.75, 1.5)))
        if line is None:
            return None, 0.0
        slope, base, support = line
        supports.append(support)
        p = a + base * out
        lines.append((p, along + slope * out))
    if min(supports) < 0.45:
        return None, 0.0
    corners = []
    for (p, d), (q, e) in zip([lines[-1]] + lines[:-1], lines):
        A = np.stack([d, -e], 1)
        if abs(np.linalg.det(A)) < 0.2:
            return None, 0.0
        corners.append(p + d * np.linalg.solve(A, q - p)[0])
    corners = np.array(corners)
    if not cv2.isContourConvex(corners.astype(np.float32)):
        return None, 0.0
    return corners, float(np.mean(supports))


def _outer_line(t, offsets, step, slack):
    """변을 따라 잰 색 차이에서 가장자리를 slack px 안으로 지나는 직선 (기울기, 자리, 맞는 몫). 비슷하면 바깥 것을 골라요."""
    peak = (step >= EDGE) & (step >= np.roll(step, 1, 1)) & (step >= np.roll(step, -1, 1))
    peak[:, [0, -1]] = False
    if peak.any(axis=1).mean() < 0.5:
        return None
    # 두 점을 지나는 직선을 고루 대 보고, slack 안에 가장자리가 있는 자리를 세요.
    row, col = np.nonzero(peak)
    i, j = np.triu_indices(len(row), 1)
    far_apart = t[row[j]] - t[row[i]] > 0.35 * (t[-1] - t[0])
    i, j = i[far_apart], j[far_apart]
    if not len(i):
        return None
    pick = slice(None, None, max(len(i) // 600, 1))
    i, j = i[pick], j[pick]
    slope = (offsets[col[j]] - offsets[col[i]]) / (t[row[j]] - t[row[i]])
    base = offsets[col[i]] - slope * t[row[i]]
    gap = offsets[0] - offsets[1]
    spot = np.rint((offsets[0] - slope[:, None] * t - base[:, None]) / gap).astype(int)
    near = cv2.dilate(peak.astype(np.uint8), np.ones((1, 2 * int(slack / gap) + 1), np.uint8)) > 0
    hit = near[np.arange(len(t)), np.clip(spot, 0, len(offsets) - 1)] & (spot >= 0) & (spot < len(offsets))
    count = hit.sum(axis=1)
    luck = near.mean()          # 아무 직선이나 그어도 맞는 몫. 잡음이나 잔무늬에서 커요.
    good = np.flatnonzero(count >= 0.93 * count.max())
    k = good[(base + slope * t.mean())[good].argmax()]
    line = slope[k] * t + base[k]
    own = np.abs(offsets[None, col] - line[row]).ravel() < slack
    slope, base = np.polyfit(t[row[own]], offsets[col[own]], 1)
    return float(slope), float(base), float(max(count[k] / len(t) - luck, 0) / (1 - luck))


# ---------------------------------------------------------------- 돌려줄 그림 만들기
def _finish(photo, mask, region, quad, quality, note, refine=True):
    """region을 본 마스크(크기는 달라도 됨)로, 물건 둘레를 오린 그림과 다듬은 마스크를 만들어요."""
    h, w = mask.shape
    fx, fy = (region[2] - region[0]) / w, (region[3] - region[1]) / h       # 마스크 1px이 사진에서 몇 px인지
    x, y, bw, bh = cv2.boundingRect(mask.astype(np.uint8))
    bw, bh = bw * fx, bh * fy
    _check_size(round(bw), round(bh))
    margin = max(MARGIN * max(bw, bh), MIN_MARGIN)
    left, top = region[0] + x * fx, region[1] + y * fy
    H, W = photo.shape[:2]
    X0, Y0 = max(int(left - margin), 0), max(int(top - margin), 0)
    X1, Y1 = min(int(np.ceil(left + bw + margin)), W), min(int(np.ceil(top + bh + margin)), H)
    view, _ = fit_within(photo[Y0:Y1, X0:X1], VIEW_SIDE)
    vh, vw = view.shape[:2]
    sx, sy = (X1 - X0) / vw, (Y1 - Y0) / vh                                 # view 1px이 사진에서 몇 px인지
    # view의 px (u, v) -> 마스크의 px. 픽셀 한가운데가 정수예요.
    M = np.array([[sx / fx, 0, (X0 + 0.5 * sx - region[0]) / fx - 0.5], [0, sy / fy, (Y0 + 0.5 * sy - region[1]) / fy - 0.5]])
    soft = mask.astype(np.float32)
    if refine and max(fx, fy) > 1:
        soft = cv2.GaussianBlur(soft, (0, 0), 0.7)              # 확대할 때 계단이 지지 않게
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    out = cv2.warpAffine(soft, M, (vw, vh), flags=flags) > 0.5
    if quad is not None:
        corners = (np.asarray(quad) - M[:, 2]) / [M[0, 0], M[1, 1]]
        out = cv2.fillPoly(np.zeros((vh, vw), np.uint8), [np.rint(corners * 16).astype(np.int32)], 1, cv2.LINE_8, 4) > 0
    elif refine:
        out = _refine(view, out, max(fx / sx, fy / sy))
    if not out.any():           # 드문드문한 점들이나 실처럼 가는 것은 줄이면 사라져요.
        raise LearnError("물건이 너무 가늘거나 흩어져 있어요. 물건 안쪽까지 빈틈없이 둘러싸 주세요")
    return _Cut(View(view.copy(), out), float(np.clip(quality, 0, 1)), note, (X0, Y0, X1, Y1))


def _refine(view, mask, zoom):
    """둘레 가까이의 px를, 바로 안쪽 색과 바로 바깥 색 가운데 가까운 쪽으로 다시 나눠요."""
    r = int(np.ceil(1.5 * max(zoom, 1))) + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = mask.astype(np.uint8)
    core, away = cv2.erode(m, disk, borderValue=1).astype(np.float32), 1 - cv2.dilate(m, disk).astype(np.float32)
    image, reach = view.astype(np.float32), (4 * r + 1, 4 * r + 1)
    local, weight = [], []
    for part in (core, away):
        total = cv2.blur(part, reach)
        weight.append(total)
        local.append(cv2.blur(image * part[..., None], reach) / np.maximum(total, 1e-6)[..., None])
    span = local[0] - local[1]
    size = np.einsum("...i,...i", span, span)
    share = np.einsum("...i,...i", cv2.GaussianBlur(image, (0, 0), 0.6) - local[1], span) / np.maximum(size, 1e-6)
    sure = (core == 0) & (away == 0) & (size > EDGE ** 2) & (np.minimum(*weight) > 0.03)
    out = np.where(sure, share > 0.5, mask).astype(np.uint8)
    return cv2.medianBlur(out, 3) > 0
