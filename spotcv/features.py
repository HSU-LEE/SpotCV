"""두 그림을 맞춰요: 같은 자리 찾기(match), 겹쳐 놓기(align), 달라진 곳(difference), 파노라마(stitch).

평평한 것(문서, 상자 앞면, 화면)을 찍었거나, 한자리에서 카메라만 돌려 찍은 사진에 맞아요.
가까운 입체를 옆으로 옮겨 가며 찍으면 한 가지 변환으로 맞지 않아서 어긋난 곳이 남아요.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from .errors import ImageError
from .image import as_bgr, fit_within, to_original
from .results import Results
from .types import Detection

__all__ = ["Match", "match", "align", "difference", "stitch"]

# ---- 맞추기
MAX_FEATURES = 4000         # 그림 한 장에서 쓰는 특징점. 더 많아도 정확도는 그대로이고 느려지기만 해요.
CONTRAST = 0.01             # SIFT 기본값은 0.04. 어두운 사진에서도 특징점이 나오게 낮췄어요.
SIFT_SHIFT = 0.25           # OpenCV의 SIFT는 그림을 2배로 키워 찾느라 좌표를 늘 이만큼 오른쪽 아래로 밀어 내요. (돌린 그림으로 재서 확인)
RATIO = 0.8                 # 가장 비슷한 점이 두 번째보다 이만큼은 가까워야 짝으로 봐요. (Lowe)
RANSAC_PX = 2.5             # 줄인 그림에서 이 안에 들어오면 변환과 맞는 짝이에요.
MIN_PAIRS = 12              # 맞는 짝이 이보다 적으면 우연일 수 있어요.
CHANCE_BASE, CHANCE_SHARE = 8.0, 0.3    # 우연히 맞는 수: 8 + 겹친 곳 짝의 30% (Brown & Lowe 2007의 기준)
MIN_SPREAD = 0.015          # 맞는 점들이 한 줄에 몰려 있으면(짧은 쪽 표준편차 / 긴 변) 변환을 믿을 수 없어요.
MAX_STRETCH = 12.0          # 한 그림 안에서 넓이 배율이 이보다 크게 달라지면 말이 안 되는 변환이에요.
SURE_PAIRS = 40.0           # 점수에 쓰는 값. 맞는 짝이 이 정도면 충분해요.

# ---- 달라진 곳
DIFF_SIDE = 1600            # 달라진 곳을 견줄 때 기준 그림의 긴 변
DIFF_BLUR = 1.0             # 잡음을 없애는 흐림(px)
SOFTER = 0.0, 0.6, 1.0, 1.5, 2.2, 3.2       # 한쪽이 더 흐리면 다른 쪽도 이만큼(px) 흐리게 해 보고, 가장 닮는 것을 써요.
TEXTURE_SLACK = 0.35        # 밝기가 급히 바뀌는 곳은 조금 어긋나도 차이가 커요. 주변 밝기 폭의 이만큼은 봐줘요.
EDGE_GAP = 3                # 겹친 곳의 가장자리 이만큼(px)은 견주지 않아요.

# ---- 파노라마
STITCH_SIDE = 1000          # 특징점을 찾을 때의 긴 변
GAIN_SIDE = 400             # 밝기를 맞출 때 쓰는 줄인 파노라마의 긴 변
GAIN_NOISE, GAIN_PRIOR = 10.0, 0.1      # 밝기 차이 10단계, 밝기 배율 0.1을 같은 크기의 잘못으로 봐요. (Brown & Lowe)
BANDS = 5                   # 이어 붙일 때 나누는 주파수 층
MAX_PIXELS = 80_000_000     # 완성된 그림이 이보다 크면 멈춰요.


@dataclass(eq=False)
class Match:
    """두 그림이 어떻게 맞는지. matrix는 a의 px를 b의 px로 옮기는 3x3이에요."""
    matrix: np.ndarray      # (3, 3)
    points_a: np.ndarray    # (N, 2) a에서 맞은 점
    points_b: np.ndarray    # (N, 2) 같은 순서로 b에서 맞은 점
    score: float            # 0~1. 겹친 곳에서 맞은 짝의 비율과 수로 정해요.

    def transform(self, points) -> np.ndarray:
        """a의 점을 b로 옮겨요. (x, y) 하나나 (N, 2)를 받아 같은 모양으로 돌려줘요. 지평선 너머의 점은 nan이에요.

            m = match(a, b); m.transform((100, 50))
        """
        p = np.asarray(points, float)
        return _project(self.matrix, p.reshape(-1, 2)).reshape(p.shape)

    def __repr__(self):
        return f"Match(score={self.score:.2f}, points={len(self.points_a)})"


def match(a, b, max_side: int = 1200) -> Match | None:
    """두 그림에서 같은 것을 찾아, a의 자리를 b의 자리로 옮기는 변환을 구해요. 같은 것이 없으면 None이에요.

    긴 변이 max_side를 넘으면 줄여서 찾고, 좌표는 원래 그림 기준으로 돌려줘요.

        m = match("표지.jpg", "책상.jpg")
        if m: print(m.score, m.transform((0, 0)))
    """
    if max_side < 64:
        raise ValueError(f"max_side는 64 이상이어야 해요: {max_side}")
    return _match(_features(as_bgr(a), max_side), _features(as_bgr(b), max_side))


def align(image, reference) -> tuple[np.ndarray, Match]:
    """image를 reference에 겹치게 옮겨요. (reference와 크기가 같은 그림, Match)를 돌려줘요.

    image에 없는 곳은 검게 남아요. 두 그림이 맞지 않으면 ImageError를 내요.

        flat, m = align("비스듬한 사진.jpg", "원본.png")
    """
    image, reference = as_bgr(image), as_bgr(reference)
    m = _must_match(image, reference)
    return _warp(image, m.matrix, reference.shape)[0], m


def difference(image, reference, threshold: float = 25.0, min_size: int = 6, aligned: bool = False) -> Results:
    """image를 reference와 견줘 달라진 곳을 찾아요. 위치, 밝기, 색조, 조명의 치우침이 달라도 괜찮아요.

    threshold: 이 밝기 단계(0~255)보다 많이 달라진 곳만. min_size: 기준 그림에서 두 변이 모두 이보다 작으면 버려요(px).
    aligned=True: 화면 갈무리나 고정된 카메라처럼 이미 겹치는, 크기가 같은 그림이라 맞추기를 건너뛰어요.
    두 그림이 겹친 곳만 견줘요. image에 찍히지 않은 곳이 있으면 거기는 알 수 없어요.
    둘레는 image의 px이고, data["reference_box"]는 reference의 px, data["contrast"]는 달라진 정도(단계)예요.

        for d in difference("오늘.jpg", "정상.jpg"): print(d.box, d.data["contrast"])
    """
    if not 0 < threshold <= 255:
        raise ValueError(f"threshold는 0보다 크고 255 이하여야 해요: {threshold}")
    if min_size < 1:
        raise ValueError(f"min_size는 1 이상이어야 해요: {min_size}")
    image, reference = as_bgr(image), as_bgr(reference)
    if aligned and image.shape != reference.shape:
        raise ImageError(f"aligned=True이면 두 그림의 크기가 같아야 해요: {_size(image)}와 {_size(reference)}")
    matrix = np.eye(3) if aligned else _must_match(image, reference).matrix

    small, k = fit_within(reference, DIFF_SIDE)
    to_small = np.linalg.inv(_resize_matrix(small.shape, reference.shape))
    warped, inside = _warp(image, to_small @ matrix, small.shape)
    inside = cv2.erode(inside, np.ones((3, 3), np.uint8), iterations=EDGE_GAP, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if not inside.any():
        return Results()
    new = cv2.GaussianBlur(warped.astype(np.float32), (0, 0), DIFF_BLUR)
    old = _relight(cv2.GaussianBlur(small.astype(np.float32), (0, 0), DIFF_BLUR), new, inside)
    new, old = _same_blur(new, old, inside)
    gap = np.where(inside, _gap(new, old), 0)

    seeds = (gap > threshold).astype(np.uint8)
    # 한 물건이 여러 조각으로 나뉘지 않게, 약하게 달라진 곳까지 넓히고 가까운 조각을 이어요.
    join = max(3, round(max(small.shape[:2]) / 100)) | 1
    weak = cv2.morphologyEx((gap > threshold / 2).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((join, join), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    strong = np.bincount(labels[seeds > 0], minlength=n)
    back = np.linalg.inv(to_small @ matrix)
    out = []
    for i in range(1, n):
        x, y, w, h = (int(v) for v in stats[i, :4])
        if strong[i] < 4 or max(w, h) < min_size * k:
            continue
        part = labels[y:y + h, x:x + w] == i
        level = float(gap[y:y + h, x:x + w][part & (seeds[y:y + h, x:x + w] > 0)].mean())
        outline = max(cv2.findContours(part.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2], key=len)
        hull = cv2.convexHull(outline).reshape(-1, 2) + (x, y)
        if len(hull) < 3:           # 한 줄로 늘어선 점들
            hull = np.array([(x, y), (x + w, y), (x + w, y + h), (x, y + h)]) - 0.5
        lo, hi = to_original([(x - 0.5, y - 0.5), (x + w - 0.5, y + h - 0.5)], small.shape, reference.shape)
        out.append(Detection("changed", level / (level + threshold), _project(back, hull), "difference",
                             data={"contrast": round(level, 1), "reference_box": [round(float(v), 1) for v in (*lo, *(hi - lo))]}))
    return Results(sorted(out, key=lambda d: -d.score))


def stitch(images, crop: bool = False) -> np.ndarray:
    """한자리에서 돌려 가며 찍은 사진들을 한 장으로 이어요. 순서는 섞여 있어도 되고, 이웃끼리 25% 넘게 겹쳐야 해요.

    밝기 차이는 맞춰 주고, 빈 곳은 검게 남겨요. crop=True이면 빈 곳이 없는 가장 큰 네모로 잘라요.
    평면에 펴는 방식이라 넓게 돌수록 가장자리가 늘어나요. 한 평면에 펼 수 없을 만큼 넓으면 ImageError를 내요.

        pano = stitch(["왼쪽.jpg", "가운데.jpg", "오른쪽.jpg"], crop=True)
    """
    if isinstance(images, np.ndarray) or not hasattr(images, "__iter__") or isinstance(images, (str, bytes)):
        raise ValueError("그림 여러 장을 목록으로 주세요: stitch([a, b, c])")
    images = [as_bgr(i) for i in images]
    if len(images) < 2:
        raise ValueError(f"이으려면 그림이 2장 이상 있어야 해요: {len(images)}장")
    matrices, shape = _layout(images)
    pano, covered = _blend(images, _equalize(images, matrices, shape), matrices, shape)
    if crop:
        x0, y0, x1, y1 = _largest_rectangle(covered)
        pano = pano[y0:y1, x0:x1].copy()
    return pano


# ---------------------------------------------------------------- 특징점과 변환
@dataclass
class _Features:
    points: np.ndarray          # 줄인 그림의 px
    descriptors: np.ndarray     # 길이가 1인 RootSIFT
    to_full: np.ndarray         # 줄인 px를 원래 px로 옮기는 3x3
    shape: tuple                # 줄인 그림


def _features(bgr, max_side) -> _Features:
    small, _ = fit_within(bgr, max_side)
    keys, desc = cv2.SIFT_create(MAX_FEATURES, contrastThreshold=CONTRAST).detectAndCompute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None)
    if not keys:
        desc = np.zeros((0, 128), np.float32)
    # RootSIFT: 합이 1이 되게 나눈 뒤 제곱근. 큰 값 몇 개에 휘둘리지 않아요.
    desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-9))
    return _Features(np.array([k.pt for k in keys], float).reshape(-1, 2) - SIFT_SHIFT, desc, _resize_matrix(small.shape, bgr.shape), small.shape[:2])


def _resize_matrix(small, full):
    """줄인 그림의 px를 원래 px로 옮기는 3x3. image.to_original()과 같은 규칙이에요."""
    sx, sy = full[1] / small[1], full[0] / small[0]
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.0]])


def _pairs(a, b):
    """서로가 서로의 가장 비슷한 점이고, 둘째보다 뚜렷하게 비슷한 짝의 번호 (N, 2)"""
    if min(len(a), len(b)) < MIN_PAIRS:
        return np.zeros((0, 2), int)
    near = a @ b.T
    rows, best = np.arange(len(a)), near.argmax(axis=1)
    mutual = near.argmax(axis=0)[best] == rows
    first = near[rows, best]
    near[rows, best] = -1
    distance = lambda s: np.sqrt(np.maximum(2 - 2 * s, 0))
    good = mutual & (distance(first) < RATIO * distance(near.max(axis=1)))
    return np.stack([rows[good], best[good]], axis=1)


def _match(a: _Features, b: _Features) -> Match | None:
    pairs = _pairs(a.descriptors, b.descriptors)
    if len(pairs) < MIN_PAIRS:
        return None
    pa, pb = a.points[pairs[:, 0]], b.points[pairs[:, 1]]
    # 같은 자리의 특징점은 방향이 여럿일 수 있어요. 한 번만 세야 근거가 부풀지 않아요.
    keep = np.unique(np.rint(np.hstack([pa, pb])), axis=0, return_index=True)[1]
    pa, pb = pa[np.sort(keep)], pb[np.sort(keep)]
    if len(pa) < MIN_PAIRS:
        return None
    params = cv2.UsacParams()
    params.threshold, params.confidence, params.maxIterations, params.randomGeneratorState = RANSAC_PX, 0.9999, 10000, 1
    params.sampler, params.score = cv2.SAMPLING_UNIFORM, cv2.SCORE_METHOD_MAGSAC
    params.loMethod, params.loIterations, params.loSampleSize = cv2.LOCAL_OPTIM_SIGMA, 10, 50
    try:
        M, _ = cv2.findHomography(pa, pb, params)
    except cv2.error:           # 점들이 한 줄에 있을 때 등
        return None
    if M is None or not np.isfinite(M).all():
        return None
    ok = _errors(M, pa, pb) < RANSAC_PX
    if ok.sum() < MIN_PAIRS:
        return None
    M = _polish(M, pa[ok], pb[ok])
    ok = _errors(M, pa, pb) < RANSAC_PX
    n = int(ok.sum())
    if n < MIN_PAIRS or not _sensible(M, a.shape) or min(_spread(pa[ok], a.shape), _spread(pb[ok], b.shape)) < MIN_SPREAD:
        return None
    together = max(n, _overlapping(M, pa, pb, a.shape, b.shape))
    if n < CHANCE_BASE + CHANCE_SHARE * together:
        return None
    full = b.to_full @ M @ np.linalg.inv(a.to_full)
    score = np.sqrt(n / together) * (1 - np.exp(-n / SURE_PAIRS))
    return Match(full / full[2, 2], _project(a.to_full, pa[ok]), _project(b.to_full, pb[ok]), float(score))


def _polish(M, pa, pb):
    """맞는 짝 전부로 변환을 다듬어요. 많이 어긋난 짝일수록 약하게 봐요(Gauss-Newton + Cauchy 가중치)."""
    size = np.abs(np.vstack([pa, pb])).max()
    S = np.diag([1 / size, 1 / size, 1.0])      # 좌표를 1 근처로 맞춰야 계산이 안정돼요.
    H, a, b = S @ M @ np.linalg.inv(S), pa / size, pb / size
    x, y = a.T
    zero, one = np.zeros(len(a)), np.ones(len(a))
    for _ in range(8):
        H = H / H[2, 2]
        w = a @ H[2, :2] + 1
        u, v = ((a @ H[:2, :2].T + H[:2, 2]) / w[:, None]).T
        J = np.concatenate([np.stack([x, y, one, zero, zero, zero, -u * x, -u * y], 1), np.stack([zero, zero, zero, x, y, one, -v * x, -v * y], 1)]) / np.tile(w, 2)[:, None]
        r = np.concatenate([b[:, 0] - u, b[:, 1] - v])
        far = np.hypot(b[:, 0] - u, b[:, 1] - v)
        weight = np.tile(1 / (1 + (far / max(np.median(far), 0.05 / size)) ** 2), 2)
        step = np.linalg.lstsq((J * weight[:, None]).T @ J, (J * weight[:, None]).T @ r, rcond=None)[0]
        H = H + np.append(step, 0).reshape(3, 3)
        if np.abs(step).max() < 1e-7:
            break
    return np.linalg.inv(S) @ H @ S


def _project(M, points):
    """3x3으로 점을 옮겨요. 지평선 너머로 가는 점은 nan이에요."""
    p = np.asarray(points, float) @ M[:, :2].T + M[:, 2]
    w = p[:, 2:] * np.sign(M[2, 2] or 1)
    return np.where(w > 1e-9, p[:, :2] / np.where(np.abs(p[:, 2:]) > 1e-12, p[:, 2:], 1), np.nan)


def _errors(M, pa, pb):
    return np.nan_to_num(np.linalg.norm(_project(M, pa) - pb, axis=1), nan=np.inf)


def _corners(shape):
    h, w = shape[:2]
    return np.array([(-0.5, -0.5), (w - 0.5, -0.5), (w - 0.5, h - 0.5), (-0.5, h - 0.5)])


def _sensible(M, shape):
    """a의 네 귀가 뒤집히거나 터무니없이 늘어나지 않는지"""
    corners = np.vstack([_corners(shape), np.array([[shape[1], shape[0]]]) / 2])
    w = corners @ M[2, :2] + M[2, 2]
    if (w * np.sign(w[-1]) <= 0).any():
        return False
    area = np.linalg.det(M) / w ** 3        # 그 자리의 넓이 배율. 음수면 거울에 비친 것이에요.
    return bool((area > 0).all() and area.max() / area.min() < MAX_STRETCH ** 2 and 1 / 400 < area[-1] < 400)


def _spread(points, shape):
    return float(np.sqrt(max(np.linalg.eigvalsh(np.cov(points.T))[0], 0)) / max(shape))


def _overlapping(M, pa, pb, shape_a, shape_b):
    """두 그림이 겹치는 곳 안에 있는 짝의 수. 맞는 짝이든 아니든 세요."""
    ab, ba = _project(M, pa), _project(np.linalg.inv(M), pb)
    inside = lambda p, s: ((p >= 0) & (p <= (s[1] - 1, s[0] - 1))).all(axis=1)
    return int((inside(ab, shape_b) & inside(ba, shape_a)).sum())


def _size(image):
    return f"{image.shape[1]}x{image.shape[0]}"


def _must_match(image, reference) -> Match:
    m = match(image, reference)
    if m is None:
        raise ImageError("두 그림을 맞출 수 없어요. 같은 장면인지, 겹치는 곳에 무늬가 충분한지, 너무 흐리지 않은지 확인하세요")
    return m


def _warp(image, M, shape):
    """(옮긴 그림, 그림이 있는 곳 0/255). 많이 줄일 때는 먼저 줄여서 계단을 막아요."""
    h, w = shape[:2]
    corners = _project(M, _corners(image.shape))
    shrink = np.sqrt(cv2.contourArea(np.float32(np.nan_to_num(corners))) / (image.shape[0] * image.shape[1]))
    if 0 < shrink < 0.7:
        small, _ = fit_within(image, max(1, round(max(image.shape[:2]) * shrink * 1.2)))
        M, image = M @ _resize_matrix(small.shape, image.shape), small
    out = cv2.warpPerspective(image, M, (w, h), flags=cv2.INTER_LINEAR)
    inside = cv2.warpPerspective(np.full(image.shape[:2], 255, np.uint8), M, (w, h), flags=cv2.INTER_NEAREST)
    return out, inside


# ---------------------------------------------------------------- 달라진 곳
def _relight(old, new, inside):
    """old의 밝기·색조·조명을 new에 맞춰요. 달라진 곳에 끌려가지 않게, 크게 벗어난 곳은 약하게 봐요."""
    h, w = inside.shape
    ys, xs = np.nonzero(inside)
    pick = np.linspace(0, len(ys) - 1, min(len(ys), 20000)).astype(int)
    ys, xs = ys[pick], xs[pick]
    # 새 밝기 = 옛 밝기 x (자리에 따라 천천히 바뀌는 2차식) + 상수
    curve = lambda y, x: [np.ones_like(x), x, y, x * x, x * y, y * y]
    u = lambda v, n: (v * (2.0 / n) - 1).astype(np.float32)
    basis = np.stack(curve(u(ys, h), u(xs, w)), axis=1)
    yy, xx = np.broadcast_arrays(u(np.arange(h), h)[:, None], u(np.arange(w), w)[None])
    out = np.empty_like(old)
    for c in range(3):
        a, b = old[ys, xs, c], new[ys, xs, c]
        A = np.hstack([basis * a[:, None], np.full((len(a), 1), 64, np.float32)]).astype(float)
        usable = (b > 3) & (b < 252)            # 하얗게나 까맣게 뭉개진 곳은 밝기를 알려 주지 못해요.
        weight = np.where(usable, 1.0, 0.05)
        prior = np.diag([1e-3, 30, 30, 30, 30, 30, 1e-3]) * len(a) * 0.05     # 무늬가 없으면 곡면을 쓰지 않게
        target = np.zeros(7)
        target[0] = 1e-3 * len(a) * 0.05
        for _ in range(12):
            Aw = A * weight[:, None]
            coef = np.linalg.solve(Aw.T @ A + prior, Aw.T @ b + target)
            r = np.abs(b - A @ coef)
            scale = max(float(np.median(r)) * 1.5, 1.0)
            weight = np.where(usable, 1.0, 0.05) / (1 + (r / (2 * scale)) ** 2) ** 2
        gain = sum(k * t for k, t in zip(coef[:6].astype(np.float32), curve(yy, xx)))
        out[..., c] = np.clip(old[..., c] * gain + np.float32(coef[6] * 64), 0, 255)
    return out


def _same_blur(new, old, inside):
    """초점과 해상도가 달라도 잔무늬가 차이로 보이지 않게, 더 또렷한 쪽을 흐려요."""
    gray = [i.mean(axis=2) for i in (new, old)]
    soft = lambda i, s: cv2.GaussianBlur(i, (0, 0), s) if s else i
    # 정말 달라진 곳이 큰 몫을 차지하지 않게 차이는 20단계까지만 세요.
    cost = {(a, b): float(np.minimum(np.abs(soft(gray[0], a) - soft(gray[1], b)), 20)[inside].mean())
            for a, b in [(s, 0.0) for s in SOFTER] + [(0.0, s) for s in SOFTER[1:]]}
    a, b = min(cost, key=cost.get)
    return soft(new, a), soft(old, b)


def _gap(new, old):
    """밝기 단계로 잰 차이. 1px 안쪽으로 어긋난 것은 차이로 치지 않아요."""
    k = np.ones((3, 3), np.uint8)
    new_hi, new_lo, old_hi, old_lo = cv2.dilate(new, k), cv2.erode(new, k), cv2.dilate(old, k), cv2.erode(old, k)
    gap = np.maximum.reduce([new - old_hi, old_lo - new, old - new_hi, new_lo - old])
    slack = TEXTURE_SLACK * np.minimum(new_hi - new_lo, old_hi - old_lo)
    return (gap - slack).max(axis=2)


# ---------------------------------------------------------------- 파노라마
def _layout(images):
    """(그림마다 파노라마의 px로 옮기는 3x3, 파노라마의 (높이, 너비))"""
    n = len(images)
    features = [_features(i, STITCH_SIDE) for i in images]
    links = {}
    def connect(pairs):
        for i, j in pairs:
            m = _match(features[i], features[j])
            if m:
                links[i, j] = m
    connect((i, i + 1) for i in range(n - 1))
    if len(links) < n - 1:                      # 이웃끼리 이어지지 않으면 순서가 섞인 것이에요.
        connect((i, j) for i, j in combinations(range(n), 2) if j > i + 1)
    # 가운데 그림을 기준으로 삼아야 양쪽이 덜 늘어나요. 이어진 단계가 가장 적은 그림을 골라요.
    trees = [_tree(root, n, links) for root in range(n)]
    reached = max(len(t) for t in trees)
    if reached < n:
        best = next(t for t in trees if len(t) == reached)
        lost = ", ".join(f"{i + 1}번째" for i in range(n) if i not in best)
        raise ImageError(f"{lost} 그림이 다른 그림과 이어지지 않아요. 같은 장면인지, 이웃한 사진끼리 25% 넘게 겹치는지 확인하세요")
    tree = min(trees, key=lambda t: (max(depth for depth, _ in t.values()), sum(depth for depth, _ in t.values())))
    matrices = [tree[i][1] for i in range(n)]
    for M, image in zip(matrices, images):
        w = _corners(image.shape) @ M[2, :2] + M[2, 2]
        if w.min() * w.max() <= 0 or w.max() / w.min() > MAX_STRETCH:
            raise ImageError("사진들이 너무 넓은 각도에 걸쳐 있어서 한 평면에 펼 수 없어요. 사진 수를 줄여 나눠서 이으세요")
    corners = np.vstack([_project(M, _corners(i.shape)) for M, i in zip(matrices, images)])
    lo = np.ceil(corners.min(axis=0))           # 한가운데가 그림에 덮이는 픽셀만. 빈 줄이 가장자리에 생기지 않아요.
    w, h = (int(v) for v in np.floor(corners.max(axis=0)) - lo + 1)
    if w * h > MAX_PIXELS or max(w, h) > 30000:
        raise ImageError(f"이은 그림이 {w}x{h}로 너무 커요. 사진을 줄이거나 나눠서 이으세요")
    shift = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.0]])
    return [shift @ M for M in matrices], (h, w)


def _tree(root, n, links):
    """root에서 가까운 단계부터, 같은 단계에서는 잘 맞은 짝부터 이어요. {번호: (단계, root로 옮기는 3x3)}"""
    done = {root: (0, np.eye(3))}
    front = [root]
    while front:
        reach = {}
        for (i, j), m in links.items():
            for near, far, step in ((i, j, np.linalg.inv(m.matrix)), (j, i, m.matrix)):
                if near in front and far not in done and (far not in reach or len(m.points_a) > reach[far][0]):
                    M = done[near][1] @ step
                    reach[far] = len(m.points_a), (done[near][0] + 1, M / M[2, 2])
        done.update({far: value for far, (_, value) in reach.items()})
        front = list(reach)
    return done


def _equalize(images, matrices, shape):
    """겹친 곳의 밝기와 색조가 같아지게 하는 그림마다의 채널별 배율 (N, 3). 전체 밝기는 바뀌지 않아요."""
    k = min(1.0, GAIN_SIDE / max(shape))
    small = np.maximum(np.ceil(np.array(shape) * k), 1).astype(int)
    S = np.linalg.inv(_resize_matrix(small, shape))
    warped = [_warp(i, S @ M, small) for i, M in zip(images, matrices)]
    n = len(images)
    A, b = np.zeros((3, n, n)), np.zeros((3, n))
    for i, j in combinations(range(n), 2):
        # 까맣거나 하얗게 뭉개진 픽셀은 밝기 배율을 알려 주지 못해요.
        both = (warped[i][1] > 0) & (warped[j][1] > 0)
        a_, b_ = warped[i][0][both], warped[j][0][both]
        fine = (np.minimum(a_, b_).min(axis=1) > 5) & (np.maximum(a_, b_).max(axis=1) < 250) if len(a_) else np.zeros(0, bool)
        count = int(fine.sum())
        if count < 20:
            continue
        mi, mj = np.median(a_[fine], axis=0), np.median(b_[fine], axis=0)
        for c in range(3):
            A[c, i, i] += count * mi[c] ** 2 / GAIN_NOISE ** 2
            A[c, j, j] += count * mj[c] ** 2 / GAIN_NOISE ** 2
            A[c, i, j] -= count * mi[c] * mj[c] / GAIN_NOISE ** 2
            A[c, j, i] -= count * mi[c] * mj[c] / GAIN_NOISE ** 2
        for p in (i, j):
            A[:, p, p] += count / GAIN_PRIOR ** 2 * 0.05
            b[:, p] += count / GAIN_PRIOR ** 2 * 0.05
    gains = np.ones((3, n))
    for c in range(3):
        known = np.diag(A[c]) > 0
        if known.any():
            gains[c, known] = np.linalg.solve(A[c][np.ix_(known, known)], b[c, known])
    return np.float32(gains.T)


def _blend(images, gains, matrices, shape):
    """(이은 그림, 그림이 있는 곳). 큰 얼룩은 넓게, 잔무늬는 좁게 섞어요(다중 대역 혼합)."""
    unit = 2 ** BANDS
    H, W = shape
    size = (H + unit - 1) // unit * unit, (W + unit - 1) // unit * unit
    covered = np.zeros(shape, bool)
    best = np.zeros(shape, np.float32)          # 그림 가장자리에서 먼 그림이 그 픽셀을 맡아요.
    owner = np.full(shape, -1, np.int16)
    boxes = []
    for i, (image, M) in enumerate(zip(images, matrices)):
        # 층을 내려가도 다른 그림과 격자가 맞게, 상자를 unit의 배수로 잡고 섞일 만큼 넓혀요.
        c = _project(M, _corners(image.shape))
        lo = np.maximum(np.floor(c.min(axis=0) / unit).astype(int) - 2, 0) * unit
        hi = np.minimum((np.ceil(c.max(axis=0) / unit).astype(int) + 2) * unit, size[::-1])
        boxes.append((*lo, *hi))
        area = np.s_[lo[1]:min(hi[1], H), lo[0]:min(hi[0], W)]
        T = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.0]]) @ M
        h, w = image.shape[:2]
        rim = np.minimum.outer(np.minimum(np.arange(h), np.arange(h)[::-1]) + 1.0, np.minimum(np.arange(w), np.arange(w)[::-1]) + 1.0).astype(np.float32)
        out = covered[area].shape
        far = cv2.warpPerspective(rim, T, out[::-1])
        far[cv2.warpPerspective(np.ones((h, w), np.uint8), T, out[::-1], flags=cv2.INTER_NEAREST) == 0] = 0
        win = far > best[area]
        best[area][win] = far[win]
        owner[area][win] = i
        covered[area] |= far > 0

    total = [np.zeros((size[0] >> b, size[1] >> b, 3), np.float32) for b in range(BANDS + 1)]
    weight = [np.zeros((size[0] >> b, size[1] >> b), np.float32) for b in range(BANDS + 1)]
    for i, (image, M) in enumerate(zip(images, matrices)):
        x0, y0, x1, y1 = boxes[i]
        T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ M
        level = np.clip(image * gains[i], 0, 255)       # 실수 그림은 커서 한 장씩만 만들어요.
        level = cv2.warpPerspective(level, T, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask = np.zeros((y1 - y0, x1 - x0), np.float32)
        mine = owner[y0:y1, x0:x1] == i
        mask[:mine.shape[0], :mine.shape[1]] = mine
        for b in range(BANDS + 1):
            part = np.s_[y0 >> b:y1 >> b, x0 >> b:x1 >> b]
            if b < BANDS:
                down = cv2.pyrDown(level)
                detail, level = level - cv2.pyrUp(down, dstsize=level.shape[1::-1]), down
            else:
                detail = level
            total[b][part] += detail * mask[..., None]
            weight[b][part] += mask
            mask = cv2.pyrDown(mask)
        del level, down, detail         # 다음 장을 만들기 전에 비워요.
    out = None
    while total:
        band, w = total.pop(), weight.pop()
        band /= np.maximum(w, 1e-4)[..., None]
        out = band if out is None else cv2.add(cv2.pyrUp(out, dstsize=band.shape[1::-1]), band, dst=band)
    out = cv2.convertScaleAbs(np.maximum(out[:H, :W], 0, out=out[:H, :W]))
    out[~covered] = 0
    return out, covered


def _largest_rectangle(covered):
    """모두 덮인 가장 큰 네모 (x0, y0, x1, y1). 큰 그림은 칸으로 묶어 찾아서 몇 px 작을 수 있어요."""
    cell = max(1, max(covered.shape) // 600)
    h, w = covered.shape[0] // cell, covered.shape[1] // cell
    full = covered[:h * cell, :w * cell].reshape(h, cell, w, cell).all(axis=(1, 3))
    best, box = 0, (0, 0, w, h)
    height = np.zeros(w + 1, int)               # 마지막 칸은 항상 0이라 쌓아 둔 막대를 모두 꺼내게 해요.
    for y in range(h):
        height[:w] = np.where(full[y], height[:w] + 1, 0)
        stack = []
        for x, now in enumerate(height.tolist()):
            start = x
            while stack and stack[-1][1] >= now:
                start, tall = stack.pop()
                if tall * (x - start) > best:
                    best, box = tall * (x - start), (start, y - tall + 1, x, y + 1)
            stack.append((start, now))
    return tuple(v * cell for v in box)
