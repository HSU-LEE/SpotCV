"""윤곽 엔진이 등록한 사진 한 장에서 외우는 것: 둘레, 안쪽의 뚜렷한 선, 색. 색을 견주는 자도 여기 있어요."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..image import fit_within
from .base import View
from .contour_shape import outer, resample, smooth

VIEW_SIDE = 256             # 등록한 그림의 긴 변
LEAST_REGION = 120          # 이보다 작은 조각은 모양을 알 수 없어요 (px²).
FLOOD = ((7, 0.07), (11, 0.15))     # 한 조각으로 볼 색 차이 (밝기값, 밝기에 대한 비율). 촘촘하게 한 번, 그늘까지 너그럽게 한 번
SEED_STEP = 10              # 조각을 키우기 시작하는 점의 간격 (px)
GAIN = 0.3, 2.2             # 조명 때문에 밝기가 달라질 수 있는 폭
CAST = np.log(1.3)          # 조명 색 때문에 채널 하나가 나머지와 달라질 수 있는 폭
OUTLINE_N, INNER_N, GRID_N = 128, 64, 160      # 확인할 때 보는 둘레 점, 안쪽 선 점, 안쪽 색 점의 수
MOST_LINES = 6              # 둘레와 구멍 가운데 긴 것부터 이만큼만 봐요.
MOST_PARTS = 5              # 물건 하나에서 따로 견줄 색 조각 수
LINES = (60, 140), (20, 45)     # 안쪽의 선으로 볼 세기 (Canny). 뚜렷한 선이 없으면 흐린 선이라도 외워요. 흐린 사진을 민무늬로 여기면 아무 네모나 그 물건이 돼요.
EVEN = 0.82                 # 색이 이만큼 고른 물건은 엄격한 길로 충분해요. 너그럽게 보면 색만 같은 다른 모양까지 맞다고 해요.
TONES, SHADES = 24, 8       # 색조와 밝기를 나누는 칸 수


# ---------------------------------------------------------------- 색
def gain_and_cast(seen, known):
    """(전체 밝기 배율, 가장 튀는 채널이 벗어난 정도). 끝이 채널 3개인 배열끼리 견줘요."""
    ratio = np.log((seen + 4.0) / (known + 4.0))
    weight = known / (known + 25.0) + 0.05          # 어두운 채널의 비율은 잡음이라 덜 믿어요.
    full = seen >= 247                              # 하얗게 날아간 채널은 '이보다 밝다'만 알려 줘요.
    w = np.where(full, 1e-3, weight)
    mean = (ratio * w).sum(-1) / w.sum(-1)
    off = ratio - mean[..., None]
    off = np.where(full & (off < 0), 0, off) * np.minimum(weight * 1.4, 1)
    return np.exp(mean), np.abs(off).max(-1)


def lit(gain, cast):
    """조명만 달라져서 생길 수 있는 차이인지"""
    return (gain > GAIN[0]) & (gain < GAIN[1]) & (cast < CAST)


def slack(value):
    """색이 같다고 볼 차이. 그늘은 밝기에 비례하고, 잡음은 그대로예요."""
    return 13 + 0.15 * value


def same(seen, want, ease=1.0):
    """색이 같은지. 세 채널이 모두 가까워야 해요."""
    ok = np.abs(seen - want) < ease * slack(want)
    return ok[..., 0] & ok[..., 1] & ok[..., 2]


def hue(colors):
    """색조 둘과 밝기의 로그. 밝기로 나눈 색조라서 그늘과 조명에 덜 흔들려요."""
    b, g, r = np.moveaxis(np.asarray(colors, np.float32), -1, 0)
    s = (b + g + r) / 3 + 25                                # 어두우면 색조가 잡음이라 0으로 당겨요.
    return np.tanh((r - g) / s), np.tanh(((r + g) / 2 - b) / s), np.log(s)


def tones(image):
    """점마다의 색 번호"""
    a, c, v = hue(image)
    v = (v - np.log(25)) / np.log(280 / 25)
    bins = [np.clip(x, 0, n - 1).astype(np.int32) for x, n in (((a + 1) / 2 * TONES, TONES), ((c + 1) / 2 * TONES, TONES), (v * SHADES, SHADES))]
    return (bins[0] * TONES + bins[1]) * SHADES + bins[2]


def palette(image, mask):
    """물건에 있는 색을 외워요. 색 번호마다: 물건에서 그보다 흔한 색이 차지하는 비율 (0이면 가장 흔한 색, 1이면 없는 색)"""
    core = cv2.erode(mask, np.ones((3, 3), np.uint8)) if min(mask.shape) > 30 else mask
    count = np.bincount(tones(image[(core if core.any() else mask) > 0]), minlength=TONES * TONES * SHADES).astype(np.float32)
    near = cv2.GaussianBlur(count.reshape(TONES, TONES, SHADES), (0, 0), 0.8, borderType=cv2.BORDER_CONSTANT).reshape(-1, SHADES)
    near = cv2.GaussianBlur(near, (5, 1), sigmaX=1.0, sigmaY=1e-3, borderType=cv2.BORDER_CONSTANT).ravel()       # 밝기는 한 칸(×1.35)쯤 달라도 돼요.
    order = np.argsort(-near, kind="stable")
    out = np.empty(len(near), np.float32)
    out[order] = np.cumsum(count[order]) / count.sum()
    out[near < 1e-4 * near.max()] = 1.0
    return out


def _grey(colors):
    """무채색에 가까운 정도. 채널 차이가 밝기의 30%를 넘으면 뚜렷한 색이에요."""
    vivid = np.ptp(colors, axis=1) / np.maximum(colors.max(1), 1)
    return float(np.clip(1 - np.median(vivid) / 0.3, 0, 1))


# ---------------------------------------------------------------- 그림
def at(image, x, y):
    """(x, y) 자리의 값 (선형 보간). x와 y는 모양이 같은 배열이에요."""
    side = 16384            # remap은 한 변이 32767까지라 길면 접어요.
    n = x.size
    wide = min(n, side)

    def fold(v):
        out = np.zeros((-(-n // wide), wide), np.float32)
        out.ravel()[:n] = v.ravel()
        return out

    out = cv2.remap(image, fold(x), fold(y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1, *image.shape[2:])[:n].reshape(*x.shape, *image.shape[2:]).astype(np.float32, copy=False)


def gradient(image):
    """가장 뚜렷한 채널의 기울기 (dx, dy) int16"""
    dx, dy = cv2.Sobel(image, cv2.CV_16S, 1, 0), cv2.Sobel(image, cv2.CV_16S, 0, 1)
    a, b, c = cv2.split(cv2.add(cv2.absdiff(dx, 0), cv2.absdiff(dy, 0)))
    pick_b, pick_c = (b > a) & (b >= c), (c > a) & (c > b)
    choose = lambda v: np.where(pick_c, v[2], np.where(pick_b, v[1], v[0]))
    return choose(cv2.split(dx)), choose(cv2.split(dy))


def regions(image, wanted=None):
    """색이 고른 조각들 [(uint8 마스크, (x, y), 색)]. wanted(색)이 False인 색에서는 시작하지 않아요. 조각끼리 겹칠 수 있어요."""
    h, w = image.shape[:2]
    ys, xs = np.mgrid[SEED_STEP // 2:h:SEED_STEP, SEED_STEP // 2:w:SEED_STEP].reshape(2, -1)
    colors = image[ys, xs].astype(np.float32)
    if wanted is not None:
        ok = wanted(colors)
        xs, ys, colors = xs[ok], ys[ok], colors[ok]
    # 물건의 겉은 고르니까, 색이 빨리 변하는 자리에서는 시작하지 않아요.
    box = np.ones((5, 5), np.uint8)
    steep = (cv2.dilate(image, box) - cv2.erode(image, box))[ys, xs]
    out, seen = [], []
    for flat, slope in FLOOD:
        done = np.zeros((h, w), bool)
        calm = (steep <= flat + slope * colors).all(1)
        for x, y, color in zip(xs[calm].tolist(), ys[calm].tolist(), colors[calm]):
            if done[y, x]:
                continue
            near = flat + slope * color
            mask = np.zeros((h + 2, w + 2), np.uint8)
            tol = tuple(near.tolist())
            _, _, _, (x0, y0, rw, rh) = cv2.floodFill(image, mask, (x, y), 0, tol, tol, 4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | 255 << 8)
            piece = mask[y0 + 1:y0 + rh + 1, x0 + 1:x0 + rw + 1]
            part = image[y0:y0 + rh, x0:x0 + rw]
            half = near * 0.6
            close = cv2.inRange(part, tuple((color - half).tolist()), tuple((color + half).tolist()))
            done[y0:y0 + rh, x0:x0 + rw] |= (close & piece) > 0
            done[y, x] = True
            size = cv2.countNonZero(piece)
            key = np.array([x0, y0, x0 + rw, y0 + rh, size ** 0.5])
            if min(rw, rh) >= 8 and size >= LEAST_REGION and not (seen and (np.abs(np.array(seen) - key).max(1) <= 1.5).any()):
                seen.append(key)        # 너그러움을 바꿔도 그대로인 조각은 한 번만
                out.append((piece, (x0, y0), np.array(cv2.mean(part, piece)[:3], np.float32)))
    return out


# ---------------------------------------------------------------- 등록한 사진 한 장
@dataclass(eq=False)
class Model:
    """좌표는 한가운데가 0이고 크기가 1쯤이 되게 맞춘 것이에요. 점의 수는 모든 Model이 같아서 쌓아 두고 한꺼번에 계산할 수 있어요."""
    label: str
    view: int
    norm: np.ndarray        # (3, 3) 등록한 그림의 px -> 이 좌표
    size: float             # 물건의 긴 변
    points: np.ndarray      # (OUTLINE_N + INNER_N, 2) 둘레 점, 그다음 안쪽 선의 점
    normals: np.ndarray     # 점마다 선에 수직인 방향. 둘레에서는 바깥쪽
    colors: np.ndarray      # 점마다 안쪽 색
    grid: np.ndarray        # (GRID_N, 2) 안쪽 점
    grid_colors: np.ndarray
    lined: bool             # 안쪽에 뚜렷한 선이 있는지. 없으면 안쪽 선의 점은 둘레 점을 되풀이한 것이에요.
    common: float           # 1이면 둘레가 구멍 없는 네모나 타원처럼 흔한 모양, 아니면 0
    grey: float             # 0~1. 1이면 무채색. 밝기만 바꾸면 모든 회색과 같아서 색이 증거가 못 돼요.
    solid: bool             # 그늘진 입체라 너그러운 길로도 볼지
    palette: np.ndarray
    outlines: list          # [(둘레, 색)] 견줄 둘레. 처음은 물건 전체라 색이 None, 나머지는 색이 고른 조각이에요.
    halves: list            # 두 색으로 된 물건이면 색마다의 [(palette, 둘레)]
    photo: np.ndarray       # 등록한 그림을 VIEW_SIDE로 줄인 것
    place: np.ndarray       # (3, 3) 이 좌표 -> photo의 px


def learn(label, index, view: View) -> Model | None:
    """물건이 너무 작아 둘레를 알 수 없으면 None"""
    image, k = fit_within(view.image, VIEW_SIDE)
    h, w = image.shape[:2]
    mask = cv2.resize(view.mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_NEAREST)
    found = cv2.findContours(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[-2]
    area = [abs(cv2.contourArea(c)) for c in found]
    if not area or max(area) < LEAST_REGION:
        return None
    lines = [smooth(c.reshape(-1, 2) - 1.0, 1.5) for c, a in zip(found, area) if a >= 0.01 * max(area) and len(c) > 12]
    big = max(lines, key=lambda p: abs(cv2.contourArea(p.astype(np.float32))))
    center = big.mean(0)
    unit = np.sqrt(((big - center) ** 2).sum(1).mean())
    norm = lambda p: (p - center) / unit
    calm = cv2.medianBlur(image, 5)
    soft = cv2.GaussianBlur(calm, (0, 0), 1.0)
    away = cv2.distanceTransform(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]

    points, normals = _outline(lines, away)
    inner = _inner_lines(soft, away)
    lined = inner is not None
    points, normals = (np.concatenate([a, b]) for a, b in zip((points, normals), inner if lined else (points[::2], normals[::2])))
    colors = at(soft, *(points - 4 * normals).T)

    ys, xs = np.nonzero(away > min(4, 0.6 * away.max()))
    pick = np.resize(np.random.default_rng(0).permutation(len(xs))[:GRID_N], GRID_N)
    grid = np.stack([xs[pick], ys[pick]], 1).astype(float)
    grid_colors = at(soft, *grid.T)
    parts, even = _parts(calm, mask, max(area), big)
    solid = lined and even < EVEN           # 안쪽 선이 없으면 증거가 둘레와 색뿐이라 너그럽게 볼 수 없어요.
    place = np.array([[unit, 0, center[0]], [0, unit, center[1]], [0, 0, 1]])
    sx, sy = w / view.image.shape[1], h / view.image.shape[0]
    to_small = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1]])
    return Model(label, index, np.linalg.inv(place) @ to_small, max(cv2.minAreaRect(norm(big).astype(np.float32))[1]), norm(points), normals, colors, norm(grid), grid_colors,
                 lined, _common(big) if len(lines) == 1 else 0.0, _grey(grid_colors), solid, palette(soft, mask),
                 [(norm(p), c) for p, c in [(big, None), *parts]], [(p, norm(line)) for p, line in _halves(soft, mask)], image, place)


def _outline(lines, away):
    """둘레 점 OUTLINE_N개와 바깥쪽 방향"""
    lines = sorted(lines, key=len, reverse=True)[:MOST_LINES]
    count = [max(8, round(OUTLINE_N * len(p) / sum(map(len, lines)))) for p in lines]
    count[0] = OUTLINE_N - sum(count[1:])
    points, normals = [], []
    for p, n in zip(lines, count):
        z = resample(p, n * 4)
        t = np.roll(z, -2) - np.roll(z, 2)
        nz = -1j * t / np.maximum(np.abs(t), 1e-9)
        points.append(np.stack([z.real, z.imag], 1)[::4])
        normals.append(np.stack([nz.real, nz.imag], 1)[::4])
    points, normals = np.concatenate(points), np.concatenate(normals)
    flip = at(away, *(points + 3 * normals).T) > at(away, *(points - 3 * normals).T)
    return points, np.where(flip[:, None], -normals, normals)


def _inner_lines(soft, away):
    """안쪽의 선에서 고르게 뽑은 점 INNER_N개와 수직 방향. 선이 거의 없으면 None"""
    dx, dy = gradient(soft)
    for low, high in LINES:
        ys, xs = np.nonzero((cv2.Canny(dx, dy, low, high, L2gradient=True) > 0) & (away > 6))
        if len(xs) >= 20:
            break
    else:
        return None
    pick = np.linspace(0, len(xs), INNER_N, endpoint=False).astype(int)
    xs, ys = xs[pick], ys[pick]
    g = np.stack([dx[ys, xs], dy[ys, xs]], 1).astype(float)
    return np.stack([xs, ys], 1).astype(float), g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)


def _parts(calm, mask, area, big):
    """색이 고른 조각의 [(둘레, 색)]과, 촘촘한 조각들이 물건을 덮는 비율"""
    h, w = mask.shape
    inside = np.where(mask[..., None] > 0, calm, 0).astype(np.uint8)
    pieces = [(cv2.countNonZero(p), p, corner, c) for p, corner, c in regions(inside, lambda c: c.max(-1) > 0)]
    out, taken = [], []
    for size, piece, (x, y), color in sorted(pieces, key=lambda p: -p[0]):
        if len(out) >= MOST_PARTS or size < 0.08 * area:
            break
        body = np.zeros((h, w), bool)
        body[y:y + piece.shape[0], x:x + piece.shape[1]] = piece > 0
        # 이미 고른 조각의 일부이면 건너뛰어요. 같은 자리가 너그러움마다 나오거든요.
        if mask[body].mean() < 0.9 or any((body & b).sum() > 0.8 * size and (np.abs(color - c) < slack(c)).all() for b, c in taken):
            continue
        line = big if size > 0.8 * area else outer(piece, (x, y))        # 한 가지 색이면 정확한 둘레를 써요.
        if line is not None:
            out.append((line, color))
            taken.append((body, color))
    flat = np.zeros((h, w), bool)
    for body, color in taken:
        flat |= body & (np.abs(calm - color) < FLOOD[0][0] + FLOOD[0][1] * color).all(2)
    return out, float(flat.sum() / area)


def _halves(image, mask):
    """드릴처럼 두 색으로 된 물건은 한 색이 배경에 묻혀도 다른 색의 모양으로 찾게, 색을 둘로 나눠요. [(palette, 둘레)]"""
    ys, xs = np.nonzero(mask)
    f = np.stack(hue(image[ys, xs]), 1) * (1, 1, 0.5)
    f = f - f.mean(0)
    line = f @ np.linalg.eigh(f.T @ f)[1][:, -1]
    lo, hi = line.min(), max(line.max(), line.min() + 1e-6)
    level, _ = cv2.threshold(((line - lo) / (hi - lo) * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    high = (line - lo) / (hi - lo) * 255 > level
    if min(high.mean(), 1 - high.mean()) < 0.15 or line[high].mean() - line[~high].mean() < 0.35:       # 그늘만으로는 이만큼 갈라지지 않아요.
        return []
    out = []
    for side in (high, ~high):
        part = np.zeros_like(mask)
        part[ys[side], xs[side]] = 1
        part = cv2.morphologyEx(part, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, label, stats, _ = cv2.connectedComponentsWithStats(part, connectivity=4)
        if n > 1:
            best = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
            edge = outer((label == best).astype(np.uint8)) if stats[best, cv2.CC_STAT_AREA] >= 0.1 * len(xs) else None
            if edge is not None:
                out.append((palette(image, part), edge))
    return out


def _common(points):
    """둘레가 세모, 네모, 타원처럼 흔하면 1, 아니면 0. 기울여 보면 모든 네모는 비슷해져요."""
    p = points.astype(np.float32)
    if len(cv2.approxPolyDP(p, 0.02 * cv2.arcLength(p, True), True)) <= 4:
        return 1.0
    m = cv2.moments(p)
    round_ = m["m00"] ** 2 / np.sqrt(m["mu20"] * m["mu02"] - m["mu11"] ** 2)        # 기울여도 그대로인 값이고, 타원이면 4π로 가장 커요.
    return float(round_ > 0.995 * 4 * np.pi)
