"""어림한 자세를 사진의 가장자리에 맞춰 다듬고, 얼마나 맞는지 점수를 매겨요. 윤곽 엔진의 둘째 단계예요.

자세 여럿을 한꺼번에 계산해요. who는 자세마다 몇 번째 물건인지, H는 물건 좌표를 그림의 px로 옮기는 3x3이에요.
길이 둘이에요. 엄격한 길(refine, judge)은 색이 고른 물건을 등록한 색 그대로 확인하고,
너그러운 길(settle, weigh)은 그늘과 반사가 있는 입체를 "물건에 있는 색"과 여러 증거의 저울질로 확인해요.
"""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

from ..image import fit_within
from .contour_model import OUTLINE_N, Model, at, gain_and_cast, hue, lit, same, tones

LEAST_SIZE, MOST_SIZE = 40.0, 1.6       # 물건의 긴 변: 적어도 몇 px, 많아야 그림 긴 변의 몇 배
MOST_SQUASH = 2.1           # 기울여 보면 한쪽이 줄어요. cos 60° = 1/2이 한계예요.
RARE_SQUASH = 1.6           # cos 51°. 이보다 납작하면 다른 물건을 억지로 맞춘 경우가 더 많아요.
LEAST_PROOF = 0.4           # 둘레의 이만큼은 맞아야 해요. 절반이 가려지면 둘레는 보통 45~60%가 보여요.
GRAINY = 0.8                # 낟알(grain)의 이 배수보다 약한 가장자리는 잡음만으로도 생겨요.
DEEP = 5                    # 둘레에서 안쪽으로 여기까지 색을 봐요 (px). 흐린 사진은 가장자리 바로 안쪽 색이 배경과 섞여요.
PAINT_SIDE = 320            # 색을 칠해 볼 때의 긴 변. 잡음이 눌리고 빨라요.
COVER = 0.75, 0.95          # 물건 색의 이만큼을 덮는 색들로 칠해요. 좁게도 넓게도 칠해 봐요.
# 저울의 눈금. 실제 사진 120장(YCB-V)의 자세 2만 2천 개에서 맞는 것과 틀린 것을 가르게 정했어요(로지스틱 회귀, 장면을 하나씩 빼고 확인).
PROOF = 16.8                # 둘레·선·색이 맞는 정도
DIM, TINY, GREY = 2.1, 2.6, 3.4     # 밝기가 달라진 만큼, 작은 만큼, 무채색인 만큼 깎아요. 흰색과 검은색은 어디에나 있어요.
LOOSE_NEED = 7.2            # 이만큼은 모여야 0.5점
# 다듬는 순서: (가장자리를 찾는 거리 px, 푸는 값의 수). 4는 닮음, 6은 기울기, 8은 원근까지.
# 반쯤 가려진 물건은 값을 많이 풀면 엉뚱하게 찌그러지고, 비스듬한 물건은 닮음만으로 안 맞아서 둘 다 확인해요.
FLAT = (10, 4), (8, 4), (6, 4), (4, 4)
TILTED = (9, 6), (7, 6), (6, 6), (5, 6), (4, 8), (4, 8), (4, 8)
LOOSE_FLAT = (12, 4), (8, 4), (6, 4)
LOOSE_TILTED = (8, 6), (6, 6), (5, 6)


# ---------------------------------------------------------------- 자세
def project(H, p):
    """점 (n, k, 2)를 자세 (n, 3, 3)으로 옮긴 x와 y (n, k)"""
    H, px, py = H.astype(p.dtype, copy=False), p[..., 0], p[..., 1]
    x, y, z = (H[:, i, 0, None] * px + H[:, i, 1, None] * py + H[:, i, 2, None] for i in range(3))
    return x / z, y / z


def slope(H):
    """물건 한가운데에서의 2x2 변환 (H[2, 2] = 1일 때). 원근이 있으면 H의 왼쪽 위 네 값과 달라요."""
    return H[:, :2, :2] - H[:, :2, 2:] @ H[:, 2:, :2]


def turned(H, n):
    """선에 수직인 방향을 옮겨요 (길이 1)"""
    (a, b), (c, d) = np.moveaxis(slope(H), 0, -1)[..., None].astype(n.dtype, copy=False)
    x, y = d * n[..., 0] - c * n[..., 1], a * n[..., 1] - b * n[..., 0]      # 역변환의 전치. 크기는 어차피 1로 맞춰요.
    size = np.sign(a * d - b * c) * np.maximum(np.hypot(x, y), 1e-9)
    return x / size, y / size


def stretch(H):
    """(가장 늘어난 쪽의 배율, 가장 줄어든 쪽의 배율)"""
    (a, b), (c, d) = np.moveaxis(slope(H), 0, -1)
    p, q = np.hypot(a + d, b - c), np.hypot(a - d, b + c)
    return (p + q) / 2, np.abs(p - q) / 2


def sane(H, size, side):
    """물건으로 있을 수 있는 크기와 찌그러짐인지. 뒤집힌 것도 아니에요."""
    wide, narrow = stretch(H)
    return (np.linalg.det(slope(H)) > 0) & (wide * size > LEAST_SIZE) & (wide * size < MOST_SIZE * side) & (wide < MOST_SQUASH * narrow)


class Bank:
    """등록한 물건 모두를 한 배열로 쌓은 것. 이름은 Model과 같고, 맨 앞에 물건 차원이 붙어요."""

    def __init__(self, models: list[Model]):
        for name in ("points", "normals", "colors", "grid", "grid_colors"):
            setattr(self, name, np.stack([getattr(m, name) for m in models]).astype(np.float32))
        for name in ("size", "lined", "common", "grey", "solid", "palette"):
            setattr(self, name, np.array([getattr(m, name) for m in models]))
        self.plain = self.common * ~self.lined          # 1이면 흔한 둘레에 안쪽 선도 없음
        self.weights = np.stack([_clearness(m) for m in models]).astype(np.float32)       # 등록한 사진에서 그 점의 가장자리가 얼마나 뚜렷한지 0~1


def _clearness(m):
    lone = SimpleNamespace(points=m.points[None].astype(np.float32), normals=m.normals[None].astype(np.float32))
    size, _, off = Loose(m.photo).edges(lone, np.zeros(1, int), m.place[None], 5)[:3]
    return (0.15 + 0.85 * np.minimum(size / 40, 1) * (np.abs(off) <= 3))[0]


def _nudge(points, H, x, y, nx, ny, off, weight, free):
    """점마다 수직으로 off만큼 가게 자세를 한 번 고쳐요. 풀 값의 수는 free예요."""
    u, v = points[..., 0], points[..., 1]
    # 물건 좌표에서 조금 움직이는 변환 D를 H 뒤에 곱해요: H (I + D)
    h = H.astype(points.dtype)[..., None]
    w = h[:, 2, 0] * u + h[:, 2, 1] * v + h[:, 2, 2]
    # n·(∂p/∂u), 여기서 u는 물건 좌표
    gx, gy = ((nx * (h[:, 0, i] - x * h[:, 2, i]) + ny * (h[:, 1, i] - y * h[:, 2, i])) / w for i in (0, 1))
    if free == 4:
        J = np.stack([gx, gy, gx * u + gy * v, -gx * v + gy * u], -1)
    else:
        J = np.stack([gx, gy, gx * u, gx * v, gy * u, gy * v, -(gx * u + gy * v) * u, -(gx * u + gy * v) * v][:free], -1)
    Jt = (J * weight[..., None]).transpose(0, 2, 1)
    A, b = (Jt @ J).astype(float), (Jt @ off[..., None]).astype(float)
    tie = np.full(free, 0.02)
    tie[:2], tie[6:] = 0, 0.5       # 원근은 증거가 넉넉할 때만
    trace = np.trace(A[:, 2:, 2:], axis1=1, axis2=2) / (free - 2) + 1e-6
    d = np.linalg.solve(A + (tie * trace[:, None] + 1e-6)[:, None] * np.eye(free), b)[..., 0]
    D = np.zeros((len(H), 3, 3)) + np.eye(3)
    D[:, :2, 2] = d[:, :2]
    if free == 4:
        D[:, 0, 0] += d[:, 2]; D[:, 1, 1] += d[:, 2]; D[:, 0, 1] -= d[:, 3]; D[:, 1, 0] += d[:, 3]
    else:
        D[:, :2, :2] += d[:, 2:6].reshape(-1, 2, 2)
        if free == 8:
            D[:, 2, :2] = np.clip(d[:, 6:], -0.2, 0.2)
    new = H @ D
    ok = np.isfinite(new).all((1, 2)) & (np.abs(new[:, 2, 2]) > 0.2) & (np.abs(d).max(1) < 0.8)
    return np.where(ok[:, None, None], new / np.where(np.abs(new[:, 2:, 2:]) > 1e-9, new[:, 2:, 2:], 1), H)


def _widest(diff):
    """색 차이에서 가장 큰 채널"""
    diff = np.abs(diff)
    return np.maximum(np.maximum(diff[..., 0], diff[..., 1]), diff[..., 2])


def _across(image, x, y, nx, ny, o):
    """점마다 수직 방향으로 o만큼씩 떨어진 자리의 색 (n, k, len(o), 3)"""
    return at(image, x[..., None] + nx[..., None] * o, y[..., None] + ny[..., None] * o)


def _take(line, k):
    return np.take_along_axis(line, k[..., None, None], 2)[:, :, 0]


def _robust(off):
    """몇 px쯤 어긋나는 것이 보통인지에 견줘, 유난히 어긋난 점을 덜 믿는 무게"""
    return 1 / (1 + (off / (2 * np.maximum(np.median(np.abs(off), axis=1, keepdims=True), 1))) ** 2)


# ---------------------------------------------------------------- 엄격한 길
def grain(image):
    """낟알: 옆 px와 제멋대로 다른 정도. 보통 사진은 8을 넘지 않고, 채널마다 40씩 흔들리는 잡음은 50이에요."""
    ripple = cv2.filter2D(image, cv2.CV_32F, np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]) / 6)[::2, ::2]
    return float(np.median(np.abs(ripple).max(-1)))


def _look(bank, who, H, soft, reach, tint, step=1, noise=0.0):
    """둘레 점마다 수직 방향으로 가장 뚜렷한 가장자리를 찾아요.

    (x, y, nx, ny, 어긋난 px, 세기, 안쪽 색이 등록한 색인지, 가장자리 안팎이 다른지, 안쪽 색, 바깥쪽 색)
    """
    x, y = project(H, bank.points[who, ::step])
    nx, ny = turned(H, bank.normals[who, ::step])
    o = np.arange(-reach - DEEP, reach + DEEP + 1, dtype=np.float32)
    line = _across(soft, x, y, nx, ny, o)
    size = _widest(line[:, :, DEEP + 2:len(o) - DEEP + 2] - line[:, :, DEEP - 2:-DEEP - 2])      # 4px 사이의 색 변화
    k = (size * np.exp(-(o[DEEP:-DEEP] / (1.2 * reach)) ** 2)).argmax(-1)       # 비슷하면 가까운 것
    best = np.take_along_axis(size, k[..., None], 2)[..., 0]
    want = np.minimum(bank.colors[who, ::step] * tint[:, None], 255)
    near, deep, beyond = (_take(line, k + DEEP + d) for d in (-3, -DEEP, 3))
    inside = same(near, want) | same(deep, want)
    least = np.maximum(max(12, GRAINY * noise), 0.1 * _widest(want))        # 잡음보다 크고, 물건 밝기의 10%보다 큰 변화만 가장자리예요.
    strong = (best > least) & (_widest(beyond - deep) > 0.6 * least)
    return x, y, nx, ny, o[DEEP:-DEEP][k], best, inside, strong, deep, beyond


def _light(bank, who, H, soft, step=1):
    """안쪽 점들의 색으로 조명을 어림해요. (채널마다의 밝기 배율, 그 배율로 색이 맞는 점의 비율). 가려진 점이 섞여 있어도 돼요."""
    x, y = project(H, bank.grid[who, ::step])
    ok = (x >= 0) & (y >= 0) & (x < soft.shape[1]) & (y < soft.shape[0])
    known, seen = bank.grid_colors[who, ::step], at(soft, x, y)
    some = np.s_[:, ::known.shape[1] // 16]
    ratio = (seen[some] + 1) / (known[some] + 1)
    tint, share = np.ones((len(H), 3), np.float32), np.zeros(len(H))
    agree = lambda t: same(seen, np.minimum(known * t[:, None], 255)) & ok
    # 점 하나하나의 배율을 후보로 삼아 가장 많은 점이 따르는 것을 골라요. 절반 넘게 가려졌을 때 가린 물건의 색을 따라가지 않게, 조명일 수 있는 배율만 봐요.
    likely = lit(*gain_and_cast(seen[some], known[some]))
    for j in range(ratio.shape[1]):
        s = agree(ratio[:, j]).mean(1) * likely[:, j]
        better = s > share
        tint[better], share[better] = ratio[better, j], s[better]
    for _ in range(2):
        good = agree(tint)[..., None] & (seen < 250)
        top, low = (seen * known * good).sum(1), (known * known * good).sum(1)
        tint = np.where(low > 0, top / np.maximum(low, 1e-6), tint)
    return tint, agree(tint).mean(1)


def refine(bank, who, H, soft, steps, keep=None):
    """가장자리에 맞춰 자세를 다듬어요. keep을 주면 두 번 고친 뒤 잘 맞아 가는 것만 그만큼 남겨요. (who, H)"""
    H = H / H[:, 2:, 2:]
    for i, (reach, free) in enumerate(steps):
        if i % 2 == 0:
            tint, _ = _light(bank, who, H, soft, 2)
        rough = 2 if i < len(steps) - 2 else 1          # 처음에는 점을 반만 봐도 돼요.
        x, y, nx, ny, off, size, inside, strong, _, _ = _look(bank, who, H, soft, reach, tint, rough)
        weight = np.minimum(size / 25, 1) * strong * np.where(inside, 1, 0.15) * _robust(off)      # 안쪽 색이 다르면 가린 물건의 가장자리일 거예요.
        H = _nudge(bank.points[who, ::rough], H, x, y, nx, ny, off, weight, free)
        if i == 1 and keep is not None and len(H) > keep:
            good = np.sort(np.argsort(-(weight * np.exp(-(off / 2) ** 2)).sum(1), kind="stable")[:keep])
            who, H, tint = who[good], H[good], tint[good]
    return who, H


def judge(bank, who, H, soft, noise=0.0):
    """다듬은 자세를 엄격하게 확인해요. noise는 흐리기 전 그림의 grain()이에요. (점수, {이유: 값})"""
    tint, color = _light(bank, who, H, soft)
    _, _, _, _, off, _, inside, strong, deep, beyond = _look(bank, who, H, soft, 4, tint, noise=noise)
    usual = bank.grid_colors[who].mean(1)
    gain, cast = gain_and_cast(np.minimum(usual * tint, 255), usual)
    wide, narrow = stretch(H)
    size, squash = bank.size[who] * np.sqrt(wide * narrow), wide / narrow
    c = OUTLINE_N
    hit = inside & strong & (np.abs(off) <= 3)
    snug = hit * np.exp(-(off / (1.5 + 0.01 * size[:, None])) ** 2)     # 큰 물건은 등록한 둘레의 오차도 커져서 1%만큼 봐줘요.
    visible = inside | hit | _see_through(hit, deep, beyond)
    outline, inner = snug[:, :c].mean(1), snug[:, c:].mean(1)
    # 색은 맞는데 가장자리가 없거나 배경이 비쳐 보이면 틀렸다는 증거예요. 다른 색이면 가려진 것일 수 있어요.
    clear = snug.sum(1) / np.maximum(visible.sum(1), 1)
    trust = np.where(~bank.lined, 1.0, np.where(bank.common > 0, 1 / 3, 2 / 3))[who]        # 흔한 둘레면 안쪽 선을 더 믿어요.
    # 둘레는 다 보이는데 안쪽 색이 다르면 둘레만 닮은 다른 물건이에요.
    proof = (trust * outline + (1 - trust) * inner) * clear ** 1.5 * np.minimum(1, (color + 0.1) / np.maximum(outline, 1e-6))
    need = _need(bank, who, size, squash, gain, cast, _gaps(hit[:, :c]))
    score = np.where(proof < need, 0.5 * proof / need, 0.5 + 0.5 * (proof - need) / (1 - need)) * lit(gain, cast)
    return score, dict(outline=outline, inner=inner, clear=clear, color=color, gain=gain, cast=cast, squash=squash, size=size, need=need)


def _see_through(hit, deep, beyond):
    """물건이 있어야 할 자리에 바로 옆의 배경이 보이는 점. 가려진 것이 아니라 물건이 없는 거예요.

    화살표를 찾을 때 같은 색 세모를 '꼬리가 가려진 화살표'로 잘못 보는 것을 막아요.
    """
    around, there = beyond[:, None, :OUTLINE_N:3], hit[:, None, :OUTLINE_N:3]
    alike = (same(deep[:, :, None], around, 0.7) & there).sum(2)
    return ~hit & (alike >= 0.25 * there.sum(2))


def _gaps(hit):
    """둘레가 끊긴 곳의 수. 한 물건에 가리면 한 번 끊기고, 우연히 맞은 둘레는 여러 번 끊겨요."""
    run = sum(np.roll(hit, i, 1).astype(int) for i in range(-3, 4)) >= 4
    return (run & ~np.roll(run, 1, 1)).sum(1)


def _need(bank, who, size, squash, gain, cast, gaps):
    """0.5점을 받는 데 필요한 증거 (둘레에서 맞은 비율).

    반듯이 놓이고 조명이 같으면 둘레의 40%로 충분해요. 기울기, 밝기, 색조, 끊긴 둘레처럼
    맞추려고 끌어다 쓴 핑계가 늘수록 우연히 맞기 쉬워서 더 많은 증거를 바라요. 안쪽에 선도 없는 흔한 네모는 거의 다 보여야 해요.
    """
    plain, grey = bank.plain[who], bank.grey[who]
    excuse = ((0.2 + 0.4 * plain) * (squash - 1) + 0.5 * np.maximum(squash - RARE_SQUASH, 0) + (0.2 + 0.2 * grey) * np.abs(np.log(np.maximum(gain, 1e-6)))
              + 0.3 * cast + 0.04 * np.maximum(gaps - 1, 0))
    tiny = np.clip((80 - size) / 40, 0, 1)      # 40~80px인 물건은 둘레가 짧아 우연히 맞기 쉬워요.
    return np.minimum(LEAST_PROOF + 0.3 * plain + 0.05 * grey + 0.1 * tiny + excuse, 0.85)


# ---------------------------------------------------------------- 너그러운 길
class Loose:
    """물건에 있는 색으로 그림을 칠해 보고, 둘레와 선과 색의 증거를 한꺼번에 저울질해요."""

    def __init__(self, work):
        small, _ = fit_within(work, PAINT_SIDE)
        self.soft = cv2.GaussianBlur(cv2.medianBlur(work, 5), (0, 0), 1.5)
        self.tone = tones(cv2.GaussianBlur(cv2.medianBlur(small, 3), (0, 0), 0.8))

    def mine(self, bank, who, x, y, shape=None):
        """크기가 shape인 그림(기본은 work)의 자리 (x, y)가 물건 색인지. 화면 밖은 아니에요."""
        h, w = self.tone.shape
        rows, cols = (shape or self.soft.shape)[:2]
        xi, yi = np.floor((x + 0.5) * (w / cols)).astype(int), np.floor((y + 0.5) * (h / rows)).astype(int)
        inside = (xi >= 0) & (yi >= 0) & (xi < w) & (yi < h)
        tone = self.tone[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)]
        return inside & (bank.palette[who[:, None], tone] <= COVER[-1])

    def color(self, bank, who, H, shape=None, step=1):
        """(안쪽이 물건 색인 비율, 바로 바깥이 물건 색인 비율)"""
        rim = slice(0, OUTLINE_N, step)
        ring = bank.points[who, rim] + 0.1 * bank.size[who, None, None] * bank.normals[who, rim]
        return tuple(self.mine(bank, who, *project(H, p), shape).mean(1) for p in (bank.grid[who, ::step], ring))

    def edges(self, bank, who, H, reach, step=1):
        """점마다 (가장자리 세기, 방향이 맞는지, 어긋난 px, x, y, nx, ny). 색은 묻지 않아요."""
        x, y = project(H, bank.points[who, ::step])
        nx, ny = turned(H, bank.normals[who, ::step])
        o = np.arange(-reach - 2, reach + 3, dtype=np.float32)
        line = _across(self.soft, x, y, nx, ny, o)
        size = _widest(line[:, :, 4:] - line[:, :, :-4])
        k = (size * np.exp(-(o[2:-2] / (1.2 * reach)) ** 2)).argmax(-1)
        off, best = o[2:-2][k], np.take_along_axis(size, k[..., None], 2)[..., 0]
        # 가장자리를 따라가는 방향의 변화가 더 크면 다른 방향의 선이에요.
        side = _across(self.soft, x + nx * off, y + ny * off, -ny, nx, np.float32([-2, 2]))
        along = _widest(side[:, :, 1] - side[:, :, 0])
        return best, best / (best + along + 1e-6), off, x, y, nx, ny

    def settle(self, bank, who, H, steps):
        """refine과 같지만, 안쪽 색을 물건에 있는 색인지로만 봐서 그늘과 반사에 흔들리지 않아요. (who, H)"""
        H = H / H[:, 2:, 2:]
        for i, (reach, free) in enumerate(steps):
            rough = 2 if i < len(steps) - 1 else 1
            size, straight, off, x, y, nx, ny = self.edges(bank, who, H, reach, rough)
            mine = self.mine(bank, who, x + (off - 4) * nx, y + (off - 4) * ny)
            weight = bank.weights[who, ::rough] * np.clip((size - 6) / 20, 0, 1) * straight * np.where(mine, 1, 0.2) * _robust(off)
            H = _nudge(bank.points[who, ::rough], H, x, y, nx, ny, off, weight, free)
        return who, H

    def evidence(self, bank, who, H):
        size, straight, off = self.edges(bank, who, H, 8)[:3]
        px = bank.size[who] * np.sqrt(np.prod(stretch(H), axis=0))
        fit = np.exp(-(off / (1.5 + 0.015 * px[:, None])) ** 2) * np.clip((size - 6) / 20, 0, 1) * np.clip(2.5 * straight - 0.75, 0, 1)
        w, c = bank.weights[who], OUTLINE_N
        outline, inner = ((fit[:, s] * w[:, s]).sum(1) / w[:, s].sum(1) for s in (slice(c), slice(c, None)))
        x, y = project(H, bank.grid[who])
        ok = (x >= 0) & (y >= 0) & (x < self.soft.shape[1]) & (y < self.soft.shape[0])
        # 자리마다 등록한 색과 견줘요. 그늘과 반사가 있어서 밝기는 너그럽게, 색조는 조금 덜 너그럽게 봐요.
        (a, b, v), (a0, b0, v0) = hue(at(self.soft, x, y)), hue(bank.grid_colors[who])
        gain = np.median(v - v0, axis=1)
        alike = np.exp(-((a - a0) ** 2 + (b - b0) ** 2) / 0.15 ** 2 - ((v - v0 - gain[:, None]) / 0.3) ** 2)
        return dict(outline=outline, inner=inner, match=(alike * ok).mean(1), gain=np.abs(gain), size=px)

    def weigh(self, bank, who, H):
        """증거를 저울질해요. 돌려주는 것은 judge와 같아요."""
        F = self.evidence(bank, who, H)
        # 둘레, 안쪽 선, 색 가운데 하나라도 없으면 아닌 것이라 곱해서 봐요.
        whole = np.prod([np.clip(F[k], 0.01, 1) for k in ("outline", "inner", "match")], axis=0) ** (1 / 3)
        z = PROOF * whole - DIM * F["gain"] - TINY * np.clip(np.log2(200 / F["size"]), 0, 3) - GREY * bank.grey[who] - LOOSE_NEED
        return 1 / (1 + np.exp(-0.35 * z)), dict(F, whole=whole)
