"""사진 상태 재기: 흐림, 밝기, 대비, 잡음, 노출.

    q = measure("photo.jpg")
    if not q.ok: print(q.problems)      # ['흐려요. 초점을 맞추거나 흔들리지 않게 찍어 주세요']

긴 변을 1024px로 줄인 크기에서 재요. 그래서 큰 사진을 확대해야만 보이는 흐림이나 잡음은 문제로 보지 않아요.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .image import as_bgr, fit_within

__all__ = ["Quality", "measure", "best"]

SIDE = 1024                     # 재는 크기(긴 변, px)

# ---- 흐림: 가장자리를 한 번 더 흐리게 했을 때 얼마나 약해지는지로, 원래 번진 폭(가우시안 시그마 px)을 거꾸로 구해요.
BASE, AGAIN = 1.0, 2.0          # 잡음을 누르는 흐림, 한 번 더 흐리는 정도(px)
EDGE = 2.5                      # 가장자리로 볼 최소 기울기(밝기/px)
EDGE_NOISE = 5.0                # 잡음이 만드는 기울기의 몇 배를 넘어야 가장자리인지
EDGES = 60                      # 한 방향에 가장자리 점이 이보다 적으면 그 방향은 재지 않아요.
EDGE_SHARE = 0.04               # 전체 가장자리의 이만큼도 안 되는 방향은 재지 않아요.
SHARPEST = 35                   # 가장 또렷한 쪽 몇 %를 볼지. 배경이 일부러 흐린 사진도 초점 맞은 곳이 있으면 괜찮아요.
HALF_BLUR = 1.8                 # 번진 폭이 이만큼이면 sharpness가 0.5

# ---- 잡음
PATCH = 5                       # 잡음을 재는 조각의 한 변(px)
PATCHES = 20000                 # 보는 조각 수
FLAT = 1.7                      # 조각의 분산이 잡음 분산의 이 배 안이면 무늬 없는 조각(카이제곱 24자유도의 98%)

# ---- 문제로 볼 기준
SHARP = 0.5                     # sharpness가 이보다 낮으면 흐림
DARK, DARK_PEAK = 0.16, 0.45    # 평균이 어둡고, 가장 밝은 쪽(99%)도 이보다 어두우면 너무 어두움
BRIGHT = 0.90                   # 평균 밝기가 이보다 높고 하얗게 날아간 곳도 있으면 너무 밝음
BLOWN, CRUSHED = 0.25, 0.60     # 하얗게(까만 넓이를 뺀 것. 체스판 같은 흑백 도안은 괜찮아요), 까맣게 뭉개진 넓이의 한도
PALE = 0.15                     # 무늬가 있는데 밝기의 폭이 이보다 좁으면 뿌연 사진
NOISY = 11.0                    # 회색조 잡음의 한도. 색마다 따로 끼는 잡음이면 채널 표준편차로 16쯤


@dataclass
class Quality:
    """사진 상태. 문제가 없으면 problems가 비고 ok가 True예요."""
    sharpness: float | None     # 0~1. 0.5보다 낮으면 흐림. 벽처럼 가장자리가 없어서 알 수 없으면 None
    brightness: float           # 평균 밝기 0~1
    contrast: float             # 밝기의 폭(1%~99%) 0~1
    noise: float                # 회색조 잡음의 표준편차(0~255 기준). 색마다 따로 끼는 잡음은 약 2/3로 나와요.
    over: float                 # 하얗게 날아간 넓이 0~1
    under: float                # 까맣게 뭉개진 넓이 0~1
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict:
        """JSON으로 바로 쓸 수 있는 dict"""
        return {**asdict(self), "ok": self.ok}


def measure(image) -> Quality:
    """사진 상태를 재요.

    q = measure("photo.jpg");  print(q.ok, q.sharpness, q.problems)
    """
    bgr, _ = fit_within(as_bgr(image), SIDE)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    low, high = np.percentile(gray, [1, 99])
    noise = _noise(gray)
    spread = _edge_spread(gray, noise)
    q = Quality(sharpness=None if spread is None else round(float(1 / (1 + (spread / HALF_BLUR) ** 2)), 4),
                brightness=round(float(gray.mean()) / 255, 4), contrast=round(float(high - low) / 255, 4), noise=round(noise, 2),
                over=round(float((bgr.min(axis=2) >= 253).mean()), 4), under=round(float((bgr.max(axis=2) <= 2).mean()), 4))
    if q.brightness < DARK and high < DARK_PEAK * 255 or q.under > CRUSHED:
        q.problems.append("너무 어두워요. 불을 켜거나 노출을 올려 주세요")
    if q.over - q.under > BLOWN or q.brightness > BRIGHT and q.over > 0.05:
        q.problems.append("너무 밝아요. 하얗게 날아간 곳이 있어요. 노출을 낮춰 주세요")
    if q.sharpness is not None and q.sharpness < SHARP:
        q.problems.append("흐려요. 초점을 맞추거나 흔들리지 않게 찍어 주세요")
    if q.sharpness is not None and q.contrast < PALE:
        q.problems.append("뿌옇게 보여요. 렌즈를 닦거나 역광을 피해 주세요")
    if q.noise > NOISY:
        q.problems.append("잡음이 많아요. 더 밝은 곳에서 찍거나 감도(ISO)를 낮춰 주세요")
    return q


def best(images) -> int:
    """같은 것을 여러 번 찍은 사진 가운데 가장 잘 나온 것의 번호. 점수가 같으면 앞의 것이에요.

    shots = [camera.read()[1] for _ in range(10)];  good = shots[best(shots)]
    """
    if isinstance(images, (str, bytes)) or (isinstance(images, np.ndarray) and images.ndim < 4) or not hasattr(images, "__iter__"):
        raise ValueError("사진 여러 장을 목록으로 주세요: best([a, b, c])")
    worth = [_worth(measure(i)) for i in images]
    if not worth:
        raise ValueError("고를 사진이 없어요")
    return int(np.argmax(worth))


def _worth(q):
    """가장자리가 하나도 없는 것은 심하게 흐린 것일 수 있어서 가장 낮게 봐요."""
    exposure = (1 - q.over) * (1 - q.under) * min(1.0, q.contrast / 0.5) * min(1.0, q.brightness / DARK)
    return (q.sharpness or 0.0) * exposure / (1 + (q.noise / NOISY) ** 2) + 1e-3 * exposure


def _noise(gray) -> float:
    """잡음의 표준편차. 무늬는 조각 안에서 규칙이 있지만 잡음은 모든 방향으로 고르게 퍼지므로, 가장 작은 고윳값이 잡음이에요."""
    h, w = gray.shape
    if min(h, w) < 2 * PATCH:
        return 0.0
    step = max(1, int(np.sqrt(h * w / PATCHES)))
    windows = np.lib.stride_tricks.sliding_window_view(gray, (PATCH, PATCH))[::step, ::step]
    p = windows.reshape(-1, PATCH * PATCH).astype(np.float32)
    usable = (p.min(axis=1) > 2) & (p.max(axis=1) < 253)            # 잘려 나간 곳은 잡음도 잘려서 못 써요.
    if usable.sum() < 4 * PATCH * PATCH:
        return 0.0
    p = p[usable]
    spread, level = p.var(axis=1), np.inf
    for _ in range(4):          # 지금 짐작한 잡음으로 설명되는 평평한 조각만 남기며 다시 재요.
        flat = p[spread <= FLAT * level]
        if len(flat) < 4 * PATCH * PATCH:
            break
        flat = flat - flat.mean(axis=0)
        level = np.linalg.eigvalsh((flat.T @ flat).astype(np.float64) / len(flat))[0]
        level = max(level, 0) / (1 - np.sqrt(PATCH * PATCH / len(flat))) ** 2       # 조각 수가 유한해서 작게 나오는 몫
    return float(np.sqrt(max(level - 1 / 12, 0)))                   # 1/12은 정수로 반올림한 몫


def _edge_spread(gray, noise):
    """가장 또렷한 가장자리들이 번진 폭(px). 네 방향 가운데 가장 나쁜 것(흔들림은 한 방향만 흐려요). 가장자리가 없으면 None"""
    if min(gray.shape) < 16:
        return None
    img = gray.astype(np.float32)

    def slope(sigma):
        soft = cv2.GaussianBlur(img, (0, 0), sigma)
        gx, gy = (cv2.Sobel(soft, cv2.CV_32F, dx, 1 - dx, ksize=3, scale=1 / 8, borderType=cv2.BORDER_REPLICATE) for dx in (1, 0))
        return gx, gy, cv2.magnitude(gx, gy)

    gx, gy, g = slope(BASE)
    way = np.rint(np.arctan2(gy, gx) / (np.pi / 4)).astype(int) % 4      # 0 가로, 1 대각선, 2 세로, 3 반대 대각선
    around = cv2.copyMakeBorder(g, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    h, w = g.shape
    limit = max(EDGE, EDGE_NOISE * noise / (np.sqrt(8 * np.pi) * BASE ** 2))        # 뒤쪽은 잡음의 기울기 표준편차
    strong = np.zeros((h, w), bool)
    for k, (dx, dy) in enumerate([(1, 0), (1, 1), (0, 1), (-1, 1)]):
        ahead, behind = around[1 + dy:1 + dy + h, 1 + dx:1 + dx + w], around[1 - dy:1 - dy + h, 1 - dx:1 - dx + w]
        strong |= (way == k) & (g > limit) & (g >= ahead) & (g > behind)
    margin = 4                  # 그림의 끝은 흐림 계산이 맞지 않아요.
    strong[:margin] = strong[-margin:] = strong[:, :margin] = strong[:, -margin:] = False
    if strong.sum() < EDGES:
        return None
    again = slope(np.hypot(BASE, AGAIN))[2]
    ratio2 = (g[strong] / np.maximum(again[strong], 1e-3)) ** 2     # = (폭² + BASE² + AGAIN²) / (폭² + BASE²)
    width = np.sqrt(np.maximum(AGAIN ** 2 / np.maximum(ratio2 - 1, 1e-3) - BASE ** 2, 0))
    way = way[strong]
    parts = [width[way == k] for k in range(4)]
    parts = [p for p in parts if len(p) >= max(EDGES, EDGE_SHARE * len(width))] or [width]
    return max(float(np.percentile(p, SHARPEST)) for p in parts)
