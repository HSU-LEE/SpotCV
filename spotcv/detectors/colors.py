"""색으로 찾는 인식기.

    spotcv.detect(image, "color")                         # 뚜렷한 색 전부
    spotcv.detect(image, "color", colors=["빨강", "blue"])
    ColorDetector.from_sample(photo, (x, y, w, h), "내 상자")   # 사진에서 색 배우기

색 이름은 조명 세기에 흔들리지 않는 색상과 채도로 정하고, 밝기는 꼭 필요한 데(갈색과 주황, 무채색)만 써요.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from ..image import as_bgr, fit_within, to_original
from ..registry import Detector, register
from ..types import Detection

__all__ = ["ColorDetector"]

COLORS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "brown", "white", "gray", "black")
NEUTRAL = ("white", "gray", "black")
SHADED = ("yellow", "orange", "brown")      # 한 물건의 밝은 쪽과 어두운 쪽이 서로 다른 이름이 되는 것
ALIASES = {"red": "빨강 빨간 빨간색 적색", "orange": "주황 주황색 오렌지 오렌지색", "yellow": "노랑 노란 노란색 황색",
           "green": "초록 초록색 녹색", "cyan": "청록 청록색 하늘색", "blue": "파랑 파란 파란색 청색", "purple": "보라 보라색 자주 자주색",
           "pink": "분홍 분홍색 핑크", "brown": "갈색 밤색", "white": "흰색 하양 하얀 하얀색 백색", "gray": "회색 grey", "black": "검정 검은 검은색 검정색 흑색"}
_CANONICAL = {word: name for name, words in ALIASES.items() for word in (name, *words.split())}

# 색상(OpenCV 눈금 0~180)의 경계. 순색은 빨강 0, 노랑 30, 초록 60, 청록 90, 파랑 120, 자홍 150이에요.
# 사람이 보라로 부르는 폭과 노랑으로 부르는 폭이 달라서 간격이 고르지 않아요.
HUES = ((0, "red"), (6.5, "orange"), (21, "yellow"), (35, "green"), (81, "cyan"), (98, "blue"), (127, "purple"), (149, "pink"), (169, "red"))
MIN_SATURATION = 0.30           # 이보다 옅으면 이름을 붙이지 않아요. 노란 조명 아래의 흰 종이가 0.3 가까이 돼요.
WARM_SATURATION = 0.45          # 주황·갈색은 더 진해야 해요. 베이지, 나무, 살색이 0.3~0.45에 있어요.
PINK_SATURATION = 0.22, 0.58    # 빨강 중에서 이만큼 옅고 밝으면 분홍
MIN_CHROMA = 18                 # 가장 센 채널과 가장 약한 채널의 차이. 이보다 작으면 잡음과 구별되지 않아요.
BROWN_BELOW = 180               # 주황 색상이 이보다 어두우면 갈색
NEUTRAL_SATURATION = 0.16       # 무채색으로 보는 채도의 끝
BLACK_BELOW, WHITE_FROM = 62, 200       # 무채색의 밝기 경계
DIM_PICTURE, NORMAL_PICTURE = 150, 230  # 가장 밝은 곳이 150 이하면 어두운 조명(약 65%), 230 이상이면 보통 조명. 그 사이는 조금씩 밝혀요.
FULL_BRIGHT, MAX_GAIN = 230, 3.3        # 어두운 조명이면 가장 밝은 곳이 흰색(230)이라 보고 밝혀요. 많아야 3.3배
NEUTRAL_MAX_GAIN = 2.2                  # 무채색은 덜 밝혀요. 짙은 회색 책상만 찍은 사진의 책상을 흰색이라고 하지 않게요.
LIT_SHARE = 0.65                        # 가장 밝은 곳이 주황 물건 밝기의 65%도 안 되면 흰 것이 아니라 어두운 배경이라 조명을 알 수 없어요.
CLIPPED = 252                           # 빨강 채널이 이 이상이면 넘쳐서 잘렸을 수 있고, 그러면 주황이 노랑 쪽으로 밀려 보여요.
CLIPPED_YELLOW = 23.5                   # 그래서 넘친 픽셀은 색상이 이보다 커야 노랑. 보통 노란 물건은 25가 넘어요.
SHADE_STEP = 0.08, 10                   # 이웃 픽셀의 밝기가 (제 밝기의 8% + 10)보다 완만하게 변하면 한 물건의 명암이에요.

SAMPLE_TOLERANCE = 14, 26       # 배운 색과 달라도 되는 정도(Lab 거리). 표본이 고르지 않으면 넓혀요.
SAMPLE_GAIN = 0.36, 2.2         # 배운 색보다 어둡거나 밝아도 되는 배율
NEUTRAL_GAIN = 0.7, 1.35        # 무채색은 밝기가 곧 색이라 좁게 봐요.

WORK_SIDE = 1600        # 더 큰 그림은 줄여서 찾고 좌표를 되돌려요.
MIN_SHARE = 0.0005      # 기본 min_area: 그림 넓이의 0.05% (960x720에서 약 19x19px)
MIN_THICKNESS = 5       # 평균 두께(px)가 이보다 얇으면 두 색이 섞인 테두리로 봐요.
RIM = 3                 # 배경과 섞일 수 있는 둘레의 폭(px)
LONG_ENOUGH = 1.2       # 긴 변이 짧은 변의 1.2배가 안 되면 각도를 말하지 않아요.
BITS = 6                # 색 표에서 채널마다 쓰는 비트. 4단계씩 묶어도 색 이름은 달라지지 않아요.


@register("color")
class ColorDetector(Detector):
    """이름 있는 색이나 배운 색의 덩어리를 찾아요.

    colors    None(무채색을 뺀 아홉 색), 이름 하나, 이름 목록, 또는 {이름: BGR 색이나 표본 그림}.
              영어 이름은 COLORS에 있고 "빨강" 같은 한국어도 돼요.
              white·gray·black은 거의 모든 사진의 배경이라, 이름을 적었을 때만 찾아요.
    min_area  이보다 작은 덩어리는 버려요(px²). None이면 그림 넓이의 0.05%

    결과: label은 영어 이름(배운 색은 준 이름), score는 색이 얼마나 뚜렷한지, polygon은 바깥 둘레,
    angle은 긴 쪽의 방향(반시계 0~180도, 둥글거나 네모반듯하면 None),
    data는 bgr(가운데 색)과 fill(둘레 안에서 실제로 그 색인 비율).

    어둡거나 넘치게 찍힌 사진도 되지만, 색값이 똑같아지는 것은 구별하지 못해요: 흰 것이나 밝은 것이 하나도 없는
    어두운 사진의 주황과 갈색, 명암까지 사라지게 넘친 주황과 노랑, 1.3배 넘게 밝게 찍힌 갈색과 주황.
    """

    def __init__(self, colors=None, min_area=None):
        if min_area is not None and not min_area > 0:
            raise ValueError(f"min_area는 0보다 커야 해요: {min_area}")
        self.min_area = min_area
        self._samples = None
        if isinstance(colors, dict):
            self._samples = tuple(_learn(patch, name) for name, patch in colors.items())
            self.colors = tuple(str(name) for name in colors)
        else:
            self.colors = _names(colors)
        if not self.colors:
            raise ValueError("찾을 색을 하나 이상 적어 주세요. 전부 찾으려면 colors를 비워 두세요")

    @classmethod
    def from_sample(cls, image, box, label, min_area=None) -> "ColorDetector":
        """사진의 상자 (x, y, w, h) 안에 있는 물건의 색을 배워요. 물건이 상자 가운데에 오게 해 주세요."""
        bgr = as_bgr(image)
        x, y, w, h = (float(v) for v in box)
        if not (np.isfinite([x, y, w, h]).all() and w > 0 and h > 0):
            raise ValueError(f"상자는 (x, y, 너비, 높이)이고 너비와 높이가 0보다 커야 해요: {box}")
        # 상자 가장자리에는 배경이 섞이기 쉬워서 가운데 60%만 써요.
        x0, x1 = np.clip([np.floor(x + 0.2 * w), np.ceil(x + 0.8 * w)], 0, bgr.shape[1]).astype(int)
        y0, y1 = np.clip([np.floor(y + 0.2 * h), np.ceil(y + 0.8 * h)], 0, bgr.shape[0]).astype(int)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"상자가 그림 밖에 있어요: {box}. 그림은 {bgr.shape[1]}x{bgr.shape[0]}이에요")
        return cls({label: bgr[y0:y1, x0:x1]}, min_area)

    def _detect(self, bgr):
        small, k = fit_within(bgr, WORK_SIDE)
        least = (MIN_SHARE * small.shape[0] * small.shape[1]) if self.min_area is None else self.min_area * k * k
        smooth = cv2.medianBlur(small, 5) if min(small.shape[:2]) >= 5 else small
        index = _bins(smooth)
        if self._samples is None:
            table, clarity = _name_table(_light(smooth))
            wanted = [(COLORS.index(name) + 1, name) for name in self.colors]
        else:
            table, clarity = _sample_table(self._samples)
            wanted = [(i + 1, name) for i, name in enumerate(self.colors)]
        names = np.take(table, index)
        if self._samples is None and _histogram(names)[[COLORS.index(n) + 1 for n in SHADED]].sum() >= least / 2:
            _even_out(names, smooth)
        count = _histogram(names)
        top = cv2.max(cv2.max(*(cv2.extractChannel(smooth, i) for i in (0, 1))), cv2.extractChannel(smooth, 2))
        found = []
        for i, name in wanted:
            if count[i] >= least / 2:
                found += self._blobs(cv2.inRange(names, i, i), name, least, smooth, top, index, clarity, bgr.shape)
        return found

    @staticmethod
    def _blobs(mask, name, least, smooth, top, index, clarity, shape):
        kernel = np.ones((3, 3), np.uint8)
        x, y, w, h = cv2.boundingRect(mask)
        x, y, w, h = max(x - 4, 0), max(y - 4, 0), w + 8, h + 8        # 이 색이 있는 곳만 다듬어요.
        clean = cv2.morphologyEx(cv2.morphologyEx(mask[y:y + h, x:x + w], cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel, iterations=2)
        for c in cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=(x, y))[-2]:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < least:
                continue
            part = np.s_[y:y + h, x:x + w]
            inside = cv2.drawContours(np.zeros((h, w), np.uint8), [c], -1, 255, -1, offset=(-x, -y))
            c = _trim(inside, top[part], c, (x, y))
            inside = cv2.drawContours(np.zeros((h, w), np.uint8), [c], -1, 255, -1, offset=(-x, -y))
            own = cv2.bitwise_and(inside, mask[part])
            area = cv2.countNonZero(own)
            if area < least or 2 * area < MIN_THICKNESS * cv2.arcLength(c, True):
                continue
            polygon = cv2.approxPolyDP(c, 1.0, True)
            if len(polygon) < 3:
                continue
            clear = cv2.mean(np.take(clarity, index[part]), own)[0]
            yield Detection(name, 0.5 + 0.5 * clear, to_original(polygon.reshape(-1, 2), mask.shape, shape),
                            angle=_long_side_angle(c), data={"bgr": [int(_median(smooth[part], own, i)) for i in range(3)], "fill": round(area / cv2.countNonZero(inside), 3)})


def _histogram(values, mask=None, channel=0):
    return cv2.calcHist([values], [channel], mask, [256], [0, 256]).ravel().astype(int)


def _median(values, mask, channel=0):
    """마스크 안의 중앙값. uint8이라 세어 보면 되고, 줄 세우는 것보다 훨씬 빨라요."""
    count = _histogram(values, mask, channel).cumsum()
    return np.searchsorted(count, [(count[-1] + 1) // 2, count[-1] // 2 + 1]).mean()


def _even_out(names, bgr):
    """공처럼 둥근 물건은 밝은 쪽이 노랑이나 주황, 어두운 쪽이 갈색으로 갈려요. 명암이 부드럽게 이어진 곳은 한 이름으로 바꿔요(names를 고쳐요).

    넘친(CLIPPED) 노랑은 색상을 믿을 수 없어서, 이어진 곳의 넘치지 않은 픽셀이 주황 쪽이면 따라가요.
    """
    yellow, orange, brown = (COLORS.index(n) + 1 for n in SHADED)
    count = _histogram(names)
    if not count[orange] or not (count[brown] or count[yellow]):
        return
    order = np.zeros(256, np.uint8)
    order[[orange, brown, yellow]] = 1, 2, 3
    kind = cv2.LUT(names, order)
    x, y, w, h = cv2.boundingRect(kind)
    names, bgr, kind = (a[y:y + h, x:x + w] for a in (names, bgr, kind))
    red = cv2.extractChannel(bgr, 2)        # 셋 다 빨강 채널이 가장 밝아요.
    b, g, r = cv2.split(cv2.morphologyEx(bgr, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)))
    gentle = cv2.LUT(red, np.uint8(SHADE_STEP[0] * np.arange(256) + SHADE_STEP[1]))
    smooth = cv2.bitwise_and(cv2.compare(cv2.max(cv2.max(b, g), r), gentle, cv2.CMP_LE), kind)
    n, part = cv2.connectedComponents(smooth, connectivity=4)
    at = np.nonzero(smooth)         # 그림의 일부일 때가 많아서, 여기부터는 이 픽셀만 봐요.
    part, kind, red = part[at], kind[at], red[at]
    blown = (kind == 3) & (red >= CLIPPED)
    votes = np.bincount(5 * part + kind + blown, minlength=5 * n).reshape(n, 5)      # 줄마다 이름 없음, 주황, 갈색, 노랑, 넘친 노랑
    winner = np.where(votes[:, 1] >= votes[:, 2], orange, brown).astype(np.uint8)
    change = kind < 3
    if blown.any():         # 넘친 노랑은, 이어진 곳에서 넘치지 않은 픽셀이 노랑보다 주황 쪽에 많을 때만
        sure = np.bincount(part[change & (red < CLIPPED)], minlength=n)
        change |= blown & np.take(sure > votes[:, 3], part)
    names[at] = np.where(change, winner[part], names[at])


def _trim(inside, top, contour, corner):
    """어두운 배경과 섞인 테두리도 색상은 같아서 덩어리가 부풀어요. 둘레에서 안쪽보다 절반 넘게 어두운 픽셀을 벗겨요. top은 가장 밝은 채널"""
    core = cv2.erode(inside, np.ones((2 * RIM + 1, 2 * RIM + 1), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=255)
    if not cv2.countNonZero(core):
        return contour
    keep = cv2.bitwise_or(core, cv2.bitwise_and(inside, cv2.inRange(top, int(np.ceil(_median(top, core) / 2)), 255)))
    return max(cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=corner)[-2], key=cv2.contourArea)


def _long_side_angle(contour):
    corners = cv2.boxPoints(cv2.minAreaRect(contour))
    a, b = corners[1] - corners[0], corners[2] - corners[1]
    a, b = (a, b) if np.hypot(*a) >= np.hypot(*b) else (b, a)
    if np.hypot(*a) < LONG_ENOUGH * np.hypot(*b):
        return None
    return float(np.degrees(np.arctan2(-a[1], a[0])) % 180)


def _names(colors):
    if colors is None:
        return tuple(name for name in COLORS if name not in NEUTRAL)
    if isinstance(colors, str):
        colors = [colors]
    try:
        words = [str(c).strip().lower() for c in colors]
    except TypeError:
        raise ValueError(f"colors에는 색 이름, 이름 목록, {{이름: BGR 색}} 중 하나를 주세요: {colors!r}") from None
    for w in words:
        if w not in _CANONICAL:
            raise ValueError(f"{w!r}은(는) 모르는 색이에요. 쓸 수 있는 이름: {', '.join(COLORS)}. 다른 색은 {{이름: (B, G, R)}}로 주세요")
    return tuple(dict.fromkeys(_CANONICAL[w] for w in words))


# ---------------------------------------------------------------- 색 표
# 픽셀마다 계산하지 않고 6비트씩 묶은 26만 색의 답을 미리 만들어, 큰 그림도 표 찾기 한 번으로 끝내요.
def _bins(bgr):
    """픽셀마다 표의 칸 번호"""
    whole = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA).view("<u4")[..., 0]       # 네 바이트를 수 하나로 묶으면 채널마다 옮기는 것보다 훨씬 빨라요.
    low, unit = 8 - BITS, (1 << BITS) - 1
    out = (whole >> (16 + low)) & unit
    out |= (whole >> (8 + low - BITS)) & (unit << BITS)
    out |= (whole << (2 * BITS - low)) & (unit << 2 * BITS)
    return out.view(np.int32)


@lru_cache(maxsize=1)
def _all_colors():
    """표의 칸마다 대표 색 (N, 3) float32 BGR"""
    v = np.arange(1 << BITS, dtype=np.float32) * 255 / ((1 << BITS) - 1)
    return np.stack(np.meshgrid(v, v, v, indexing="ij"), -1).reshape(-1, 3)


def _hue_saturation(bgr):
    """(색상 0~180, 채도 0~1, 밝기, 채널 차이)"""
    hsv = cv2.cvtColor(bgr.reshape(-1, 1, 3).astype(np.float32) / 255, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    return hsv[:, 0] / 2, hsv[:, 1], hsv[:, 2] * 255, hsv[:, 1] * hsv[:, 2] * 255


def _light(bgr):
    """어두운 조명이면 얼마나 밝혀서 봐야 하는지(1~3.3배). 근거가 없으면 1

    갈색 물건과 어두운 곳의 주황 물건은 색값이 같아서, 주황 계열이 아닌 것 가운데 가장 밝은 곳으로 조명을 짐작해요.
    """
    step = max(1, max(bgr.shape[:2]) // 200)
    h, s, v, _ = _hue_saturation(bgr[::step, ::step])
    warm = (h >= HUES[1][0]) & (h < HUES[2][0]) & (s >= MIN_SATURATION)
    if np.count_nonzero(~warm) < 0.02 * len(v):
        return 1.0
    top = np.percentile(v[~warm], 99)
    if top < BLACK_BELOW or top >= NORMAL_PICTURE or (warm.any() and top < LIT_SHARE * np.percentile(v[warm], 90)):
        return 1.0
    gain = min(FULL_BRIGHT / top, MAX_GAIN)
    gain = 1 + (gain - 1) * min(1.0, (NORMAL_PICTURE - top) / (NORMAL_PICTURE - DIM_PICTURE))
    return round(gain, 1)       # 표를 다시 쓸 수 있게 0.1 단위로


@lru_cache(maxsize=8)
def _name_table(gain):
    """(칸마다 이름 번호(0은 이름 없음), 뚜렷한 정도 0~1)"""
    h, s, v, chroma = _hue_saturation(_all_colors())
    bright = v * gain
    edges = np.array([e for e, _ in HUES] + [180])
    names = np.array([COLORS.index(n) + 1 for _, n in HUES], np.uint8)[np.clip(np.searchsorted(edges, h, "right") - 1, 0, len(HUES) - 1)]
    number = {n: COLORS.index(n) + 1 for n in COLORS}
    names[(names == number["yellow"]) & (v >= CLIPPED) & (h < CLIPPED_YELLOW)] = number["orange"]
    pale_red = (names == number["red"]) & (s < PINK_SATURATION[1]) & (bright >= BROWN_BELOW)
    names[pale_red] = number["pink"]
    warm = names == number["orange"]
    names[warm & (bright < BROWN_BELOW)] = number["brown"]
    least = np.where(warm, WARM_SATURATION, np.where(names == number["pink"], PINK_SATURATION[0], MIN_SATURATION))
    names[(s < least) | (chroma < MIN_CHROMA)] = 0
    # 뚜렷함: 채도가 넉넉하고, 이웃 색과의 경계(색상 눈금 4 안쪽)에서 멀수록 1
    inner = edges[1:-1]
    to_edge = np.abs(h[:, None] - inner[None]).min(1)
    clarity = np.clip((s - least) / 0.35, 0, 1) * np.clip(to_edge / 4, 0.3, 1)

    plain = (s < NEUTRAL_SATURATION) | ((chroma < MIN_CHROMA) & (v < BLACK_BELOW))
    bright = v * min(gain, NEUTRAL_MAX_GAIN)
    names[plain] = np.where(bright < BLACK_BELOW, number["black"], np.where(bright < WHITE_FROM, number["gray"], number["white"]))[plain]
    level = np.minimum(np.abs(bright - BLACK_BELOW), np.abs(bright - WHITE_FROM)) / 40
    clarity[plain] = np.clip(level, 0, 1)[plain]
    return names, clarity.astype(np.float32)


# ---------------------------------------------------------------- 배운 색
def _lab(bgr):
    return cv2.cvtColor((np.clip(bgr, 0, 255) / 255).astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)


def _learn(patch, name):
    """표본에서 (대표 색 BGR, 허용 거리)"""
    a = np.asarray(patch)
    if a.ndim == 1:
        if a.shape != (3,) or a.dtype.kind not in "iuf" or not ((a >= 0) & (a <= 255)).all():
            raise ValueError(f"{name!r}의 색은 0~255인 (B, G, R) 세 값이어야 해요: {patch}")
        return tuple(float(v) for v in a), SAMPLE_TOLERANCE[0]
    pixels = fit_within(as_bgr(patch), 200)[0].reshape(-1, 3).astype(np.float32)
    color = np.median(pixels, axis=0)
    near = np.linalg.norm(_lab(pixels) - _lab(color), axis=1) < SAMPLE_TOLERANCE[1]
    if near.any():              # 글자나 반사된 빛은 빼고 다시
        pixels = pixels[near]
        color = np.median(pixels, axis=0)
    spread = np.percentile(np.linalg.norm(_lab(pixels) - _lab(color), axis=1), 95)
    return tuple(float(v) for v in color), float(np.clip(1.3 * spread, *SAMPLE_TOLERANCE))


@lru_cache(maxsize=8)
def _sample_table(samples):
    """밝기를 배운 색에 맞춘 다음 Lab 거리를 재요. 여러 색이 맞으면 가장 가까운 것"""
    colors = _all_colors()
    top = colors.max(axis=1)
    names, clarity = np.zeros(len(colors), np.uint8), np.zeros(len(colors), np.float32)
    for i, (color, tolerance) in enumerate(samples):
        color = np.float32(color)
        gain = np.maximum(top, 1) / max(color.max(), 1)
        neutral = color.max() - color.min() < max(MIN_CHROMA, NEUTRAL_SATURATION * color.max())
        low, high = NEUTRAL_GAIN if neutral else SAMPLE_GAIN
        far = np.linalg.norm(_lab(colors / gain[:, None]) - _lab(color), axis=1) / tolerance
        fit = np.where((gain >= low) & (gain <= high), 1 - far, 0)
        if neutral and color.max() < BLACK_BELOW:       # 검정은 배율이 뜻이 없어요.
            fit = np.clip(1 - np.linalg.norm(_lab(colors) - _lab(color), axis=1) / tolerance, 0, 1)
        better = fit > clarity
        names[better], clarity[better] = i + 1, fit[better]
    return names, clarity
