"""그림 보정: 색조, 밝기, 대비, 잡음, 흐림, 그림자, 안개.

    from spotcv import enhance
    better = enhance.enhance(photo)             # 알아서 필요한 것만
    page = enhance.remove_shadow(photo)         # 하나씩

모두 그림을 받아 같은 크기의 새 BGR uint8 그림을 돌려주고, 받은 그림은 고치지 않아요.
얼마나 고칠지는 그림을 재서 정해요. 이미 괜찮은 그림은 거의 그대로 둬요.
"""
from __future__ import annotations

import cv2
import numpy as np

from .image import as_bgr, fit_within

__all__ = ["enhance", "white_balance", "auto_brightness", "auto_contrast", "denoise", "sharpen", "remove_shadow", "dehaze", "gamma"]

LOOK = 480                  # 그림을 잴 때는 긴 변을 이만큼 줄여서 봐요.
NOISE_SEEN = 2.5            # 잡음(표준편차)이 이보다 작으면 눈에 띄지 않아요.
NOISE_LIMIT = 9.0           # 밝기나 대비를 올릴 때 잡음이 이보다 커지지 않게 해요.
NOISE_REMOVABLE = 20.0      # 밝힌 뒤에 잡음을 지울 거라면 이만큼까지는 커져도 돼요. 더 크면 지워도 얼룩이 남아요.
CAST_SEEN = 0.05            # 색조가 이만큼(배수의 로그)도 치우치지 않았으면 그대로 둬요.
CAST_LIMIT = 0.7            # 이보다 심한 치우침은 조명이 아니라 물건의 색으로 봐요.
GRAY = 0.035                # 채널끼리의 차이(로그)가 이보다 작으면 무채색
GRAY_ENOUGH = 0.04          # 밝은 곳 가운데 무채색이 이만큼 있으면 색조가 이미 맞은 것
PLAIN = 10.0                # 밝기의 폭이 이보다 좁으면 볼 것이 없는 민무늬
WHITE = 235.0               # 밝기를 올릴 때 가장 밝은 곳이 갈 자리
DIM = 200.0                 # 가장 밝은 곳이 이보다 어두우면 빛이 모자란 사진
BRIGHTEST_GAIN = 6.0        # 밝기는 이 배수까지만 올려요.
MIDDLE = (0.13, 0.7)        # 가운데 밝기(중앙값, 0~1)가 이 안에 있으면 괜찮은 노출
OVER = (0.35, 0.7)          # 가장 어두운 곳(아래 2%)이 이 사이면 너무 밝게 찍힌 사진. 더 밝으면 빈 종이예요.
SPAN = (95.0, 150.0)        # 밝기의 폭이 앞의 값보다 좁으면 대비를 다 올리고, 뒤의 값보다 넓으면 두어요.
WIDE = 0.4                  # 안개를 잴 때 어두운 것을 찾아보는 둘레의 크기 (긴 변의 배수)
LIGHT_SIDE = 256            # 조명은 천천히 바뀌니 종이의 밝기는 긴 변을 이만큼 줄여서 어림해요.
WORDS = 15                  # 이보다 가는 것(글자, 줄)은 덮고 종이만 봐요(px, LIGHT_SIDE에서). 긴 변의 6%쯤이에요.
TINTED = 0.2                # 채널끼리의 비율(로그)이 종이와 이만큼 다르면 그늘이 아니라 색칠이에요.
SKY_TINTED = 0.4            # 다만 창가의 그늘은 하늘빛만 받아 파래져요. 어두우면서 푸른 쪽으로만 치우친 것은 이만큼까지 그늘이에요.
DARKEST_SHADE = 0.45        # 가장 밝은 종이의 이 비율보다 어두우면 그늘보다는 사진이나 먹칠로 봐요.
SHADE_STEP = 0.75           # 그래도 바로 옆 종이의 이 비율은 되게 조금씩 어두워진 곳은 짙은 그늘이에요.
SOFT_SEEN = 1.25            # 가장자리의 흐림(시그마 px)이 이보다 작으면 또렷한 사진


# ---------------------------------------------------------------- 재기
def _noise(bgr) -> float:
    """잡음의 표준편차. 무늬가 없는 잔잔한 곳에서 재요."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) if bgr.ndim == 3 else bgr.astype(np.float32)
    h, w = gray.shape
    if min(h, w) < 16:
        return 0.0
    # 평면과 곧은 가장자리는 지우고 잡음만 남기는 필터 (Immerkaer 1996)
    rest = cv2.filter2D(gray, -1, np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]) / 6)
    small = (max(w // 12, 1), max(h // 12, 1))
    power, light = cv2.resize(rest * rest, small, interpolation=cv2.INTER_AREA), cv2.resize(gray, small, interpolation=cv2.INTER_AREA)
    seen = power[(light > 6) & (light < 249)]       # 새까맣거나 새하얀 곳은 잡음도 잘려 있어요.
    return float(np.sqrt(np.quantile(seen, 0.2)) * 1.05) if len(seen) else 0.0


def _blur(gray) -> float:
    """가장자리가 번진 정도(시그마 px). 한 번 더 흐려 보고 가장자리가 얼마나 약해지는지로 알아내요."""
    slope = lambda a: cv2.magnitude(cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=0.125), cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=0.125))
    gray = cv2.GaussianBlur(gray, (0, 0), 0.7)      # 잡음을 줄여 둬요. 아래에서 도로 빼요.
    once, twice = slope(gray), slope(cv2.GaussianBlur(gray, (0, 0), 1.5))
    peak = (once >= cv2.dilate(once, np.ones((3, 3)))) & (once > 6)
    if np.count_nonzero(peak) < 50:
        return 0.0
    strong = peak & (once >= np.quantile(once[peak], 0.7))
    ratio = np.median(once[strong] / np.maximum(twice[strong], 1e-3))
    total = 1.5 ** 2 / max(ratio ** 2 - 1, 1e-3)
    return float(np.sqrt(max(total - 0.7 ** 2, 0)))


def _apply(bgr, curves):
    """채널마다 (256,) 곡선을 적용해요."""
    table = np.clip(np.rint(np.stack(curves, axis=1)), 0, 255).astype(np.uint8)
    return cv2.LUT(bgr, table.reshape(256, 1, 3))


# ---------------------------------------------------------------- 색조
def _cast(bgr) -> np.ndarray:
    """빛의 색: B, G, R마다 평균에서 치우친 정도(로그). 확실하지 않으면 0이에요."""
    small = fit_within(bgr, LOOK)[0].astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), 1.0)
    good = (np.median(small, axis=2) < 250) & (small.min(axis=2) > 3)      # 한 채널만 넘친 것은 그래도 쓸모 있어요.
    if np.count_nonzero(good) < 100:
        return np.zeros(3)
    level = small.mean(axis=2)
    bright = good & (level >= np.quantile(level[good], 0.8))
    logs = np.log(small[bright])
    if np.mean(np.ptp(logs, axis=1) < GRAY) > GRAY_ENOUGH:
        return np.zeros(3)
    # 두 가지로 짐작해요. 1) 가장 밝은 곳은 흰 것이다.  2) 가장자리에서의 변화는 평균하면 무채색이다 (gray-edge).
    # 흰 것이 있으면 1)이 정확하지만 없으면 크게 틀려요. 그래서 1)을 쓰되, 2)도 같은 쪽을 가리키는 만큼만 믿어요.
    white = np.log(small[good & (level >= np.quantile(level[good], 0.97))].mean(axis=0))
    steps = [np.abs(np.diff(small, axis=k))[good[1:] & good[:-1] if k == 0 else good[:, 1:] & good[:, :-1]] for k in (0, 1)]
    edge = np.log((np.concatenate(steps).astype(float) ** 4).mean(axis=0) ** 0.25 + 1e-6)
    white, edge = white - white.mean(), edge - edge.mean()
    cast = white * np.clip(2 * (white @ edge) / max(white @ white, 1e-9), 0, 1)
    size = np.ptp(cast)
    return np.zeros(3) if size < CAST_SEEN or size > CAST_LIMIT else cast


def white_balance(image) -> np.ndarray:
    """누렇거나 푸른 빛을 없애서 흰 것이 희게 보이게 해요.

        photo = white_balance(photo)

    흰색이나 회색이 이미 제 색으로 보이거나, 빛의 색이 확실하지 않으면 그대로 둬요.
    한 가지 색뿐인 그림(나무판만 찍은 사진 등)은 빛의 색인지 물건의 색인지 알 수 없어요.
    """
    bgr = as_bgr(image)
    cast = _cast(bgr)
    if not cast.any():
        return bgr.copy()
    gain = np.exp(-cast)
    gain /= gain @ (0.114, 0.587, 0.299)        # 밝기는 그대로
    x = np.arange(256.0)
    return _apply(bgr, [x * g for g in gain])


# ---------------------------------------------------------------- 밝기와 대비
def gamma(image, value: float) -> np.ndarray:
    """어두운 곳을 밝게(value > 1) 또는 밝은 곳을 어둡게(value < 1) 해요. 검정과 하양은 그대로예요.

        brighter = gamma(photo, 1.8)
    """
    if not (np.isfinite(value) and value > 0):
        raise ValueError(f"gamma 값은 0보다 커야 해요: {value}")
    return _apply(as_bgr(image), [255 * (np.arange(256) / 255) ** (1 / value)] * 3)


def auto_brightness(image) -> np.ndarray:
    """너무 어둡거나 밝은 사진을 알맞은 밝기로 바꿔요. 노출이 괜찮으면 그대로 둬요.

        photo = auto_brightness(night_photo)

    어두운 사진에 잘 들어요. 너무 밝게 찍힌 사진은 하얗게 날아간 곳이 많아서 조금만 나아지거나 그대로예요.
    """
    return _brighten(as_bgr(image), NOISE_LIMIT)


def _brighten(bgr, limit):
    """잡음이 limit보다 커지지 않을 만큼만 밝혀요."""
    small = fit_within(bgr, LOOK)[0]
    top = float(np.percentile(small.max(axis=2), 99.5))
    if top - np.percentile(small.min(axis=2), 0.5) < PLAIN:
        return bgr.copy()
    # 빛이 모자란 사진은 배수로 올려야 색이 그대로예요. 경계에서 갑자기 바뀌지 않게 조금씩 올려요.
    gain = min(WHITE / top, BRIGHTEST_GAIN, max(limit / max(_noise(bgr), 0.1), 1.0))
    curve = np.arange(256.0) * (1 + max(gain - 1, 0) * np.clip((DIM - top) / 40, 0, 1))
    gray = curve[cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)] / 255
    dark, middle = np.percentile(gray, (2, 50))
    if top >= DIM and 0 < middle < MIDDLE[0]:                       # 밝은 데가 조금 있고 나머지는 어두운 사진
        curve = 255 * (curve / 255) ** max(np.log(MIDDLE[0]) / np.log(middle), 0.65)
    elif MIDDLE[1] < middle < 0.99 and OVER[0] < dark < OVER[1]:    # 어두운 데가 사라진 사진. 흰 종이에는 검은 글씨가 남아 있어요.
        curve = 255 * np.clip(curve / 255, 0, 1) ** min(np.log(MIDDLE[1]) / np.log(middle), 2.0)
    return _apply(bgr, [curve] * 3)


def auto_contrast(image) -> np.ndarray:
    """뿌옇고 밋밋한 사진의 대비를 살려요. 어두운 구석도 조금 살아나요(CLAHE).

        photo = auto_contrast(flat_photo)

    잡음이 많으면 덜 올리고, 대비가 이미 넉넉하거나 무늬가 아예 없으면 그대로 둬요.
    """
    bgr = as_bgr(image)
    small = fit_within(bgr, LOOK)[0]
    lo, hi = np.percentile(small.min(axis=2), 0.5), np.percentile(small.max(axis=2), 99.5)
    need = float(np.clip((SPAN[1] - (hi - lo)) / (SPAN[1] - SPAN[0]), 0, 1))
    if need == 0 or hi - lo < 4 * _noise(bgr) + 4:
        return bgr.copy()
    room = max(NOISE_LIMIT / max(_noise(bgr), 0.5), 1.0)        # 잡음을 이 배수까지는 키워도 돼요.
    # 1) 세 채널을 같은 직선으로 펴요. 뿌연 막이 걷히면서 색도 돌아와요.
    gain = min((WHITE - 15) / (hi - lo), room, BRIGHTEST_GAIN)
    gain = 1 + (gain - 1) * need
    middle = (lo + hi) / 2
    wide = (np.arange(256.0) - middle) * gain + middle + ((15 + WHITE) / 2 - middle) * need
    out = _apply(bgr, [wide] * 3)
    # 2) 그래도 남은 밋밋한 구석은 부분마다 살짝 올려요.
    limit = 1 + 0.6 * need * min(1.0, room / gain - 1)
    if limit <= 1.05 or min(bgr.shape[:2]) < 16:
        return out
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(limit, (4, 4)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------- 잡음과 흐림
def denoise(image, strength: float | None = None) -> np.ndarray:
    """어두운 곳에서 찍은 사진의 자글자글한 잡음을 지워요.

        photo = denoise(photo)
        photo = denoise(photo, 10)      # 잡음의 표준편차를 직접 줄 때

    strength가 없으면 재서 정하고, 잡음이 눈에 띄지 않으면 그대로 둬요. 다른 보정보다 훨씬 느려요(960x720에 1초 안팎).
    """
    bgr = as_bgr(image)
    if strength is not None and not (np.isfinite(strength) and strength >= 0):
        raise ValueError(f"strength는 0 이상이어야 해요: {strength}")
    noise = _noise(bgr) if strength is None else float(strength)
    if noise < (NOISE_SEEN if strength is None else 0.1):
        return bgr.copy()
    # 밝기의 자잘한 무늬는 눈에 띄니 덜 지우고, 색의 얼룩은 더 지워요. 다만 잡음이 심하면 비슷한 조각을 못 알아봐서
    # 약하게는 하나도 안 지워지니(시그마 20에서 0.75배면 그대로 남아요) 밝기도 세게 지워요.
    gray = float(np.interp(noise, (10, 18), (0.75, 1.1)))
    return cv2.fastNlMeansDenoisingColored(bgr, None, gray * noise, 1.2 * noise, 5, 13)


def sharpen(image, amount: float | None = None) -> np.ndarray:
    """흐린 사진을 또렷하게 해요. 가장자리에 하얀 띠가 생기지 않게 주변 밝기를 넘지 않아요.

        photo = sharpen(photo)
        photo = sharpen(photo, 1.0)     # 세기를 직접 정할 때. 0이면 그대로

    amount가 없으면 흐린 정도를 재서 정하고, 이미 또렷하면 그대로 둬요. 심하게 흐린 사진은 되살릴 수 없어요.
    """
    bgr = as_bgr(image)
    if amount is not None and not (np.isfinite(amount) and amount >= 0):
        raise ValueError(f"amount는 0 이상이어야 해요: {amount}")
    soft = _blur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32))
    if amount is None:
        amount = 1.5 * float(np.clip((soft - SOFT_SEEN) / 0.5, 0, 1)) * float(np.clip(1.5 - _noise(bgr) / 5, 0, 1))
    if amount == 0:
        return bgr.copy()
    f = bgr.astype(np.float32)
    out = f + amount * (f - cv2.GaussianBlur(f, (0, 0), float(np.clip(soft, 1.0, 3.0))))
    near = np.ones((3, 3), np.uint8)
    return np.clip(np.rint(out), cv2.erode(bgr, near), cv2.dilate(bgr, near)).astype(np.uint8)


# ---------------------------------------------------------------- 그림자와 안개
def _paper_light(bgr) -> tuple[np.ndarray, np.ndarray]:
    """(종이가 곳곳에서 얼마나 밝게 찍혔는지 float32 (H, W, 3), 가장 밝은 종이의 색 (3,)).

    종이로 보이는 곳(밝고 색이 옅은 곳)에서만 재고, 색칠이나 사진이 덮은 곳은 둘레의 종이에서 이어 와요.
    """
    small = cv2.medianBlur(fit_within(bgr, LIGHT_SIDE)[0], 3)
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((WORDS, WORDS), np.uint8), borderType=cv2.BORDER_REPLICATE)
    paper = np.maximum(cv2.medianBlur(paper, 11), 1).astype(np.float32)
    # 색칠한 곳은 적어도 한 채널이 어두워요. 그래서 가장 어두운 채널이 가장 밝은 곳이 흰 종이예요.
    least = paper.min(axis=2)
    white = np.median(paper[least >= np.quantile(least, 0.95)], axis=0)
    share = paper / white
    level = share.mean(axis=2)
    tint = np.log(share.max(axis=2) / share.min(axis=2))
    bluish = (share[..., 0] >= share[..., 1]) & (share[..., 1] >= share[..., 2]) & (level < 0.8)
    plain = tint < np.where(bluish, SKY_TINTED, TINTED)
    seen = plain & (level > DARKEST_SHADE)
    for _ in range(4):          # 짙은 그늘 쪽으로 조금씩 넓혀 가요.
        light = _spread(paper, seen, white)
        more = plain & (level > SHADE_STEP * (light / white).mean(axis=2)) & ~seen
        if not more.any():
            break
        seen |= more
    return cv2.resize(light, bgr.shape[1::-1], interpolation=cv2.INTER_LINEAR), white


def _spread(paper, seen, white):
    """seen인 곳의 색을 매끈하게 하고 나머지로 번지게 해요. 가까이에 종이가 없으면 더 멀리 봐요."""
    seen = cv2.erode(seen.astype(np.float32), np.ones((5, 5)))          # 색칠의 테두리에는 두 색이 섞여 있어요.
    known = np.dstack([paper * seen[..., None], seen])
    h, w = seen.shape
    light = np.broadcast_to(np.float32(white), paper.shape)
    for reach in (96, 48, 24, 12, 6, 3):
        k = max(reach // 6, 1)              # 넓게 흐릴 때는 줄여서 해도 같아요.
        near = cv2.resize(known, (max(w // k, 1), max(h // k, 1)), interpolation=cv2.INTER_AREA)
        near = cv2.resize(cv2.GaussianBlur(near, (0, 0), reach / k), (w, h), interpolation=cv2.INTER_LINEAR)
        weight = near[..., 3:]
        trust = np.minimum(weight / 0.3, 1)
        light = light * (1 - trust) + near[..., :3] / np.maximum(weight, 1e-6) * trust
    return light


def remove_shadow(image) -> np.ndarray:
    """종이를 찍은 사진에서 그림자와 얼룩진 조명을 없애고 종이를 고르게 밝혀요. 글자, 사진, 색칠한 면의 색은 남아요.

        page = remove_shadow(photo)

    밝은 바탕에 글씨가 있는 그림을 위한 것이에요. 종이만 남기고 자른 뒤에 쓰면 가장 좋아요.
    넓은 회색이나 아주 옅은 색(파스텔 색 칸)은 그늘과 구별되지 않아서 종이처럼 하얘질 수 있어요. 색칠한 면 위를
    지나는 그늘의 경계는 둘레의 종이로 짐작한 것이라 조금 남아요.
    """
    bgr = as_bgr(image)
    light, white = _paper_light(bgr)
    return np.clip(np.rint(bgr * (white / light)), 0, 255).astype(np.uint8)


def dehaze(image, strength: float = 0.95) -> np.ndarray:
    """안개나 연기로 뿌연 사진을 맑게 해요 (dark channel prior, He 2009).

        clear = dehaze(foggy_photo)

    strength는 0~1이고, 안개를 얼마나 걷을지예요. 맑은 사진에는 거의 아무 일도 하지 않아요.
    하늘이나 흰 벽처럼 넓고 밝은 곳은 안개와 구별되지 않아서 어두워질 수 있어요.
    """
    if not 0 <= strength <= 1:
        raise ValueError(f"strength는 0~1이어야 해요: {strength}")
    bgr = as_bgr(image)
    small = fit_within(bgr, LOOK)[0].astype(np.float32)
    side = max(3, round(max(small.shape[:2]) * 0.03) | 1)
    near = np.ones((side, side), np.uint8)
    dark = cv2.erode(small.min(axis=2), near)
    thick = dark >= np.quantile(dark, 0.99)
    air = np.maximum(small[thick].mean(axis=0), 1.0)
    share = np.minimum(cv2.erode((small / air).min(axis=2), near), 1)
    # 안개의 양은 물건 경계를 따라 바뀌게 다듬어요 (guided filter).
    guide = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) / 255
    mean = lambda a: cv2.boxFilter(a, -1, (2 * side + 1, 2 * side + 1))
    mg, ms = mean(guide), mean(share)
    slope = (mean(guide * share) - mg * ms) / (mean(guide * guide) - mg * mg + 1e-3)
    share = mean(slope) * guide + mean(ms - slope * mg)
    # 어두운 것이 하나도 없는 밝은 면은 맑아도 뿌옇게 보여요. 그래서 넓은 둘레의 가장 어두운 곳에 남은 막보다 더 걷지는 않아요.
    # 맑은 사진의 어두운 곳도 새까맣지는 않으니 0.1을 빼고 봐요.
    wide = max(3, round(max(small.shape[:2]) * WIDE) | 1)
    veil = cv2.erode(cv2.medianBlur((small / air).min(axis=2), 3), np.ones((wide, wide), np.uint8))
    share = np.clip(share, 0, np.maximum(1.15 * cv2.blur(veil, (wide, wide)) - 0.1, 0))
    clear = np.clip(1 - strength * share, 0.15, 1)
    clear = cv2.resize(clear, bgr.shape[1::-1], interpolation=cv2.INTER_LINEAR)[..., None]
    return np.clip(np.rint((bgr - air) / clear + air), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 한 번에
def enhance(image) -> np.ndarray:
    """그림을 재 보고 필요한 것만 고쳐요: 잡음, 색조, 밝기, 대비, 흐림. 좋은 사진은 거의 그대로예요.

        photo = enhance(photo)

    그림자(remove_shadow)와 안개(dehaze)는 쓸 곳이 정해져 있어서 넣지 않았어요.
    """
    out = _brighten(white_balance(image), NOISE_REMOVABLE)
    # 잡음은 밝힌 뒤에 재요. 어두울 때는 안 보이던 잡음도 밝히면 눈에 띄고, 지우는 세기도 8비트의 반올림에 덜 휘둘려요.
    for fix in (denoise, auto_contrast, sharpen):
        out = fix(out)
    return out
