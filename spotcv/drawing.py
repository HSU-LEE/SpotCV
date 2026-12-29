"""찾은 것을 그림 위에 그려요.

    cv2.imwrite("out.jpg", draw(image, detections))

한글 이름: OpenCV는 한글을 못 써요. Pillow와 한글 글꼴이 있으면 그것으로 쓰고, 없으면 이름마다 번호를 붙여
"[1] cup"처럼 번호와 이름의 영어·숫자 부분만 쓰면서 번호의 뜻을 경고로 알려 줘요. "????"로 쓰지 않아요.
"""
from __future__ import annotations

import unicodedata
import warnings
import zlib
from functools import lru_cache

import cv2
import numpy as np

from .image import as_bgr

__all__ = ["draw", "color_of"]

# 운영체제마다 흔한 한글 글꼴. Pillow가 시스템의 글꼴 폴더에서 이름으로 찾아요.
FONTS = ("malgun.ttf", "AppleSDGothicNeo.ttc", "AppleGothic.ttf", "NotoSansCJK-Regular.ttc", "NotoSansKR-Regular.ttf", "NotoSansKR-Regular.otf",
         "NotoSansCJKkr-Regular.otf", "NanumGothic.ttf", "UnDotum.ttf", "wqy-zenhei.ttc", "wqy-microhei.ttc", "unifont.otf", "unifont.ttf")
LINE_SHARE = 1 / 500        # 선 굵기 / 그림의 긴 변. 1000px에서 2px
TEXT_SHARE = 1 / 70         # 글자 높이 / 그림의 긴 변. 1280px에서 18px
MIN_TEXT = 11               # 이보다 작은 글자(px)는 읽을 수 없어요.
MAX_LETTERS = 40            # 이보다 긴 이름은 줄여요. 그림을 덮지 않아요.
HERSHEY_HEIGHT = 21         # FONT_HERSHEY_SIMPLEX 대문자의 높이(px), 배율 1일 때
FAR = 1e6                   # 이보다 먼 점은 당겨요. int32를 넘지 않아요.
# 서로 가장 잘 구별되는 색 18가지(RGB)
PALETTE = tuple((c & 255, c >> 8 & 255, c >> 16) for c in (
    0xE6194B, 0x3CB44B, 0xFFE119, 0x4363D8, 0xF58231, 0x911EB4, 0x46F0F0, 0xF032E6, 0xBCF60C, 0xFABEBE,
    0x008080, 0xE6BEFF, 0x9A6324, 0xFFFAC8, 0x800000, 0xAAFFC3, 0x808000, 0x000075))
FADED = 0.5                 # 지금 안 보이는 추적은 색을 이만큼 어둡게

_numbers: dict[str, int] = {}       # 글꼴이 없을 때 이름마다 붙인 번호
_slots: dict[str, int] = {}         # 이름마다 고른 PALETTE의 자리


def draw(image, detections, labels: bool = True, thickness: int | None = None) -> np.ndarray:
    """둘레, 한가운데, 이름과 점수, 추적 번호(#3)를 그린 새 그림. 준 그림은 그대로 둬요.

    detections: Detection이나 추적기의 Track. 지금 안 보이는 Track은 어둡고 가늘게, 점수 없이 그려요.
    색은 번호가 있으면 번호마다, 없으면 이름마다 달라요(color_of).
    thickness: 선 굵기(px). 안 주면 그림 크기에 맞춰요.
    """
    out = as_bgr(image).copy()
    H, W = out.shape[:2]
    line = max(1, round(max(H, W) * LINE_SHARE)) if thickness is None else min(max(1, int(thickness)), max(H, W))
    px = max(MIN_TEXT, round(max(H, W) * TEXT_SHARE))
    tags = []
    for item in detections:
        d = getattr(item, "detection", item)
        visible = getattr(item, "visible", True)
        color = color_of(item.label if item.id is None else item.id)
        if not visible:
            color = tuple(round(c * FADED) for c in color)
        points = np.rint(np.clip(d.polygon, -FAR, FAR)).astype(np.int32)
        if visible:         # 배경이 같은 색이어도 보이게 테를 둘러요.
            cv2.polylines(out, [points], True, _against(color), line + 2, cv2.LINE_AA)
        cv2.polylines(out, [points], True, color, line, cv2.LINE_AA)
        x, y = np.rint(np.clip(d.center, -FAR, FAR)).astype(int).tolist()
        cv2.circle(out, (x, y), line + 2, _against(color), -1, cv2.LINE_AA)
        cv2.circle(out, (x, y), line + 1, color, -1, cv2.LINE_AA)
        lo, hi = points.min(axis=0), points.max(axis=0)
        if labels and (hi >= 0).all() and (lo < (W, H)).all():
            tags.append((lo.tolist(), hi.tolist(), color, _caption(item, d, visible, px)))
    taken = np.zeros((len(tags), 4), int)       # 놓은 이름표의 (x0, y0, x1, y1)
    for i, (lo, hi, color, text) in enumerate(tags):
        tag = _tag(text, px, color)
        x, y = _place(tag.shape, lo, hi, line, W, H, taken[:i])
        taken[i] = x, y, x + tag.shape[1], y + tag.shape[0]
        _paste(out, tag, (x, y))
    return out


def color_of(key) -> tuple[int, int, int]:
    """이름(str)이나 번호(int)의 색 (B, G, R). 한 실행 안에서는 늘 같고, 18가지까지는 서로 겹치지 않아요.

    이름의 색은 글자로 정하니 다음 실행에서도 대개 같아요. 두 이름이 같은 색이 될 때만 나중에 나온 쪽이 옆의 색을 써요.
    """
    if isinstance(key, (int, np.integer)):
        return PALETTE[int(key) % len(PALETTE)]
    label = _clean(str(key))
    if label not in _slots:
        slot, used = zlib.crc32(label.encode("utf-8", "replace")) % len(PALETTE), set(_slots.values())
        if len(used) < len(PALETTE):
            while slot in used:
                slot = (slot + 1) % len(PALETTE)
        _slots[label] = slot
    return PALETTE[_slots[label]]


def _against(color):
    """그 색 위에서 잘 보이는 검정이나 흰색"""
    b, g, r = color
    return (0, 0, 0) if 0.114 * b + 0.587 * g + 0.299 * r > 128 else (255, 255, 255)


# ---------------------------------------------------------------- 이름표
def _clean(text):
    """맥에서 풀린 자모(ㄱㅏ)를 합치고, 줄바꿈처럼 그릴 수 없는 글자를 빈칸으로"""
    return "".join(c if c.isprintable() else " " for c in unicodedata.normalize("NFC", text)).strip()


def _caption(item, d, visible, px):
    label = _clean(item.label)
    if len(label) > MAX_LETTERS:
        label = label[:MAX_LETTERS - 3] + "..."
    if not label.isascii() and not _can_draw(label, px):
        label = _numbered(label)
    parts = ["" if item.id is None else f"#{item.id}", label, f"{d.score:.2f}" if visible else ""]
    return " ".join(p for p in parts if p)


def _numbered(label):
    new = label not in _numbers
    number = _numbers.setdefault(label, len(_numbers) + 1)
    if new:
        warnings.warn(f"이 이름을 쓸 글꼴이 없어 [{number}]로 그려요: {label}. Pillow(pip install pillow)와 한글 글꼴(예: 나눔고딕)을 설치하면 이름이 나와요",
                      RuntimeWarning, stacklevel=4)
    return " ".join([f"[{number}]", *"".join(c if c.isascii() else " " for c in label).split()])


@lru_cache(maxsize=16)
def _font(px):
    """이 크기의 한글 글꼴(PIL). 없으면 None"""
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for name in FONTS:
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    return None


@lru_cache(maxsize=1024)
def _can_draw(text, px):
    """글꼴에 이 글자들이 다 있는지. 없는 글자는 모두 같은 모양(빈 네모)으로 나와요."""
    font = _font(px)
    if font is None:
        return False
    missing = bytes(font.getmask("\U0010ffff"))
    return all(c.isspace() or bytes(font.getmask(c)) != missing for c in text)


@lru_cache(maxsize=256)
def _tag(text, px, color):
    """색을 채운 상자 안에 글자를 쓴 작은 그림. 글자의 이쪽저쪽이 늘 같은 색이라 어떤 배경에서도 읽혀요."""
    pad = max(2, px // 4)
    if text.isascii():
        scale, bold = px / HERSHEY_HEIGHT, max(1, round(px / 12))
        (w, h), below = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, bold)
        tag = np.full((h + below + pad, w + 2 * pad, 3), color, np.uint8)
        cv2.putText(tag, text, (pad, h + pad // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, _against(color), bold, cv2.LINE_AA)
        return tag
    from PIL import Image, ImageDraw
    font = _font(px + pad)          # 한글은 획이 많아 조금 크게
    x0, y0, x1, y1 = (int(v) for v in font.getbbox(text))
    ink = Image.new("L", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad))
    ImageDraw.Draw(ink).text((pad - x0, pad - y0), text, font=font, fill=255)
    a = np.asarray(ink, np.float32)[..., None] / 255
    return np.rint(np.float32(color) * (1 - a) + np.float32(_against(color)) * a).astype(np.uint8)


def _place(shape, lo, hi, line, W, H, taken):
    """이름표의 왼쪽 위 자리. 물건 위, 아래, 안쪽 가운데 화면 안이고 다른 이름표를 가장 덜 가리는 곳"""
    h, w = shape[:2]
    gap = line // 2 + 1
    x = max(0, min(lo[0], W - w))
    near = taken[(taken[:, 0] < x + w) & (taken[:, 2] > x)]
    wide = np.minimum(x + w, near[:, 2]) - np.maximum(x, near[:, 0])
    y = np.array([lo[1] - h - gap, hi[1] + gap + 1, lo[1] + gap + 1, lo[1] - 2 * h - gap, hi[1] + h + gap + 1])
    inside = np.maximum(0, np.minimum(y, H - h))
    hidden = np.maximum(0, np.minimum(inside[:, None] + h, near[:, 3]) - np.maximum(inside[:, None], near[:, 1])) @ wide
    return x, int(inside[np.argmin(hidden + w * np.abs(inside - y))])


def _paste(out, tag, at):
    x, y = at
    part = out[y:y + tag.shape[0], x:x + tag.shape[1]]
    part[:] = tag[:part.shape[0], :part.shape[1]]
