"""파일 없이 바로 해 보는 예제 그림과, 내 인식기를 시험할 장면 만들기. 모두 그 자리에서 그려요.

    from spotcv import datasets
    s = datasets.load("shelf")                  # s.image, s.truth(정답 Detection 목록), s.description
    for frame, truth in datasets.video("conveyor"): ...
    s = datasets.make_scene(["mug", ("내 물건", my_photo)], background="wood")
    image, truth = datasets.augment(s.image, s.truth, seed=1)

같은 이름과 seed는 언제나 같은 그림이에요. 글자의 생김새만 OpenCV 버전에 따라 조금 달라요.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterator

import cv2
import numpy as np

from .geometry import Camera
from .image import as_bgr
from .types import Detection

__all__ = ["Sample", "names", "load", "video", "videos", "things", "backgrounds", "make_scene", "augment"]

SIZE = (960, 720)           # 기본 크기 (너비, 높이)
FINE = 3                    # 물건은 이만큼 크게 그린 뒤 줄여서 테두리를 매끈하게 해요.
GAP = 12                    # 저절로 놓을 때 물건 사이와 화면 가장자리에 두는 틈(px)
LEFT_OVER = 0.5             # 넓이가 이만큼도 화면에 남지 않으면 정답에서 빼요.
POINT_KEYS = ("start", "end", "corners")        # Detection.data에서 좌표가 들어 있는 이름

COLORS = {"red": (40, 40, 215), "orange": (20, 120, 245), "yellow": (30, 210, 235), "green": (70, 170, 60),
          "blue": (200, 95, 30), "purple": (170, 50, 140)}


@dataclass(eq=False)
class Sample:
    """예제 하나: 그림, 정답, 설명"""
    image: np.ndarray
    truth: list[Detection]
    description: str = ""

    def __repr__(self):
        h, w = self.image.shape[:2]
        return f"Sample({w}x{h}, 정답 {len(self.truth)}개, {self.description!r})"


@dataclass(eq=False)
class _Thing:
    label: str
    image: np.ndarray           # BGR
    alpha: np.ndarray           # uint8
    outline: np.ndarray         # (N, 2) 자기 그림의 px


# ---------------------------------------------------------------- 물건 그리기
class _Pen:
    """w x h px짜리 물건을 그려요. 왼쪽 위 모서리가 (0, 0)이고, 처음에는 투명해요."""

    def __init__(self, w, h, color=None, radius=0):
        self.w, self.h = w, h
        self.image = np.zeros((h * FINE, w * FINE, 3), np.uint8)
        self.alpha = np.zeros((h * FINE, w * FINE), np.uint8)
        self.square = color is not None and radius == 0
        if color is not None:
            self.rect(0, 0, w, h, color, radius)

    def _on(self, draw, color):
        draw(self.image, color)
        draw(self.alpha, 255)
        return self

    def poly(self, points, color):
        p = np.rint((np.asarray(points, float) * FINE - 0.5) * 16).astype(np.int32)
        return self._on(lambda a, c: cv2.fillPoly(a, [p], c, cv2.LINE_AA, 4), color)

    def ellipse(self, x, y, rx, ry, color, turn=0):
        t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        px, py = rx * np.cos(t), ry * np.sin(t)
        return self.poly(np.stack([x + px * c + py * s, y - px * s + py * c], 1), color)

    def circle(self, x, y, r, color):
        return self.ellipse(x, y, r, r, color)

    def rect(self, x0, y0, x1, y1, color, radius=0):
        if not radius:
            return self.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], color)
        t = np.radians(np.arange(0, 91, 10))
        corners = [(x1 - radius, y1 - radius, 0), (x0 + radius, y1 - radius, 90), (x0 + radius, y0 + radius, 180), (x1 - radius, y0 + radius, 270)]
        return self.poly([(x + radius * np.cos(a + np.radians(q)), y + radius * np.sin(a + np.radians(q))) for x, y, q in corners for a in t], color)

    def line(self, points, color, width):
        p = [np.rint((np.asarray(points, float) * FINE - 0.5) * 16).astype(np.int32)]
        return self._on(lambda a, c: cv2.polylines(a, p, False, c, max(1, round(width * FINE)), cv2.LINE_AA, 4), color)

    def text(self, words, x, y, height, color, width=None, bold=1.0, font=cv2.FONT_HERSHEY_DUPLEX, center=False):
        """(x, y)는 글자 밑줄의 왼쪽 끝(center면 가운데). width보다 길면 글자를 줄여요."""
        scale = height * FINE / 22
        room = (width or 1e9) * FINE
        thick = max(1, round(bold * height * FINE / 14))
        scale *= min(1, room / max(cv2.getTextSize(words, font, scale, thick)[0][0], 1))
        left = x * FINE - (cv2.getTextSize(words, font, scale, thick)[0][0] / 2 if center else 0)
        return self._on(lambda a, c: cv2.putText(a, words, (round(left), round(y * FINE)), font, scale, c, thick, cv2.LINE_AA), color)

    def thing(self, label, shade=0.08, hole=None) -> _Thing:
        """다 그린 것을 제 크기로 줄여요. shade: 왼쪽 위가 밝고 오른쪽 아래가 어두운 정도"""
        if hole:
            x, y, r = hole
            cv2.circle(self.alpha, (round(x * FINE), round(y * FINE)), round(r * FINE), 0, -1, cv2.LINE_AA)
        if self.square:
            outline = np.array([(0, 0), (self.w, 0), (self.w, self.h), (0, self.h)], float) - 0.5
        else:
            big = max(cv2.findContours((self.alpha > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2], key=cv2.contourArea)
            outline = (cv2.approxPolyDP(big, 0.4 * FINE, True).reshape(-1, 2) + 0.5) / FINE - 0.5
        small = lambda a: cv2.resize(a, (self.w, self.h), interpolation=cv2.INTER_AREA)
        light = np.add.outer(np.linspace(1, -1, self.h), np.linspace(1, -1, self.w)) / 2 * shade + 1
        # 투명한 곳의 검정이 테두리에 섞이지 않게, 색은 칠한 만큼으로 나눠요.
        a = small(self.alpha).astype(np.float32) / 255
        image = small((self.image * (self.alpha[..., None] / 255.0)).astype(np.float32)) / np.maximum(a, 1 / 255)[..., None]
        return _Thing(label, np.clip(image * light[..., None], 0, 255).astype(np.uint8), np.rint(a * 255).astype(np.uint8), outline)


def _mug():
    p = _Pen(190, 150).line([(130, 58), (176, 48), (182, 75), (176, 102), (130, 92)], (168, 96, 40), 15)
    p.circle(75, 75, 72, (196, 122, 58)).circle(75, 75, 64, (150, 84, 32)).circle(77, 77, 58, (38, 58, 92))
    return p.ellipse(60, 58, 24, 10, (78, 104, 142), 40).thing("mug")


def _book():
    p = _Pen(170, 230, (92, 62, 38)).rect(0, 0, 16, 230, (70, 44, 24)).rect(30, 24, 156, 206, (212, 226, 232))
    p.circle(93, 104, 40, (66, 130, 226)).poly([(40, 150), (78, 92), (104, 126), (124, 102), (150, 150)], (110, 92, 58))
    p.text("MOUNTAIN", 93, 58, 16, (60, 44, 30), 112, center=True).text("a short walk", 93, 172, 9, (60, 44, 30), 100, center=True)
    return p.text("J. RIVERS", 93, 196, 9, (66, 90, 190), 90, center=True).thing("book")


def _notebook():
    p = _Pen(180, 240, (244, 246, 247), 6)
    for y in range(48, 230, 17):
        p.line([(12, y), (170, y)], (222, 204, 186), 1)
    p.line([(30, 30), (30, 236)], (150, 150, 236), 1)
    for i, words in enumerate(("Monday", "- call Mina", "- buy apples", "- fix the bike", "- 3 pm: library")):
        p.text(words, 38, 45 + 17 * i, 10, (110, 60, 40), 128, font=cv2.FONT_HERSHEY_SCRIPT_SIMPLEX)
    for x in range(12, 175, 13):
        p.circle(x, 14, 3.6, (120, 118, 116)).line([(x, 1), (x, 14)], (70, 68, 66), 2.5)
    return p.thing("notebook", 0.05)


def _phone():
    p = _Pen(104, 208, (38, 34, 32), 16).rect(6, 8, 98, 200, (150, 96, 52), 10)
    p.circle(78, 60, 34, (190, 140, 90)).poly([(6, 150), (40, 104), (66, 138), (84, 118), (98, 136), (98, 170), (6, 170)], (112, 62, 34))
    p.text("10:24", 52, 46, 17, (250, 250, 250), center=True)
    for i, c in enumerate([*COLORS.values()][:4]):
        p.rect(12 + 21 * i, 174, 29 + 21 * i, 191, c, 5)
    return p.rect(38, 11, 66, 16, (38, 34, 32), 2).thing("phone", 0.05)


def _pencil():
    p = _Pen(240, 18).rect(28, 0, 204, 18, (40, 180, 240)).rect(28, 6, 204, 12, (60, 205, 250)).rect(204, 0, 220, 18, (170, 176, 178))
    p.rect(218, 1, 239, 17, (150, 140, 235), 5).poly([(28, 0), (28, 18), (1, 9)], (160, 200, 232)).poly([(10, 6), (10, 12), (1, 9)], (50, 48, 46))
    return p.thing("pencil", 0.02)


def _key():
    p = _Pen(170, 66).rect(52, 27, 168, 40, (70, 158, 196)).rect(132, 38, 142, 58, (70, 158, 196)).rect(150, 38, 162, 53, (70, 158, 196))
    p.circle(33, 33, 32, (70, 158, 196)).circle(33, 33, 24, (92, 184, 218)).line([(60, 33), (164, 33)], (110, 198, 228), 2)
    return p.thing("key", 0.12, hole=(24, 33, 10))


def _note():
    p = _Pen(120, 120, (110, 226, 250)).rect(0, 0, 120, 20, (92, 208, 236))
    for i, words in enumerate(("Don't", "forget", "the milk!")):
        p.text(words, 12, 50 + 26 * i, 15, (96, 60, 44), 98, font=cv2.FONT_HERSHEY_SCRIPT_SIMPLEX)
    return p.thing("note", 0.06)


def _coin():
    p = _Pen(58, 58).circle(29, 29, 28, (120, 170, 190)).circle(29, 29, 24, (150, 200, 220)).text("50", 29, 38, 19, (92, 136, 156), center=True)
    return p.thing("coin", 0.2)


def _box(label, word, base, accent, motif):
    """앞면이 인쇄된 상자. 물건마다 무늬와 글자가 달라요."""
    rng = np.random.default_rng(sum(map(ord, label)))
    dark = tuple(int(c * 0.45) for c in base)
    p = _Pen(180, 240, base).rect(0, 0, 180, 60, accent).rect(0, 60, 180, 65, (240, 244, 246))
    p.text(word, 90, 43, 26, (250, 250, 250), 158, 1.4, center=True).circle(90, 118, 44, (236, 242, 244))
    if motif == "leaf":
        for turn in (30, 90, 150):
            a = np.radians(turn)
            p.ellipse(90 + 20 * np.cos(a), 132 - 24 * np.sin(a), 22, 9, (80, 160 - turn // 3, 70), turn)
        p.line([(90, 110), (90, 154)], (50, 104, 46), 2.5)
    elif motif == "sun":
        for t in np.arange(0, 2 * np.pi, np.pi / 6):
            p.line([(90 + 24 * np.cos(t), 118 + 24 * np.sin(t)), (90 + 37 * np.cos(t), 118 + 37 * np.sin(t))], (30, 170, 245), 4)
        p.circle(90, 118, 20, (40, 200, 250))
    elif motif == "fish":
        p.ellipse(84, 118, 28, 14, (190, 120, 50)).poly([(106, 118), (126, 102), (122, 118), (126, 134)], (190, 120, 50)).circle(68, 114, 3.5, (250, 250, 250))
    else:
        for x, y, r in ((78, 124, 16), (104, 126, 15), (92, 104, 14)):
            p.circle(x, y, r, (90, 60, 190)).circle(x - 5, y - 5, 4, (190, 180, 240))
    p.text("natural & fresh", 90, 180, 10, (250, 250, 250), 150, center=True)
    for i in range(3):
        p.text(" ".join(rng.permutation(["water", "sugar", "herbs", "salt", "fruit"])[:3]), 10, 197 + 13 * i, 7, dark, 92)
    x = 112
    p.rect(108, 190, 172, 230, (248, 248, 248))
    while x < 166:
        w = int(rng.integers(1, 4))
        p.rect(x, 194, x + w, 226, (30, 30, 30))
        x += w + int(rng.integers(1, 4))
    return p.thing(label, 0.07)


def _car(color):
    dark = (70, 58, 50)
    p = _Pen(170, 84, color, 22).rect(112, 10, 134, 74, dark, 6).rect(30, 13, 46, 71, dark, 5).rect(50, 11, 108, 73, tuple(min(255, int(c * 1.12) + 8) for c in color), 6)
    for y in (12, 72):
        p.ellipse(163, y, 5, 8, (200, 240, 250)).ellipse(5, y, 3, 8, (50, 50, 210))
    return p.thing("car")


def _person(shirt, hair):
    p = _Pen(46, 70).ellipse(23, 35, 15, 34, shirt).circle(23, 35, 14, hair).ellipse(20, 30, 6, 4, tuple(min(255, c + 40) for c in hair), 40)
    return p.thing("person")


BOXES = {"tea": ("LEAF TEA", (96, 150, 60), (52, 92, 28), "leaf"), "juice": ("SUNNY", (70, 150, 236), (30, 84, 214), "sun"),
         "tuna": ("OCEAN", (176, 136, 84), (118, 66, 26), "fish"), "berry": ("BERRY", (150, 110, 200), (96, 40, 140), "berry")}
THINGS = {"mug": _mug, "book": _book, "notebook": _notebook, "phone": _phone, "pencil": _pencil, "key": _key, "note": _note, "coin": _coin}
THINGS.update({name: lambda name=name: _box(name, *BOXES[name]) for name in BOXES})


@lru_cache(maxsize=None)
def _drawn(name) -> _Thing:
    return THINGS[name]()


def things() -> list[str]:
    """make_scene에 이름으로 줄 수 있는 물건

        datasets.things()       # ["berry", "book", "coin", ...]
    """
    return sorted(THINGS)


# ---------------------------------------------------------------- 배경
def _wood(rng, w, h):
    def streaks(length, thick):     # 길이 방향은 띄엄띄엄 뽑아 늘려요. 그래도 똑같이 보이고 훨씬 빨라요.
        few = rng.normal(0, 1, (h, w // length + 4)).astype(np.float32)
        few = cv2.GaussianBlur(few, (0, 0), sigmaX=1.0, sigmaY=thick) * np.sqrt(4 * np.pi * thick)
        return cv2.resize(few, (few.shape[1] * length, h), interpolation=cv2.INTER_CUBIC)[:, length:length + w]
    grain = streaks(70, 1.1) * 5 + streaks(120, 6) * 5
    plank = (np.arange(h) + int(rng.integers(0, 60))) // 180
    grain += rng.uniform(-9, 9, int(plank[-1]) + 1)[plank][:, None]
    image = np.float32([112, 158, 196]) + grain[..., None] * np.float32([0.85, 1, 1.05])
    seams = np.flatnonzero(np.diff(plank))
    image[seams] *= 0.72
    image[seams + 1] *= 0.88
    return image


def _speckle(color, amount):
    def draw(rng, w, h):
        return np.float32(color) + cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.8)[..., None] * amount
    return draw


def _blobs(rng, w, h):
    coarse = rng.integers(20, 235, (max(h // 60, 2), max(w // 60, 2), 3)).astype(np.uint8)
    return cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)


BACKGROUNDS = {"wood": _wood, "white": _speckle((232, 234, 235), 1), "dark": _speckle((58, 52, 50), 4),
               "felt": _speckle((92, 118, 66), 9), "gray": _speckle((176, 178, 180), 3), "blobs": _blobs}


def backgrounds() -> list[str]:
    """make_scene에 줄 수 있는 배경 이름

        datasets.backgrounds()      # ["blobs", "dark", ...]
    """
    return sorted(BACKGROUNDS)


def _background(kind, seed, size=SIZE):
    if kind not in BACKGROUNDS:
        raise ValueError(f"{kind!r} 배경이 없어요. 쓸 수 있는 것: {', '.join(backgrounds())}")
    return np.clip(BACKGROUNDS[kind](np.random.default_rng([seed, 7]), *size), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 놓기
def _placement(thing, x, y, scale=1.0, angle=0.0):
    """물건 px를 장면 px로 옮기는 3x3. 물건 그림의 한가운데가 (x, y)에 와요."""
    h, w = thing.alpha.shape
    c, s = scale * np.cos(np.radians(angle)), scale * np.sin(np.radians(angle))
    cx, cy = (w - 1) / 2, (h - 1) / 2
    return np.array([[c, s, x - c * cx - s * cy], [-s, c, y + s * cx - c * cy], [0, 0, 1.0]])


def _to_quad(thing, quad):
    return cv2.getPerspectiveTransform(np.float32(thing.outline), np.float32(quad)).astype(float)


def _move(points, M):
    return cv2.perspectiveTransform(np.asarray(points, float).reshape(-1, 1, 2), M).reshape(-1, 2)


def _put(image, thing, M, shadow=5.0):
    """image 위에 물건을 그려요(image를 고쳐요). 물건이 닿는 곳만 계산해서 빨라요."""
    H, W = image.shape[:2]
    h, w = thing.alpha.shape
    reach = 4 * shadow + 4
    around = _move([(0, 0), (w, 0), (w, h), (0, h)], M)
    x0, y0 = np.clip(np.floor(around.min(0) - reach), 0, (W, H)).astype(int)
    x1, y1 = np.clip(np.ceil(around.max(0) + reach), 0, (W, H)).astype(int)
    if x0 >= x1 or y0 >= y1:
        return
    size = int(x1 - x0), int(y1 - y0)
    M = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ M
    a = thing.alpha.astype(np.float32) / 255
    color = thing.image.astype(np.float32)
    scale = np.sqrt(cv2.contourArea(np.float32(around)) / (w * h))
    if scale < 0.9:             # 줄일 때 생기는 계단을 막아요.
        s = 0.45 * np.sqrt(1 / scale ** 2 - 1)
        a, color = cv2.GaussianBlur(a, (0, 0), s), cv2.GaussianBlur(color, (0, 0), s)
    # 투명한 테두리를 한 줄 둘러서 물건 가장자리도 매끈하게 해요.
    a = cv2.copyMakeBorder(a, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    M = M @ np.array([[1, 0, -1], [0, 1, -1], [0, 0, 1.0]])
    color = cv2.copyMakeBorder(color, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    a = cv2.warpPerspective(a, M, size)[..., None]
    color = cv2.warpPerspective(color, M, size, borderMode=cv2.BORDER_REPLICATE)
    spot = image[y0:y1, x0:x1].astype(np.float32)
    if shadow:
        d = max(1, round(shadow * 0.8))
        soft = cv2.GaussianBlur(cv2.warpAffine(a[..., 0], np.float32([[1, 0, d], [0, 1, d]]), size), (0, 0), shadow)
        spot *= 1 - 0.38 * soft[..., None]
    image[y0:y1, x0:x1] = np.clip(spot * (1 - a) + color * a + 0.5, 0, 255).astype(np.uint8)


def _shot(image, seed=0):
    """카메라로 찍은 느낌: 아주 약한 잡음과 가장자리가 살짝 어두워지는 것"""
    h, w = image.shape[:2]
    dim = 1 - 0.05 * np.add.outer(np.linspace(-1, 1, h) ** 2, np.linspace(-1, 1, w) ** 2)[..., None]
    noise = np.random.default_rng([seed, 11]).normal(0, 1.2, image.shape)
    return np.clip(image * dim + noise + 0.5, 0, 255).astype(np.uint8)


def _as_thing(item) -> _Thing:
    if isinstance(item, str):
        if item not in THINGS:
            raise ValueError(f"{item!r} 물건이 없어요. 쓸 수 있는 것: {', '.join(things())}. 내 그림은 (이름, 그림)으로 주세요")
        return _drawn(item)
    try:
        label, image = item
    except (TypeError, ValueError):
        raise ValueError("물건은 이름이나 (이름, 그림)으로 주세요") from None
    alpha = image[..., 3] if isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 4 else None
    bgr = as_bgr(image if alpha is None else image[..., :3])
    h, w = bgr.shape[:2]
    if alpha is None:
        return _Thing(str(label), bgr, np.full((h, w), 255, np.uint8), np.array([(0, 0), (w, 0), (w, h), (0, h)], float) - 0.5)
    alpha = as_bgr(alpha)[..., 0]
    found = cv2.findContours((alpha > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    if not found or len(max(found, key=cv2.contourArea)) < 3:
        raise ValueError(f"{label!r} 그림이 온통 투명해요")
    return _Thing(str(label), bgr, alpha, max(found, key=cv2.contourArea).reshape(-1, 2).astype(float))


def _find_spots(all_things, size, seed):
    """겹치지 않는 자리. 큰 것부터 아무 데나 던져 보고, 안 되면 처음부터 다시 해요."""
    rng = np.random.default_rng([seed, 3])
    order = sorted(range(len(all_things)), key=lambda i: -all_things[i].alpha.size)
    for _ in range(20):
        spots, boxes = {}, []
        for i in order:
            for _ in range(60):
                scale, angle = rng.uniform(0.85, 1.1), rng.uniform(0, 360)
                p = _move(all_things[i].outline, _placement(all_things[i], 0, 0, scale, angle))
                room = np.array(size) - 1 - np.ptp(p, axis=0) - 2 * GAP
                if (room < 0).any():
                    continue
                lo = GAP + rng.uniform(0, 1, 2) * room
                hi = lo + np.ptp(p, axis=0)
                if all((lo > b + GAP).any() or (hi < a - GAP).any() for a, b in boxes):
                    boxes.append((lo, hi))
                    spots[i] = (*(lo - p.min(0)), scale, angle)
                    break
            else:
                break
        else:
            return [spots[i] for i in range(len(all_things))]
    raise ValueError(f"물건 {len(all_things)}개를 겹치지 않게 놓을 자리가 모자라요. size를 키우거나 spots로 자리를 정해 주세요")


def make_scene(things, spots=None, background="wood", size=SIZE, seed=0) -> Sample:
    """물건들을 배경에 놓은 그림과 정답을 만들어요. 정답의 angle은 물건을 반시계 방향으로 돌린 각도예요.

        s = make_scene(["mug", "key", ("내 물건", photo)], seed=3)
        s = make_scene([("내 물건", photo)], spots=[(400, 300, 0.8, 45)])

    things      things()의 이름, 또는 (이름, 그림). 그림이 BGRA면 투명한 곳은 비쳐요.
    spots       물건마다 (x, y[, 배율[, 각도]]). 없으면 겹치지 않게 아무 데나 놓아요.
    background  backgrounds()의 이름, 또는 배경으로 쓸 그림(그때 size는 안 써요)
    """
    items = [_as_thing(t) for t in things]
    if isinstance(background, str) and background in BACKGROUNDS:
        w, h = (int(v) for v in size)
        if min(w, h) < 1:
            raise ValueError("size는 (너비, 높이)이고 1 이상이어야 해요")
        image = _background(background, seed, (w, h))
    elif isinstance(background, str):
        raise ValueError(f"{background!r} 배경이 없어요. 쓸 수 있는 것: {', '.join(backgrounds())}")
    else:
        image = as_bgr(background).copy()
    if spots is None:
        spots = _find_spots(items, image.shape[1::-1], seed)
    elif len(spots) != len(items):
        raise ValueError(f"spots는 물건마다 하나씩 필요해요. 물건 {len(items)}개, spots {len(spots)}개예요")
    truth = []
    for thing, spot in zip(items, spots):
        if not 2 <= len(spot) <= 4 or not np.isfinite(spot).all() or (len(spot) > 2 and spot[2] <= 0):
            raise ValueError(f"spots의 하나는 (x, y[, 배율[, 각도]])이고 배율은 0보다 커야 해요: {spot}")
        x, y, scale, angle = (*spot, *(1.0, 0.0)[len(spot) - 2:])
        M = _placement(thing, x, y, scale, angle)
        _put(image, thing, M)
        truth.append(Detection(thing.label, 1, _move(thing.outline, M), "object", angle % 360))
    return Sample(_shot(image, seed), truth)


# ---------------------------------------------------------------- 예제
def _desk():
    spots = [(150, 175, 1, 8), (370, 190, 1, -12), (590, 160, 1.05, 200), (800, 215, 1, -20), (610, 385, 1.05, 24), (185, 480, 1.1, 35), (385, 545, 1, 10), (820, 420, 1, 0), (735, 570, 1, 155)]
    s = make_scene(["notebook", "book", "mug", "phone", "pencil", "note", "tea", "coin", "key"], spots)
    return s.image, s.truth, "나무 책상 위의 여러 물건. 정답의 이름은 datasets.things()에 있는 것이에요."


def _shapes():
    turn = lambda n, r, start=90: [(90 + r * np.cos(np.radians(start + 360 * i / n)), 90 - r * np.sin(np.radians(start + 360 * i / n))) for i in range(n)]
    star = [p for pair in zip(turn(5, 86), turn(5, 36, 126)) for p in pair]
    spec = [("circle", "red", lambda p, c: p.circle(90, 90, 70, c)), ("triangle", "blue", lambda p, c: p.poly(turn(3, 84), c)),
            ("square", "green", lambda p, c: p.rect(28, 28, 152, 152, c)), ("rectangle", "orange", lambda p, c: p.rect(8, 45, 172, 135, c)),
            ("pentagon", "purple", lambda p, c: p.poly(turn(5, 78), c)), ("hexagon", "yellow", lambda p, c: p.poly(turn(6, 80), c)),
            ("star", "red", lambda p, c: p.poly(star, c)), ("ellipse", "blue", lambda p, c: p.ellipse(90, 90, 84, 48, c)),
            ("triangle", "orange", lambda p, c: p.poly([(20, 30), (165, 140), (20, 150)], c))]
    image, truth = _background("white", 1), []
    for i, (label, color, draw) in enumerate(spec):
        thing = draw(_Pen(180, 180), COLORS[color]).thing(label, 0.03)
        angle = (0, 10, 25, -15, 40, 8, -12, 30, 5)[i]
        M = _placement(thing, 180 + 300 * (i % 3), 135 + 225 * (i // 3), 1.0, angle)
        _put(image, thing, M, shadow=2.5)
        truth.append(Detection(label, 1, _move(thing.outline, M), "shape", data={"color": color}))
    return _shot(image), truth, "흰 종이 위의 색종이 도형 9개. data['color']는 색 이름이에요."


def _colors():
    rng = np.random.default_rng(4)
    image, truth = _background("gray", 2), []
    order = [*COLORS] * 2
    for i, at in enumerate(rng.permutation(12)):
        color, r = COLORS[order[i]], int(rng.integers(44, 66))
        p = _Pen(140, 140).circle(70, 70, r, color)
        # 가장자리로 갈수록 어두워지는 공. 색상(hue)은 그대로예요.
        yy, xx = np.mgrid[0:140 * FINE, 0:140 * FINE] / FINE - 70
        ball = np.sqrt(np.clip(1 - ((xx + r * 0.25) ** 2 + (yy + r * 0.25) ** 2) / (1.75 * r * r), 0, 1))
        p.image = np.clip(p.image * (0.72 + 0.32 * ball)[..., None], 0, 255).astype(np.uint8)
        p.ellipse(70 - r * 0.38, 70 - r * 0.42, r * 0.17, r * 0.1, tuple(int(150 + 0.4 * c) for c in color), 40)
        thing = p.thing(order[i], 0)
        M = _placement(thing, 135 + 230 * (at % 4) + rng.uniform(-22, 22), 130 + 230 * (at // 4) + rng.uniform(-22, 22))
        _put(image, thing, M, shadow=7)
        truth.append(Detection(order[i], 1, _move(thing.outline, M), "color"))
    return _shot(image), truth, "회색 천 위의 색깔 공 12개, 여섯 가지 색이 두 개씩."


def _codes():
    image, truth = _background("wood", 3), []
    spec = [("https://example.com/spotcv", (225, 235), 1.0, 12), ("LOT 2026-0412", (590, 190), 0.8, -28), ("SPOTCV", (800, 480), 1.0, 90), ("shelf B / row 3", (400, 530), 0.85, 0)]
    for text, at, scale, angle in spec:
        code = cv2.QRCodeEncoder.create().encode(text)
        dark = np.argwhere(code < 128)
        code = code[dark[0][0]:dark[-1][0] + 1, dark[:, 1].min():dark[:, 1].max() + 1]
        n = len(code)
        cell = 176 / n
        p = _Pen(240, 270, (246, 247, 248), 10)
        p.image[27 * FINE:27 * FINE + 186 * FINE, 27 * FINE:27 * FINE + 186 * FINE] = 247
        big = cv2.resize(code, (176 * FINE, 176 * FINE), interpolation=cv2.INTER_NEAREST)
        p.image[32 * FINE:208 * FINE, 32 * FINE:208 * FINE] = np.where(big < 128, 28, 247)[..., None]
        p.text(text, 120, 244, 11, (60, 56, 54), 200, center=True)
        thing = p.thing("qr", 0.03)
        M = _placement(thing, *at, scale, angle)
        _put(image, thing, M)
        edge = np.array([(32, 32), (32 + cell * n, 32), (32 + cell * n, 32 + cell * n), (32, 32 + cell * n)]) - 0.5
        truth.append(Detection("qr", 1, _move(edge, M), "code", angle % 360, {"text": text}))
    return _shot(image), truth, "QR 코드가 찍힌 이름표 4장. data['text']가 담긴 글이에요."


def _marker(number, side=150, margin=34):
    book = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    p = _Pen(side + 2 * margin, side + 2 * margin, (246, 247, 248))
    p.image[margin * FINE:(margin + side) * FINE, margin * FINE:(margin + side) * FINE] = np.clip(cv2.aruco.generateImageMarker(book, number, side * FINE), 25, 247)[..., None]
    return p.thing(str(number), 0.03), np.array([(margin, margin), (margin + side, margin), (margin + side, margin + side), (margin, margin + side)]) - 0.5


def _markers():
    image, truth = _background("felt", 4), []
    for number, at, scale, angle in ((0, (170, 170), 1.0, 0), (7, (500, 190), 0.8, 35), (12, (790, 180), 1.1, -20), (23, (250, 510), 1.15, 100), (31, (560, 520), 0.6, 200), (42, (790, 520), 0.9, 62)):
        thing, edge = _marker(number)
        M = _placement(thing, *at, scale, angle)
        _put(image, thing, M)
        truth.append(Detection(str(number), 1, _move(edge, M), "marker", angle % 360, {"id": number, "dictionary": "4x4_50"}))
    return _shot(image), truth, "ArUco 마커(4x4_50) 6개. data['id']가 번호예요."


def _document():
    rng = np.random.default_rng(9)
    p = _Pen(500, 707, (243, 246, 247))            # A4의 비율
    p.text("Annual Garden Report", 250, 62, 24, (60, 44, 34), 420, 1.2, center=True).line([(50, 80), (450, 80)], (150, 96, 40), 2)
    words = "the light of spring rain on small green leaves and quiet roots under warm soil near old stone walls".split()
    y = 108
    while y < 670:
        if 330 < y < 520:           # 막대 그림
            for i, v in enumerate((60, 95, 78, 130, 112, 150)):
                p.rect(80 + 60 * i, 510 - v, 118 + 60 * i, 510, [*COLORS.values()][i])
            p.line([(64, 345), (64, 511), (440, 511)], (70, 66, 64), 1.5)
            y = 545
        row = " ".join(rng.permutation(words))[:58].rsplit(" ", 1)[0]
        p.text(row, 50, y, 9, (72, 66, 62), 410, 0.8)
        y += 22
    thing = p.thing("document", 0.03)
    # 책상 앞에 앉아 비스듬히 내려다본 모습. 진짜 카메라의 투영이라 scan()이 비율까지 맞힐 수 있어요.
    page = np.c_[thing.outline - thing.outline.mean(axis=0), np.zeros(4)]
    M = _to_quad(thing, Camera.from_fov(SIZE, 55).project(page, rvec=(-0.55, 0.1, 0.1), tvec=(28, -58, 965)))
    image = _background("dark", 5)
    _put(image, thing, M, shadow=9)
    return _shot(image), [Detection("document", 1, _move(thing.outline, M), "document")], "어두운 책상 위에 비스듬히 놓인 A4 종이 한 장. 정답은 왼쪽 위부터 시계 방향 네 꼭짓점이에요."


def _chessboard():
    cols, rows, cell = 9, 6, 50
    p = _Pen(cell * (cols + 3), cell * (rows + 3), (246, 247, 248))
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                p.rect(cell * (c + 1), cell * (r + 1), cell * (c + 2), cell * (r + 2), (34, 32, 32))
    thing = p.thing("chessboard", 0.04)
    image = _background("gray", 6)
    M = _to_quad(thing, [(180, 110), (826, 60), (880, 590), (96, 640)])
    _put(image, thing, M, shadow=8)
    inner = np.array([(cell * (c + 2), cell * (r + 2)) for r in range(rows) for c in range(cols)]) - 0.5
    corners = np.round(_move(inner, M), 3).tolist()
    data = {"pattern": [cols, rows], "corners": corners}
    return _shot(image), [Detection("chessboard", 1, _move(thing.outline, M), "chessboard", data=data)], "카메라 보정용 체스판. data['corners']는 안쪽 꼭짓점 9x6개의 자리예요."


def _product():
    s = make_scene(["tea"], [(480, 360, 2.0, 0)], "white")
    return s.image, s.truth, "흰 배경에 놓인 차 상자 하나. 이 그림으로 등록하고 'shelf'에서 찾아 보세요."


def _shelf():
    image = _background("wood", 8)
    image[:] = (image * np.float32([0.62, 0.6, 0.62])).astype(np.uint8)
    for y in (352, 700):            # 선반 널
        image[y:y + 20] = np.clip(_background("wood", y)[y:y + 20] * 1.1, 0, 255)
        image[y - 26:y] = (image[y - 26:y] * np.linspace(1, 0.7, 26)[:, None, None]).astype(np.uint8)
    rows = [("tuna", 100, 1, 1.05, 0), ("tea", 300, 1, 1.15, 0), ("juice", 500, 1, 1.0, 0), ("berry", 680, 1, 0.9, 4), ("tea", 850, 1, 0.8, -6),
            ("tea", 145, 2, 1.0, 90), ("berry", 370, 2, 1.1, 0), ("tuna", 560, 2, 0.85, 0), ("tea", 728, 2, 1.0, 14), ("juice", 906, 2, 0.55, 0)]
    truth = []
    for name, x, row, scale, angle in rows:
        thing = _drawn(name)
        M = _placement(thing, x, 0, scale, angle)
        M = np.array([[1, 0, 0], [0, 1, 348 * row + 2 - _move(thing.outline, M)[:, 1].max()], [0, 0, 1.0]]) @ M      # 바닥을 선반에 붙여요.
        _put(image, thing, M, shadow=6)
        if name == "tea":
            truth.append(Detection(name, 1, _move(thing.outline, M), "object", angle % 360))
    return _shot(image), truth, "선반에 놓인 상자들. 정답은 'product'의 차 상자 4개뿐이고, 나머지는 헷갈리기 쉬운 다른 상자예요."


SAMPLES = {"desk": _desk, "shapes": _shapes, "colors": _colors, "codes": _codes, "markers": _markers, "document": _document,
           "chessboard": _chessboard, "product": _product, "shelf": _shelf}


def names() -> list[str]:
    """load()에 줄 수 있는 예제 이름

        for name in datasets.names(): print(name, datasets.load(name).description)
    """
    return list(SAMPLES)


def load(name: str) -> Sample:
    """예제 그림 하나와 정답을 그려요. 크기는 960x720이에요.

        s = datasets.load("shapes")
        found = spotcv.detect(s.image, "shape")
    """
    if name not in SAMPLES:
        raise ValueError(f"{name!r} 예제가 없어요. 쓸 수 있는 것: {', '.join(names())}")
    return Sample(*SAMPLES[name]())


# ---------------------------------------------------------------- 움직이는 예제
def _moving(back, movers, frames, slide=0):
    """movers: (물건, 처음 x, 처음 y, 프레임마다 dx, dy, 각도)"""
    h, w = back.shape[:2]
    for t in range(frames):
        image = np.roll(back, slide * t, axis=1) if slide else back.copy()
        truth = []
        for number, (thing, x, y, dx, dy, angle) in enumerate(movers, 1):
            M = _placement(thing, x + dx * t, y + dy * t, 1.0, angle)
            _put(image, thing, M, shadow=4)
            p = _move(thing.outline, M)
            if _inside(p, w, h) > LEFT_OVER:
                truth.append(Detection(thing.label, 1, p, "object", angle % 360, id=number))
        noise = np.random.default_rng([t, 13]).integers(-2, 3, image.shape, dtype=np.int16)
        yield np.clip(image + noise, 0, 255).astype(np.uint8), truth


def _crossing(frames):
    w, h = SIZE
    back = _speckle((112, 110, 108), 6)(np.random.default_rng(1), w, h)
    back[:150] = back[570:] = _speckle((178, 184, 188), 5)(np.random.default_rng(2), w, 150)
    back[146:150] = back[570:574] = (140, 144, 146)
    for x in range(0, w, 90):
        back[356:364, x:x + 50] = (225, 228, 230)
    back[150:570, 380:580] = (112, 110, 108)
    for y in range(165, 560, 44):
        back[y:y + 24, 390:570] = (228, 230, 232)
    back = np.clip(back, 0, 255).astype(np.uint8)
    cars = [(_car(COLORS["red"]), -80, 460, 7, 0, 0), (_car(COLORS["blue"]), 1080, 250, -6, 0, 180), (_car((225, 226, 228)), -520, 460, 7, 0, 0), (_car(COLORS["yellow"]), 1560, 250, -6, 0, 180)]
    people = [(_person((60, 60, 200), (40, 46, 60)), 430, 60, 0, 3.2, 270), (_person((190, 150, 60), (50, 90, 140)), 520, 690, 0, -2.8, 90),
              (_person((70, 160, 90), (30, 30, 34)), 470, -120, 0, 3.6, 270), (_person((200, 120, 170), (90, 120, 160)), 60, 655, 2.4, 0, 0)]
    return _moving(back, people + cars, frames)


def _conveyor(frames):
    w, h = SIZE
    back = _speckle((150, 146, 142), 4)(np.random.default_rng(3), w, h)
    back[130:590] = _speckle((66, 62, 60), 4)(np.random.default_rng(4), w, 460)
    for x in range(0, w, 60):
        back[130:590, x:x + 3] *= 0.7
    back[118:130] = back[590:602] = (96, 170, 205)
    back = np.clip(back, 0, 255).astype(np.uint8)
    kinds = ["tea", "juice", "tuna", "tea", "berry", "juice", "tea", "tuna"]
    movers = [(_drawn(k), 700 - 290 * i, (300, 420)[i % 2], 6, 0, (0, 20, 90, -35, 170, 60, 10, 250)[i]) for i, k in enumerate(kinds)]
    return _moving(back, movers, frames, slide=6)


VIDEOS = {"crossing": _crossing, "conveyor": _conveyor}


def videos() -> list[str]:
    """video()에 줄 수 있는 이름

        datasets.videos()       # ["crossing", "conveyor"]
    """
    return list(VIDEOS)


def video(name: str, frames: int = 200) -> Iterator[tuple[np.ndarray, list[Detection]]]:
    """움직이는 예제. (그림, 정답)을 한 장씩 줘요. 정답의 id는 같은 물건이면 끝까지 같아요.

        for frame, truth in datasets.video("crossing"):
            tracks = tracker.update(detector.detect(frame))

    crossing은 차와 사람이 지나가는 건널목(위에서 본 모습), conveyor는 상자가 실려 가는 컨베이어예요.
    절반 넘게 화면 밖에 있는 물건은 정답에 없어요. 서로 가려도 정답에는 남아요.
    """
    if name not in VIDEOS:
        raise ValueError(f"{name!r} 동영상이 없어요. 쓸 수 있는 것: {', '.join(videos())}")
    yield from VIDEOS[name](int(frames))


# ---------------------------------------------------------------- 바꿔 보기
def _inside(polygon, w, h) -> float:
    """둘레의 넓이 가운데 화면 안에 있는 몫, 0~1"""
    x0, y0 = polygon.min(0)
    x1, y1 = polygon.max(0)
    if x0 >= -0.5 and y0 >= -0.5 and x1 <= w - 0.5 and y1 <= h - 0.5:
        return 1.0
    # 넓이만 재면 되니 큰 물건은 줄여서 그려 봐요.
    k = min(1.0, 200 / max(x1 - x0, y1 - y0, 1e-6))
    shape = int(np.ceil((y1 - y0) * k)) + 1, int(np.ceil((x1 - x0) * k)) + 1
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.rint((polygon - (x0, y0)) * k).astype(np.int32)], 1)
    ys, xs = np.nonzero(mask)
    xs, ys = xs / k + x0, ys / k + y0
    return float(np.mean((xs >= -0.5) & (ys >= -0.5) & (xs <= w - 0.5) & (ys <= h - 0.5)))


def _moved(d, M) -> Detection:
    data = {k: np.round(_move(v, M), 3).reshape(np.shape(v)).tolist() if k in POINT_KEYS else v for k, v in d.data.items()}
    if "length" in data and {"start", "end"} <= set(data):
        data["length"] = round(float(np.hypot(*np.subtract(data["end"], data["start"]))), 3)
    angle = d.angle
    if angle is not None:           # 한가운데서 그 방향으로 1px 간 점이 어디로 가는지 봐요.
        c, a = np.array(d.center), np.radians(angle)
        p, q = _move([c, c + (np.cos(a), -np.sin(a))], M)
        angle = float(np.degrees(np.arctan2(p[1] - q[1], q[0] - p[0])) % 360)
    return Detection(d.label, d.score, _move(d.polygon, M), d.kind, angle, data, d.id)


def augment(image, detections=(), seed=0, rotation=20.0, scale=(0.8, 1.2), perspective=0.12, light=0.3, blur=1.2, noise=8.0, jpeg=60):
    """그림을 무작위로 바꾸고, 정답도 똑같이 옮겨요. (새 그림, 새 정답)을 돌려줘요.

        for seed in range(100):
            picture, truth = augment(s.image, s.truth, seed)

    모두 가장 많이 바꿀 때의 값이고, 0이면 그것은 바꾸지 않아요.
    rotation(도), scale(배율의 범위), perspective(네 꼭짓점이 움직이는 정도, 그림 크기의 배수, 0.4까지),
    light(밝기와 색조의 배수), blur(시그마 px), noise(표준편차), jpeg(가장 낮은 품질 1~100, None이면 압축 안 함).
    절반 넘게 화면 밖으로 나간 정답은 빼요. data의 좌표는 start, end, corners만 옮겨요.
    """
    bgr = as_bgr(image)
    lo, hi = (float(v) for v in scale)
    if not 0 < lo <= hi:
        raise ValueError("scale은 (작은 배율, 큰 배율)이고 0보다 커야 해요")
    if min(rotation, perspective, light, blur, noise) < 0 or perspective > 0.4 or light >= 1:
        raise ValueError("rotation, blur, noise는 0 이상, perspective는 0~0.4, light는 0 이상 1 미만이어야 해요")
    if jpeg is not None and not 1 <= jpeg <= 100:
        raise ValueError("jpeg는 1~100이거나 None이어야 해요")
    rng = np.random.default_rng(seed)
    h, w = bgr.shape[:2]
    a, k = np.radians(rng.uniform(-rotation, rotation)), rng.uniform(lo, hi)
    c, s = k * np.cos(a), k * np.sin(a)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    M = np.array([[c, s, cx - c * cx - s * cy], [-s, c, cy + s * cx - c * cy], [0, 0, 1.0]])
    corners = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
    pushed = corners + rng.uniform(-perspective, perspective, (4, 2)).astype(np.float32) * (w, h)
    if perspective:
        M = M @ cv2.getPerspectiveTransform(corners, np.float32(pushed))
    out = bgr
    if not np.allclose(M, np.eye(3)):
        edge = np.concatenate([bgr[0], bgr[-1], bgr[:, 0], bgr[:, -1]])
        if k < 0.9:
            out = cv2.GaussianBlur(out, (0, 0), 0.45 * np.sqrt(1 / k ** 2 - 1))
        # 빈 곳을 비친 그림으로 채우면 정답에 없는 물건이 생겨서, 가장자리 색 하나로 채워요.
        out = cv2.warpPerspective(out, M, (w, h), borderValue=tuple(float(v) for v in np.median(edge, axis=0)))
    # 난수는 늘 같은 순서로 뽑아요. 한 가지를 꺼도 나머지는 그대로예요.
    gain = (1 + rng.uniform(-light, light)) * (1 + rng.uniform(-light, light, 3) / 4)
    soft, grain, quality = rng.uniform(0, blur), rng.uniform(0, noise), rng.uniform(0, 1)
    if soft > 0.2:                  # 이보다 약한 흐림은 티가 나지 않아요.
        out = cv2.GaussianBlur(out, (0, 0), soft)
    if light or noise:
        out = np.clip(np.rint(out * gain + rng.normal(0, 1, out.shape) * grain), 0, 255).astype(np.uint8)
    if jpeg is not None:
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, round(100 - quality * (100 - jpeg))])[1], cv2.IMREAD_COLOR)
    moved = [_moved(d, M) for d in detections]
    return (out.copy() if out is bgr else out), [d for d in moved if _inside(d.polygon, w, h) > LEFT_OVER]
