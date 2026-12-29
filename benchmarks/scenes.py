"""벤치마크용 장면. 물건을 배경에 놓고, 정답(이름과 둘레)을 함께 돌려줘요.

물건은 두 부류예요.
  plain    무늬 없이 한두 가지 색뿐인 것. 윤곽과 색으로만 알아볼 수 있어요. 같은 색 다른 모양, 같은 모양 다른 색이 섞여 있어요.
  printed  글자와 그림이 찍힌 상자나 책 같은 것
모두 컴퓨터로 그린 그림이에요. 실제 사진으로 재는 것은 real_photos.py예요.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

W, H = 960, 720
SIZE = 200          # 물건의 긴 변(px), 배율 1일 때


@dataclass
class Thing:
    label: str
    image: np.ndarray       # BGR
    alpha: np.ndarray       # uint8 0~255


def _canvas():
    return np.zeros((240, 240), np.uint8)


def _poly(points):
    a = _canvas()
    cv2.fillPoly(a, [np.int32(np.asarray(points, float) + 120)], 255, cv2.LINE_AA)
    return a


def _shapes():
    star = [((95 if i % 2 == 0 else 40) * np.sin(i * np.pi / 5), -(95 if i % 2 == 0 else 40) * np.cos(i * np.pi / 5)) for i in range(10)]
    mug = _poly([(-60, -70), (40, -70), (34, 70), (-54, 70)])
    cv2.ellipse(mug, (158, 116), (34, 40), 0, -90, 90, 255, 16, cv2.LINE_AA)
    key = _poly([(-20, -10), (95, -10), (95, 28), (78, 28), (78, 10), (58, 10), (58, 24), (40, 24), (40, 10), (-20, 10)])
    cv2.circle(key, (72, 120), 42, 255, -1, cv2.LINE_AA)
    cv2.circle(key, (66, 120), 15, 0, -1, cv2.LINE_AA)
    t = np.linspace(0, 2 * np.pi, 80)
    heart = np.stack([16 * np.sin(t) ** 3, -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))], 1) * 5.6
    return {"star": _poly(star), "mug": mug, "key": key, "heart": _poly(heart),
            "wrench": _poly([(-95, -13), (30, -13), (42, -42), (95, -42), (70, -12), (70, 12), (95, 42), (42, 42), (30, 13), (-95, 13)]),
            "ell": _poly([(-70, -90), (-25, -90), (-25, 40), (70, 40), (70, 85), (-70, 85)]),
            "wedge": _poly([(-55, -85), (55, -85), (85, 85), (-85, 85)])}


def plain_things():
    s = _shapes()
    spec = [("노란 별", "star", (40, 200, 230), None), ("파란 머그", "mug", (190, 90, 30), None), ("빨간 머그", "mug", (45, 40, 195), None),
            ("빨간 하트", "heart", (45, 40, 195), None), ("회색 렌치", "wrench", (150, 146, 142), None), ("초록 ㄴ자", "ell", (70, 160, 50), None),
            ("황동 열쇠", "key", (60, 150, 190), None), ("파란 쐐기", "wedge", (190, 90, 30), (235, 235, 235))]
    out = []
    for label, shape, color, stripe in spec:
        a = s[shape]
        img = np.full((*a.shape, 3), color, np.uint8)
        if stripe:
            img[105:135] = stripe
        # 살짝 입체로 보이는 밝기 차이
        shade = np.linspace(1.08, 0.9, a.shape[1])[None, :, None]
        out.append(Thing(label, np.clip(img * shade, 0, 255).astype(np.uint8), a))
    return out


def printed_things(seed=100, n=8):
    fonts = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_COMPLEX]
    words = "ORBIT LEMON TIGER CLOUD PIXEL MANGO RIVER COMET SOLAR BERRY NOVA MAPLE".split()
    out = []
    for i in range(n):
        rng = np.random.default_rng(seed + i)
        w, h = int(rng.integers(130, 200)), 200
        base = rng.integers(40, 230, 3)
        img = np.full((h, w, 3), base, np.uint8)
        for _ in range(6):
            c = tuple(int(v) for v in rng.integers(0, 256, 3))
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            if rng.random() < 0.5:
                cv2.circle(img, (x, y), int(rng.integers(8, 34)), c, -1, cv2.LINE_AA)
            else:
                cv2.fillPoly(img, [np.int32([(x, y)] + [(x + rng.integers(-50, 50), y + rng.integers(-50, 50)) for _ in range(3)])], c, cv2.LINE_AA)
        ink = (255, 255, 255) if base.sum() < 380 else (20, 20, 20)
        cv2.putText(img, words[(i * 5 + seed) % len(words)], (8, 40), fonts[i % 4], 1.0, ink, 2, cv2.LINE_AA)
        for r in range(4):
            cv2.putText(img, words[(i + r * 3 + seed) % len(words)].lower() + str(int(rng.integers(10, 999))), (10, 120 + 20 * r), fonts[(i + r) % 4], 0.45, ink, 1, cv2.LINE_AA)
        out.append(Thing(f"상자{i + 1}", img, np.full((h, w), 255, np.uint8)))
    return out


def sibling(thing, turn=60):
    """판형은 그대로 두고 색조만 돌린 형제 제품. 등록한 물건으로 알아보면 틀린 거예요."""
    hsv = cv2.cvtColor(thing.image, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = (hsv[..., 0].astype(int) + turn) % 180
    return Thing(thing.label + " 형제", cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), thing.alpha)


# ---------------------------------------------------------------- 배경
def background(kind, seed, size=(W, H)):
    rng = np.random.default_rng(seed)
    w, h = size
    if kind == "dark":
        img = np.full((h, w, 3), (48, 44, 42), np.float32)
    elif kind == "white":
        img = np.full((h, w, 3), (225, 228, 230), np.float32)
    elif kind == "wood":
        lines = cv2.GaussianBlur(rng.normal(0, 60, (h, w)).astype(np.float32), (0, 0), sigmaX=60, sigmaY=1.2)
        img = np.full((h, w, 3), (120, 165, 200), np.float32) + lines[..., None] * np.float32([2.4, 3, 3.3])
    elif kind == "blobs":           # 알록달록한 얼룩
        img = cv2.resize(rng.integers(0, 255, (max(h // 40, 2), max(w // 40, 2), 3), np.uint8), (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    elif kind == "clutter":         # 여러 물건이 널린 책상
        img = np.full((h, w, 3), rng.integers(60, 200, 3), np.uint8)
        for _ in range(45):
            c = tuple(int(v) for v in rng.integers(0, 256, 3))
            p, s = rng.integers(0, [w, h]), int(rng.integers(20, 130))
            how = rng.integers(0, 4)
            if how == 0:
                cv2.circle(img, tuple(int(v) for v in p), s // 2, c, -1, cv2.LINE_AA)
            elif how == 1:
                cv2.fillPoly(img, [np.int32(cv2.boxPoints(((float(p[0]), float(p[1])), (s, s * rng.uniform(.3, 1.5)), float(rng.uniform(0, 90)))))], c, cv2.LINE_AA)
            elif how == 2:
                cv2.fillPoly(img, [np.int32(p + rng.integers(-s, s + 1, (int(rng.integers(3, 7)), 2)))], c, cv2.LINE_AA)
            else:
                cv2.putText(img, "".join(chr(int(v)) for v in rng.integers(65, 91, 5)), tuple(int(v) for v in p), int(rng.integers(0, 5)), s / 50, c, 2, cv2.LINE_AA)
        img = img.astype(np.float32)
    else:
        raise ValueError(kind)
    img *= np.linspace(0.93, 1.06, w, dtype=np.float32)[None, :, None]
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 놓기
def placement(thing, center, scale=1.0, angle=0.0, tilt=0.0, tilt_dir=0.0, squeeze=1.0):
    """물건 그림의 px를 장면의 px로 옮기는 3x3. tilt(도)는 카메라가 비스듬히 보는 정도예요."""
    h, w = thing.alpha.shape
    a, b = np.radians(angle), np.radians(tilt_dir)
    rot = lambda t: np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1.0]])
    P = np.eye(3)
    if tilt:
        f, t = 900.0, np.radians(tilt)      # 초점 거리 900px인 카메라로 거리 900px에서 볼 때
        P = rot(-b) @ np.array([[1, 0, 0], [0, np.cos(t), 0], [0, np.sin(t) / f, 1.0]]) @ rot(b)
    M = np.array([[1, 0, center[0]], [0, 1, center[1]], [0, 0, 1.0]]) @ P @ np.diag([scale, scale, 1]) @ rot(a) @ np.array([[1, 0, -w / 2 + .5], [0, 1, -h / 2 + .5], [0, 0, 1.0]])
    return M


def local_scale(M, at):
    """그 자리에서 1px가 몇 px가 되는지"""
    p = np.array([at, (at[0] + 1, at[1]), (at[0], at[1] + 1)], np.float64)
    q = cv2.perspectiveTransform(p[None], M)[0]
    return float(np.sqrt(abs(np.linalg.det(q[1:] - q[0]))))


def put(img, thing, M, shadow=True):
    """물건을 놓은 새 그림"""
    H_, W_ = img.shape[:2]
    scale = local_scale(M, (thing.alpha.shape[1] / 2, thing.alpha.shape[0] / 2))
    src, alpha = thing.image, thing.alpha
    if scale < 0.9:                 # 줄일 때 생기는 계단을 막아요.
        s = 0.45 * np.sqrt(max(1 / scale ** 2 - 1, 0))
        src, alpha = cv2.GaussianBlur(src, (0, 0), s), cv2.GaussianBlur(alpha, (0, 0), s)
    fg = cv2.warpPerspective(src, M, (W_, H_), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    a = cv2.warpPerspective(alpha, M, (W_, H_), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
    out = img.astype(np.float32)
    if shadow:
        d = max(2, int(5 * scale))
        soft = cv2.GaussianBlur(np.roll(a, (d, d), (0, 1)), (0, 0), 5 * scale + 1)
        out = out * (1 - 0.3 * soft)[..., None]
    out = out * (1 - a[..., None]) + fg * a[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def outline(thing, M):
    c = max(cv2.findContours((thing.alpha > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2], key=cv2.contourArea)
    return cv2.perspectiveTransform(c.astype(np.float64), M).reshape(-1, 2)


def camera(img, seed, gain=1.0, noise=3.0, blur=0.0, cast=(1, 1, 1), jpeg=None):
    """카메라로 찍은 것처럼: 밝기, 색조, 흐림, 잡음, 압축"""
    rng = np.random.default_rng(seed)
    f = cv2.GaussianBlur(img, (0, 0), 0.7 + blur).astype(np.float32) * gain * np.float32(cast)
    out = np.clip(f + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    if jpeg:
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1], cv2.IMREAD_COLOR)
    return out


# ---------------------------------------------------------------- 조건
# 배율, 기울기, 가림, 밝기 등. 적지 않은 것은 기본값이에요. 배경은 매번 여러 가지 중에서 골라요.
CONDITIONS = {
    "기본": dict(bg=("dark", "wood", "white")),
    "복잡한 배경": dict(bg=("blobs", "clutter")),
    "절반 크기": dict(scale=(0.5, 0.5)),
    "2배 크기": dict(scale=(2.0, 2.0)),
    "기울어짐 35도": dict(tilt=(35, 35)),
    "기울어짐 50도": dict(tilt=(50, 50)),
    "30% 가려짐": dict(hide=0.3),
    "절반 가려짐": dict(hide=0.5),
    "어두움 45%": dict(cam=dict(gain=0.45)),
    "밝음 150%": dict(cam=dict(gain=1.5)),
    "색조 변함": dict(cam=dict(cast=(0.8, 1.0, 1.15))),
    "흐림": dict(cam=dict(blur=2.0)),
    "잡음+압축": dict(cam=dict(noise=12, jpeg=40)),
    "모두 조금씩": dict(bg=("wood", "clutter"), scale=(0.6, 1.5), tilt=(10, 30), hide=0.15, cam=dict(gain=0.75, blur=0.6, noise=5, jpeg=70)),
}


def _hide(img, polygon, share, rng):
    """물건을 한쪽에서부터 share만큼 다른 그림으로 가려요."""
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.int32(polygon)], 1)
    ys, xs = np.nonzero(mask)
    t = rng.uniform(0, 2 * np.pi)
    n = np.array([np.cos(t), np.sin(t)])
    limit = np.quantile(xs * n[0] + ys * n[1], share)
    lo = np.array([xs.min(), ys.min()]) - 25
    hi = np.array([xs.max(), ys.max()]) + 25
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    cover = (xx * n[0] + yy * n[1] <= limit) & (xx >= lo[0]) & (xx <= hi[0]) & (yy >= lo[1]) & (yy <= hi[1])
    out = img.copy()
    out[cover] = rng.integers(30, 225, 3)
    return out


def test_scene(things, condition, seed, count=1):
    """(그림, [(이름, 둘레)])"""
    c = CONDITIONS[condition]
    rng = np.random.default_rng([seed, sum(map(ord, condition))])
    img = background(str(rng.choice(c.get("bg", ("dark", "wood", "white", "clutter")))), int(rng.integers(1 << 30)))
    truth = []
    spots = [(W * (i + 0.5) / count, H / 2) for i in range(count)]
    for i, t in enumerate(rng.choice(len(things), count, replace=False)):
        scale = rng.uniform(*c.get("scale", (0.85, 1.2)))
        room = max(H / 2 - SIZE * 0.72 * scale, 5)
        x = spots[i][0] + rng.uniform(-1, 1) * max(W / count / 2 - SIZE * 0.72 * scale, 5)
        M = placement(things[t], (x, H / 2 + rng.uniform(-room, room)), scale, rng.uniform(0, 360), rng.uniform(*c.get("tilt", (0, 8))), rng.uniform(0, 360))
        img = put(img, things[t], M)
        p = outline(things[t], M)
        if c.get("hide"):
            img = _hide(img, p, c["hide"], rng)
        truth.append((things[t].label, p))
    return camera(img, int(rng.integers(1 << 30)), **c.get("cam", {})), truth


def empty_scene(kind, seed):
    """등록한 물건이 하나도 없는 그림"""
    return camera(background(kind, 7_000_000 + seed), seed)


def sibling_scene(things, seed):
    """등록한 물건은 없고, 색만 다른 형제 제품이 하나 있는 그림"""
    rng = np.random.default_rng([seed, 7])
    t = sibling(things[int(rng.integers(len(things)))], int(rng.integers(45, 135)))
    M = placement(t, (W / 2, H / 2), rng.uniform(0.8, 1.3), rng.uniform(0, 360), rng.uniform(0, 20), rng.uniform(0, 360))
    return camera(put(background(str(rng.choice(["wood", "white", "clutter"])), seed), t, M), seed)


def learning_photo(thing, seed, kind=None, angle=None):
    """(사진, 물건을 둘러싼 상자 (x, y, w, h), 정확한 마스크, 같은 자리의 빈 배경). 상자는 사람이 그린 것처럼 조금 넉넉해요."""
    rng = np.random.default_rng([seed, 99])
    kind = kind or str(rng.choice(["dark", "wood", "white"]))
    # 색이 비슷한 배경은 사람도 피해서 찍어요.
    bg = background(kind, int(rng.integers(1 << 30)))
    M = placement(thing, (W / 2 + rng.uniform(-60, 60), H / 2 + rng.uniform(-40, 40)), rng.uniform(1.0, 1.3), rng.uniform(-15, 15) if angle is None else angle)
    img = camera(put(bg, thing, M), int(rng.integers(1 << 30)))
    alpha = cv2.warpPerspective(thing.alpha, M, (W, H))
    p = outline(thing, M)
    lo, hi = p.min(0) - rng.uniform(4, 14, 2), p.max(0) + rng.uniform(4, 14, 2)
    return img, tuple(float(v) for v in (*lo, *(hi - lo))), alpha > 127, camera(bg, int(rng.integers(1 << 30)))


def plain_kind_for(thing):
    """물건 색과 가장 다른 배경"""
    mean = thing.image[thing.alpha > 127].mean(0)
    return max(("dark", "wood", "white"), key=lambda k: np.linalg.norm(background(k, 0, (80, 60)).reshape(-1, 3).mean(0) - mean))
