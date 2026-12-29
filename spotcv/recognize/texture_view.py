"""무늬 엔진이 등록 사진마다 미리 구해 두는 것: 여러 방향으로 눕혀 본 특징점과, 확인할 때 견줄 작은 그림.

사진 한 장에 0.1초쯤 걸려서, 같은 사진은 한 번만 구해요. 폴더에 저장할 때 특징점도 함께 적어 두면 불러온 뒤 첫 답이 빨라져요.
적어 둔 것은 사진의 내용으로 찾아 쓰므로, 사진이 바뀌었거나 다른 버전이 적은 것이면 저절로 새로 구해요.
"""
from __future__ import annotations

import hashlib
import os
import weakref
from pathlib import Path

import cv2
import numpy as np

from .base import View

VIEW_SIDE = 400, 400        # 등록 사진의 긴 변. 이보다 잔 무늬는 찾는 그림에서 거의 안 보여요.
ENLARGE = 1.5               # 키우는 것은 이만큼까지만. 더 키워도 새 무늬 없이 잡음만 늘어요.
SIFT_SHIFT = 0.25           # OpenCV의 SIFT는 자리를 이만큼(px) 오른쪽 아래로 치우치게 알려 줘요.
CONTRAST = 0.015            # SIFT 기본값(0.04)보다 낮춰요. 밝기가 40%로 떨어져도 같은 점이 남아야 해요.
TILTS = ((1.0, 1), (2.0, 5))    # (눕혀서 줄어드는 배수, 방향 수). 정면과 60도. SIFT가 45도까지는 스스로 견뎌서 그 사이는 없어도 돼요.
UPRIGHT = 2                 # 눕히지 않은 모습에는 특징점의 몫을 이만큼 더 줘요.
MOST_POINTS = 2400          # 사진 한 장에서 구해 두는 특징점 수. 등록한 사진이 많으면 그중 뚜렷한 것부터 덜어 써요.
PLACE = 0.04                # 물건 크기의 이 비율보다 가까운 특징점은 같은 곳으로 봐요.
THUMB = 128                 # 확인할 때 쓰는 그림의 긴 변
SAME = 0.6                  # 창 하나의 상관이 이보다 높으면 같은 무늬로 봐요.
OTHER = 0.2                 # 창의 상관이 이보다 낮으면 분명히 다른 무늬예요.
TEXTURE_VAR = 3 * 5.0 ** 2  # 창 안의 밝기 흔들림이 채널마다 5단계는 되어야 무늬예요.
NOISE_VAR = 3 * 2.0 ** 2    # 찾는 그림의 이보다 약한 흔들림은 잡음으로 보고 상관을 낮춰요.
RIM = 4                     # 작은 그림에서 테두리 이만큼은 특징점에 배경이 섞여요 (px).
MIN_TEXTURE = 0.15          # 물건 넓이에서 무늬가 이만큼은 되어야 확인할 수 있어요.

# 글자나 그림이 많은 사진은 특징점도 많고 줄여 봐도 밝기가 뚜렷이 흔들려요. 실제 사진 90장에서 무늬 없는 물건은 둘 중 하나가 모자랐어요.
PRINTED_POINTS, PRINTED_SHARE, PRINTED_VAR = 1200, 0.5, 3 * 12.0 ** 2

FILE = "texture.npz"        # 특징점을 적어 두는 파일
RULE = f"1 cv{cv2.__version__} {VIEW_SIDE} {ENLARGE} {CONTRAST} {TILTS} {UPRIGHT} {MOST_POINTS}"     # 구하는 방법. 달라지면 적어 둔 것을 쓰지 않아요.
ARRAYS = "points", "frames", "desc"


def frame(points, sizes, angles):
    """특징점의 자리·크기·방향을 (N, 2, 3) 변환으로. 특징점 안의 좌표를 그림 px로 옮겨요."""
    c, s = np.cos(np.radians(angles)) * sizes, np.sin(np.radians(angles)) * sizes
    return np.stack([np.stack([c, -s, points[:, 0]], 1), np.stack([s, c, points[:, 1]], 1)], 1)


def apply(H, p):
    q = p @ H[:, :2].T + H[:, 2]
    return q[:, :2] / q[:, 2:]


def sift(gray, limit=0, mask=None):
    """(자리, 크기, 방향, 설명값, 뚜렷한 정도). 설명값은 0~255의 정수예요."""
    keys, desc = cv2.SIFT_create(nfeatures=limit, contrastThreshold=CONTRAST).detectAndCompute(gray, mask)
    if not keys:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros((0, 128), np.uint8), np.zeros(0)
    return np.array([k.pt for k in keys]) - SIFT_SHIFT, np.array([k.size for k in keys]), np.array([k.angle for k in keys]), desc.astype(np.uint8), np.array([k.response for k in keys])


def root(desc):
    """RootSIFT: 길이가 1인 float32. 점곱이 클수록 닮은 거예요."""
    desc = desc.astype(np.float32)
    return np.sqrt(desc / np.maximum(desc.sum(1, keepdims=True), 1e-6))


def resize(image, sides):
    """긴 변이 sides = (최소, 최대) 안에 들게 키우거나 줄여요."""
    h, w = image.shape[:2]
    k = float(np.clip(1.0, min(sides[0] / max(h, w), ENLARGE), sides[1] / max(h, w)))
    if k == 1:
        return image
    return cv2.resize(image, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)


def _tilted(gray, mask):
    """등록 사진을 여러 방향으로 눕힌 그림. (그림, 마스크, 원래 px를 눕힌 px로 옮기는 2x3)"""
    h, w = gray.shape
    for tilt, turns in TILTS:
        for i in range(turns):
            a = np.pi * i / turns
            R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float) @ R.T
            lo = corners.min(0)
            size = np.ceil(corners.max(0) - lo).astype(int) + 1
            A = np.column_stack([R, -lo])
            if tilt == 1:
                yield gray, mask, A
                continue
            turned = cv2.warpAffine(gray, A, tuple(int(v) for v in size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            turned = cv2.GaussianBlur(turned, (0, 0), sigmaX=0.01, sigmaY=0.8 * np.sqrt(tilt ** 2 - 1))      # 줄일 때 생기는 계단을 막아요.
            A = np.diag([1, 1 / tilt]) @ A
            size = int(size[0]), int(np.ceil(size[1] / tilt))
            squash = np.array([[1, 0, 0], [0, 1 / tilt, 0]])
            yield (cv2.warpAffine(turned, squash, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                   cv2.warpAffine(mask, A, size, flags=cv2.INTER_NEAREST), A)


def scaling(shape, new):
    """크기가 shape인 그림의 px를 new로 늘리거나 줄인 그림의 px로. 픽셀 한가운데가 (0, 0)이에요."""
    kx, ky = new[1] / shape[1], new[0] / shape[0]
    return np.array([[kx, 0, (kx - 1) / 2], [0, ky, (ky - 1) / 2], [0, 0, 1]])


class Learned:
    """등록 사진 하나에서 미리 구해 둔 것"""

    def __init__(self, view: View, found=None):
        """found: 예전에 구해 둔 (points, frames, desc)"""
        image = resize(view.image, VIEW_SIDE)
        self.shrink = scaling(view.image.shape, image.shape)
        h, w = image.shape[:2]
        mask = cv2.resize(view.mask.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
        x, y, bw, bh = cv2.boundingRect(mask)
        self.middle, self.size = np.array([x + (bw - 1) / 2, y + (bh - 1) / 2]), float(max(bw, bh, 1))
        self.corners = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], float)
        self.points, self.frames, self.desc = self._features(image, mask) if found is None else found
        self.places = self._places()
        grow = np.linalg.det(self.frames[:, :, :2]) if len(self.points) else np.ones(1)
        self.finest = float(np.percentile(np.abs(grow) ** -0.5, 5))         # 등록 사진에서 알아볼 수 있는 가장 작은 특징점의 크기 (px)
        self._thumbnail(image, mask, (x, y, bw, bh))

    def _features(self, image, mask):
        """특징점의 (자리, 그림 px를 특징점 안의 좌표로 옮기는 2x3, 설명값). 앞에서부터 몇 개를 떼어도 눕힌 모습마다 뚜렷한 것부터 고르게 들어 있어요."""
        # 테두리의 특징점은 절반이 배경이라 빼요.
        rim = 2 * max(1, round(self.size * 0.01)) + 1
        inside = cv2.erode(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), np.ones((rim, rim), np.uint8))[1:-1, 1:-1]
        points, frames, descs, turns = [], [], [], []
        for sim, sim_mask, A in _tilted(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), inside):
            share = 1 if points else UPRIGHT
            p, size, angle, d, strength = sift(sim, share * MOST_POINTS // (sum(n for _, n in TILTS) - 1 + UPRIGHT), np.ascontiguousarray(sim_mask))
            back = np.linalg.inv(A[:, :2])
            points.append((p - A[:, 2]) @ back.T)
            F = np.linalg.inv(np.concatenate([frame(p, size, angle), np.tile([[[0, 0, 1.0]]], (len(p), 1, 1))], 1))
            frames.append((F @ np.vstack([A, [0, 0, 1]]))[:, :2])
            descs.append(d)
            turns.append(np.argsort(np.argsort(-strength, kind="stable")) / share)
        order = np.argsort(np.concatenate(turns), kind="stable")
        return tuple(np.concatenate(v)[order].astype(t) for v, t in ((points, np.float32), (frames, np.float32), (descs, np.uint8)))

    def _places(self):
        """같은 곳에 있는 특징점끼리 같은 번호"""
        out, near = np.full(len(self.points), -1), (self.size * PLACE) ** 2
        n = 0
        for i in range(len(self.points)):
            if out[i] < 0:
                d = self.points - self.points[i]
                out[(out < 0) & ((d * d).sum(1) < near)] = n
                n += 1
        return out

    def _thumbnail(self, image, mask, box):
        x, y, w, h = box
        k = THUMB / self.size
        self.thumb_shape = max(8, round(h * k)), max(8, round(w * k))
        th, tw = self.thumb_shape
        # 작은 그림의 px -> 등록 사진의 px
        self.from_thumb = np.array([[w / tw, 0, x + (w / tw - 1) / 2], [0, h / th, y + (h / th - 1) / 2], [0, 0, 1]])
        self.m = cv2.erode((_shrink(mask, self.from_thumb, self.thumb_shape) > 127).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        self.soft = np.maximum(_window(self.m), 1e-3)
        self.thumb, self.var = self._normal(_shrink(image, self.from_thumb, self.thumb_shape))
        self.weight = self.m * (self.var > TEXTURE_VAR)
        self.core = cv2.erode(cv2.copyMakeBorder(self.m, 1, 1, 1, 1, cv2.BORDER_CONSTANT), np.ones((2 * RIM + 1,) * 2, np.uint8))[1:-1, 1:-1] > 0

    def _normal(self, thumb):
        """창마다 채널별 평균을 뺀 값들. 밝기와 색조가 바뀌어도 거의 그대로예요."""
        t = cv2.GaussianBlur(thumb, (0, 0), 1.0).astype(np.float32)
        mean = _window(t * self.m[..., None]) / self.soft[..., None]
        var = (_window(t * t * self.m[..., None]) / self.soft[..., None] - mean * mean).sum(2)
        return (t, mean), np.maximum(var, 0)

    @property
    def printed(self) -> bool:
        """무늬 엔진만으로 충분할 만큼 글자나 그림이 많은지"""
        return len(self.points) >= PRINTED_POINTS and float(self.m[self.var > PRINTED_VAR].sum()) >= PRINTED_SHARE * float(self.m.sum())

    def compare(self, image, H):
        """((무늬 있는 곳 가운데 닮은 넓이의 비율, 닮은 곳의 평균 상관, 분명히 다른 넓이의 비율, 닮은 곳의 색 차이), 작은 그림에서 닮은 곳)"""
        M = H @ self.from_thumb
        (t, mean), var = self._normal(_shrink(image, M, self.thumb_shape))
        a, amean = self.thumb
        cov = (_window(a * t * self.m[..., None]) / self.soft[..., None] - amean * mean).sum(2)
        ncc = cov / np.sqrt(np.maximum(var * self.var, 1.0) + NOISE_VAR * self.var)
        total, alike = float(self.weight.sum()), (ncc > SAME) & (self.m > 0)
        if total < MIN_TEXTURE * self.m.sum():
            return (0.0, 0.0, 1.0, 0.0), alike
        same = self.weight * alike
        tints = [c / np.maximum(c.sum(2, keepdims=True), 1.0) for c in (amean, mean)]
        parts = same * ncc, self.weight * (ncc < OTHER), same * np.abs(tints[0] - tints[1]).sum(2)
        close, other, tint = (float(v.sum()) for v in parts)
        area = max(float(same.sum()), 1.0)
        return (float(same.sum()) / total, close / area, other / total, tint / area), alike


def _window(a):
    return cv2.GaussianBlur(a, (0, 0), 5.0, borderType=cv2.BORDER_CONSTANT)


def _shrink(image, M, shape):
    """M: 작은 그림의 px -> image의 px. 많이 줄일 때는 먼저 흐려서 계단을 막아요."""
    th, tw = shape
    corners = apply(M, np.array([[0, 0], [tw, 0], [tw, th], [0, th]], float))
    step = np.sqrt(abs(cv2.contourArea(corners.astype(np.float32))) / (tw * th))
    if step > 1.5:              # 물건 둘레만 오려서 흐려요.
        h, w = image.shape[:2]
        lo = np.clip(np.floor(corners.min(0)) - 8, 0, [w - 1, h - 1]).astype(int)
        hi = np.clip(np.ceil(corners.max(0)) + 9, lo + 1, [w, h]).astype(int)
        image = cv2.GaussianBlur(image[lo[1]:hi[1], lo[0]:hi[0]], (0, 0), 0.45 * step)
        M = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.0]]) @ M
    return cv2.warpPerspective(image, M, (tw, th), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- 한 번만 구하기
_known: "weakref.WeakKeyDictionary[View, Learned]" = weakref.WeakKeyDictionary()     # 사진을 지우면 함께 사라져요.


def learned(view: View) -> Learned:
    """같은 View는 한 번만 구해요."""
    out = _known.get(view)
    if out is None:
        out = _known[view] = Learned(view)
    return out


def save(folder, views: list[View]) -> None:
    """사진마다의 특징점을 folder/texture.npz에 적어요. 없어도 되는 것이라 못 적어도 조용히 넘어가요."""
    arrays = {f"{_key(v)}_{name}": getattr(learned(v), name) for v in views for name in ARRAYS}
    path = Path(folder) / FILE
    tmp = path.with_suffix(".tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez(f, rule=np.array(RULE), **arrays)
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)


def load(folder, views: list[View]) -> None:
    """적어 둔 특징점이 있으면 가져와요. 없거나 깨졌거나 사진이 바뀌었으면 그 사진은 처음 쓸 때 새로 구해요."""
    try:
        with np.load(Path(folder) / FILE, allow_pickle=False) as data:
            if str(data["rule"]) != RULE:
                return
            for v in views:
                if f"{_key(v)}_{ARRAYS[0]}" in data:
                    _known[v] = Learned(v, _checked(*(data[f"{_key(v)}_{name}"] for name in ARRAYS)))
    except Exception:       # 없어도 되는 파일이에요. 깨진 곳에 따라 zipfile과 numpy가 내는 오류가 열 가지도 넘어서 가리지 않아요.
        pass


def _checked(points, frames, desc):
    n = len(points)
    if (points.shape, frames.shape, desc.shape, desc.dtype) != ((n, 2), (n, 2, 3), (n, 128), np.uint8):
        raise ValueError("모양이 달라요")
    return points, frames, desc


def _key(view):
    """사진의 내용에서 나온 이름"""
    out = hashlib.blake2b(np.array(view.image.shape).tobytes(), digest_size=16)
    out.update(np.ascontiguousarray(view.image).tobytes())
    out.update(np.packbits(view.mask).tobytes())
    return out.hexdigest()
