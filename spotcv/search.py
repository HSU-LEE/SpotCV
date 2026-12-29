"""비슷한 그림, 중복 그림, 같은 물건이나 장소가 찍힌 그림 찾기.

    index = ImageIndex()
    index.add_folder("사진첩")
    for hit in index.query("찾을 사진.jpg"):
        if hit.same: print(hit.key, hit.score, hit.how)

두 가지로 견줘요.
  copy   그림 전체의 배치와 색. 크기·압축·밝기가 바뀌었거나, 90도씩 돌렸거나, 가장자리를 조금 자른 같은 그림
  scene  그림 속 무늬(SIFT 특징점). 일부만 오렸거나 다른 쪽에서 찍은 같은 물건·장면. 평면 변환이 맞는지까지 확인해요.
무늬가 없는 물건을 다른 자리에 놓고 찍은 것은 알아보지 못해요. 그럴 때는 spotcv.recognize를 쓰세요.
"""
from __future__ import annotations

import hashlib
import io
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .errors import ImageError, StoreError
from .image import as_bgr, fit_within, read_file, replace_file

__all__ = ["Hit", "phash", "similarity", "ImageIndex"]

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SSIM_SIDE = 256             # similarity()가 견주는 크기(px)

# ---- 그림 전체(copy)
THUMB = 32                  # 보관하는 작은 그림의 한 변(px)
LOW = 8                     # 견줄 때 쓰는 낮은 주파수의 수(가로, 세로)
FLAT = 1.5                  # 작은 그림의 Lab 표준편차가 이만큼 안 되면 민무늬. 민무늬는 이 두 배까지만 민무늬와 견줘요.
COPY = 0.80                 # 배치의 상관이 이만큼이면 0.5점. 관계없는 그림은 대개 0.5 아래예요.
CAST = 10.0                 # 전체 색조가 이만큼(Lab) 바뀐 것은 조명 탓으로 봐줘요.
COLOR = 14.0                # 봐주고도 남은 색 차이가 이만큼이면 상관을 0.8배로 깎아요.
FLAT_COLOR = 6.0            # 민무늬끼리는 색 차이가 이만큼이면 0.5점

# ---- 무늬(scene)
SIDE = 512                  # 특징점을 찾는 크기(px)
KEEP = 300                  # 그림마다 보관하는 특징점 수(하나에 48바이트)
VOTERS, ASKERS = 100, 150   # 후보를 고를 때 쓰는 수(보관한 그림, 찾는 그림). 많으면 느려지고, 적으면 작은 조각을 놓쳐요.
GRID = 6                    # 특징점이 한곳에 몰리지 않게 나누는 칸 수
NEAR, RATIO = 75, 0.85      # 같은 점으로 볼 최대 비트 차이(256 가운데), 그다음으로 가까운 것과의 비
REPEATS = 6                 # 같은 물건이 한 그림에 이만큼 여러 개 있어도 알아봐요. 점마다 이만큼까지 짝을 여럿 두어요.
TURN, GROW = 25.0, 1.6      # 한 물건의 특징점들은 돌아간 각도(도)와 커진 배율이 이 안에서 같아요. 비스듬히 봐도 대개 그래요.
DRIFT, SLACK = 0.25, 8.0    # 짝 하나로 짐작한 자리에서 벗어나도 되는 거리: 떨어진 거리의 이 비율 + 이만큼(px)
SEEDS = 3                   # 가장 많은 짝이 따르는 것부터 이만큼의 짐작을 변환으로 확인해요.
CANDIDATES = 12             # 변환까지 확인하는 그림 수
RANSAC_PX = 5.0             # 변환이 맞다고 볼 오차(px, SIDE 크기에서)
INLIERS = 12                # 자리까지 맞는 점이 이만큼이면 0.5점. 사진끼리 우연히 맞는 것은 6개까지, 글자만 다른 같은 모양의 상자는 23개까지 봤어요.
PART, WHOLE = 0.35, 0.6     # 그 물건이 있는 자리의 점이 WHOLE만큼 맞으면 온전히 믿어요. 모양만 닮은 다른 상자는 0.44까지 맞아요.
COVER, SKEW = 0.6, 0.02     # 두 그림의 범위가 이만큼(IoU) 겹치고, 비뚤어짐이 대각선의 이만큼 안이면 같은 사진을 조금 자른 것
RICH, SUPPORT = 80, 0.2     # 두 그림 다 특징점이 이만큼 있는데 무늬 점수가 이보다 낮으면, 배치만 닮은 다른 그림(글자만 다른 문서)이에요.
DOUBT = 0.4                 # 그런 그림의 점수 상한
VERSION = 2                 # 저장한 자료의 모양. 1에는 특징점의 크기와 방향이 없어요.
LINKS = 8                   # duplicates()에서 그림마다 무늬까지 확인하는 이웃 수. 문서처럼 배치가 닮은 것이 많을 때 시간을 막아요.


def _signs():
    """SIFT(128)를 256비트로 줄이는 고정된 행렬. 보관한 자료가 언제나 읽히도록 난수를 쓰지 않아요."""
    H = np.ones((1, 1), np.float32)
    while len(H) < 128:
        H = np.block([[H, H], [H, -H]])
    flips = np.unpackbits(np.frombuffer(hashlib.sha256(b"spotcv").digest(), np.uint8)).reshape(2, 128) * 2.0 - 1
    return np.concatenate([H * flips[0], H * flips[1]]).T.astype(np.float32)


_SIGNS = _signs()


@dataclass(frozen=True)
class Hit:
    """찾은 그림 하나"""
    key: str        # add()에 준 이름
    score: float    # 0~1. 0.5 이상이면 같다고 봐요. 확률은 아니에요.
    how: str        # "copy"(그림 전체가 비슷함) 또는 "scene"(같은 물건·장면이 들어 있음)

    @property
    def same(self) -> bool:
        """같은 그림, 물건, 장면이라고 볼 만한지"""
        return self.score >= 0.5


@dataclass
class _Entry:
    thumb: np.ndarray       # (THUMB, THUMB, 3) BGR uint8
    size: np.ndarray        # (너비, 높이). 특징점을 찾은 크기
    points: np.ndarray      # (N, 4) float32. x, y, 무늬의 크기(px), 방향(도). 앞쪽일수록 뚜렷한 점
    bits: np.ndarray        # (N, 32) uint8


# ---------------------------------------------------------------- 함수
def phash(image) -> int:
    """그림의 64비트 지문. 크기·압축·밝기가 바뀌어도 거의 같아요. 민무늬는 0이에요.

    different_bits = bin(phash(a) ^ phash(b)).count("1")     # 10 이하면 대개 같은 그림
    """
    gray = cv2.cvtColor(_thumb(as_bgr(image)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    v, u = np.mgrid[:THUMB, :THUMB]
    order = np.lexsort((u.ravel(), (u + v).ravel()))[1:65]          # 평균 밝기를 뺀 낮은 주파수 64개
    small = 1e-3 * THUMB                                            # 계산 오차를 무늬로 보지 않아요.
    return int("".join("1" if c > small else "0" for c in cv2.dct(gray).ravel()[order]), 2)


def similarity(a, b) -> float:
    """같은 자리끼리 견준 구조 유사도(SSIM), 0~1. 1이면 똑같아요. 크기가 다르면 작은 쪽에 맞춰요.

    similarity("원본.png", "압축.jpg")      # 0.93
    """
    a, b = as_bgr(a), as_bgr(b)
    w, h = min(a.shape[1], b.shape[1]), min(a.shape[0], b.shape[0])
    k = min(1.0, SSIM_SIDE / max(w, h))
    size = max(1, round(w * k)), max(1, round(h * k))
    a, b = (cv2.resize(i, size, interpolation=cv2.INTER_AREA).astype(np.float32) for i in (a, b))
    blur = lambda i: cv2.GaussianBlur(i, (11, 11), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, both = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2                   # SSIM 논문의 값
    s = (2 * ma * mb + c1) * (2 * both + c2) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return float(np.clip(s.mean(), 0, 1))


def _thumb(bgr):
    return cv2.resize(bgr, (THUMB, THUMB), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- 그림 전체
def _layout(thumbs):
    """작은 그림들 (N, T, T, 3)의 (배치 (N, LOW²), 4x4칸의 Lab 색 (N, 16, 3), 무늬의 세기 (N,))"""
    n = len(thumbs)
    lab = cv2.cvtColor(thumbs.reshape(n * THUMB, THUMB, 3).astype(np.float32) / 255, cv2.COLOR_BGR2LAB).reshape(n, THUMB, THUMB, 3)
    x = (np.arange(THUMB) + 0.5) * np.pi / THUMB
    basis = np.cos(np.arange(LOW)[:, None] * x).astype(np.float32)
    waves = np.einsum("ui,nij,vj->nuv", basis, lab[..., 0], basis, optimize=True)
    u = np.arange(LOW)
    waves *= np.sqrt(u[:, None] ** 2 + u ** 2)                      # 자연 그림은 낮은 주파수가 훨씬 세서, 고르게 맞춰요.
    waves = waves.reshape(n, -1)
    waves /= np.maximum(np.linalg.norm(waves, axis=1, keepdims=True), 1e-6)
    colors = lab.reshape(n, 4, THUMB // 4, 4, THUMB // 4, 3).mean(axis=(2, 4)).reshape(n, 16, 3)
    return waves, colors, lab.std(axis=(1, 2)).max(axis=1)


def _turns(thumb, mirror):
    """90도씩 돌린 네 장. mirror면 뒤집은 네 장도"""
    out = [np.rot90(t, k) for t in ([thumb, thumb[:, ::-1]] if mirror else [thumb]) for k in range(4)]
    return np.stack(out)


def _copy_scores(one, many):
    """_layout() 결과 둘을 견준 (A, B) 점수"""
    (wa, ca, sa), (wb, cb, sb) = one, many
    out = np.empty((len(wa), len(wb)))
    for i in range(len(wa)):
        shift = cb[..., 1:] - ca[i, :, 1:]
        cast = shift.mean(axis=1, keepdims=True)
        size = np.linalg.norm(cast, axis=2, keepdims=True)
        rest = np.linalg.norm(shift - cast * np.minimum(1, CAST / np.maximum(size, 1e-6)), axis=2)
        color = np.sqrt((rest ** 2).mean(axis=1))
        c = np.clip(wb @ wa[i], 0, 1) * 0.8 ** ((color / COLOR) ** 2)
        structured = np.where(c < COPY, 0.5 * (c / COPY) ** 2, 0.5 + 0.5 * (c - COPY) / (1 - COPY))
        plain = 0.5 ** (np.linalg.norm(cb - ca[i], axis=2).max(axis=1) / FLAT_COLOR)
        weak, strong = np.minimum(sb, sa[i]), np.maximum(sb, sa[i])
        out[i] = np.where(weak >= FLAT, structured, np.where(strong < 2 * FLAT, plain, 0.0))
    return out


# ---------------------------------------------------------------- 무늬
def _describe(bgr) -> _Entry:
    small, _ = fit_within(bgr, SIDE)
    h, w = small.shape[:2]
    found, d = cv2.SIFT_create().detectAndCompute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None)
    if not found:
        return _Entry(_thumb(bgr), np.float32([w, h]), np.empty((0, 4), np.float32), np.empty((0, 32), np.uint8))
    p = np.float32([k.pt for k in found])
    strength = np.float32([k.response for k in found])
    # 칸마다 가장 뚜렷한 점, 다음으로 뚜렷한 점... 차례로 골라서 그림 전체에 고르게 퍼뜨려요.
    cell = (np.clip(p / (w, h), 0, 0.999) * GRID).astype(int) @ (1, GRID)
    by_cell = np.lexsort((p[:, 0], p[:, 1], -strength, cell))
    sorted_cell = cell[by_cell]
    rank = np.empty(len(p), int)
    rank[by_cell] = np.arange(len(p)) - np.searchsorted(sorted_cell, sorted_cell)
    best = np.lexsort((p[:, 0], p[:, 1], -strength, rank))[:KEEP]
    d = np.sqrt(d[best] / np.maximum(d[best].sum(axis=1, keepdims=True), 1e-6))
    bits = np.packbits((d - d.mean(axis=1, keepdims=True)) @ _SIGNS > 0, axis=1)
    pose = np.float32([(k.size, k.angle) for k in found])
    return _Entry(_thumb(bgr), np.float32([w, h]), np.hstack([p, pose])[best], bits)


def _pairs(a, b):
    """a의 점마다 가까운 b의 점들. (a의 번호, b의 번호, 비트 차이)

    보통은 하나지만, 같은 물건이 b에 여러 개면 똑같이 가까운 점도 여럿이에요. 그럴 때 둘째와 견주면 모두 버리게 되니,
    거리가 처음으로 크게 벌어지는 데까지를 모두 짝으로 봐요. 어디서도 벌어지지 않으면 흔한 무늬라서 버려요.
    """
    k = min(REPEATS + 1, len(b))
    if k < 2 or not len(a):
        return np.empty((0, 3), int)
    d, i = cv2.batchDistance(a, b, cv2.CV_32S, normType=cv2.NORM_HAMMING, K=k)
    gap = d[:, :-1] < RATIO * d[:, 1:]
    until = np.where(gap.any(axis=1), gap.argmax(axis=1), -1)
    row, rank = np.nonzero((np.arange(k) <= until[:, None]) & (d <= NEAR))
    return np.stack([row, i[row, rank], d[row, rank]], axis=1).astype(int)


def _scene_score(asked: _Entry, stored: _Entry):
    """(무늬 점수, 다른 쪽에서 찍은 것이 아니라 같은 사진을 조금 자른 것인지)"""
    pairs = np.concatenate([_pairs(stored.bits, asked.bits)[:, :2], _pairs(asked.bits, stored.bits)[:, 1::-1]])
    pairs = np.unique(pairs, axis=0)        # 여러 개인 쪽이 어느 쪽이든 되도록 양쪽에서 찾아요.
    if len(pairs) < 6:
        return 0.0, False
    a, b = asked.points[pairs[:, 1]], stored.points[pairs[:, 0]]
    corners = np.float64([(0, 0), (1, 0), (1, 1), (0, 1)]) * asked.size
    best = 0.0, False
    for group in _together(a, b):
        H, _ = cv2.findHomography(a[group, :2], b[group, :2], cv2.RANSAC, RANSAC_PX, maxIters=600, confidence=0.99)
        if H is None:
            continue
        z = _depth(H, a[:, :2])
        to = cv2.perspectiveTransform(np.float64(a[None, :, :2]), H)[0]
        ok = group & (z > 0) & (np.hypot(*(to - b[:, :2]).T) <= RANSAC_PX)
        if not _believable(H, a[ok, :2], corners):
            continue
        spots = min(len(np.unique(np.rint(p[ok, :2] / 3), axis=0)) for p in (a, b))     # 한 점에서 나온 여러 방향은 하나로
        # 맞는 점의 비율. 점의 수로 세서, 다른 자리의 똑같은 물건과 지은 짝은 틀린 짝으로 치지 않아요.
        sides = [(np.unique(side), np.unique(side[ok])) for side in pairs.T]
        share = 2 * max(len(right) / len(tried) for tried, right in sides)
        # 다른 물건이 많은 그림에서는 틀린 짝이 많아도, 그 물건이 있는 자리의 점은 대개 맞아요.
        filled = max(len(right) / _around(e.points[:, :2], e.points[right, :2]) for e, (_, right) in zip((stored, asked), sides))
        sure = min(1.0, max(share, (filled - PART) / (WHOLE - PART)))
        score = 1 - 0.5 ** (spots * sure / INLIERS)
        best = max(best, (score, _same_frame(H, corners, stored.size)))
    return best


def _around(points, some) -> int:
    """some을 둘러싼 볼록한 둘레 안(테두리 포함)에 있는 points의 수"""
    hull = cv2.convexHull(some).reshape(-1, 2).astype(float)
    x, y = (np.roll(hull, -1, axis=0) - hull).T
    px, py = (points[:, None] - hull).transpose(2, 0, 1)
    return int((x * py - y * px >= -1e-3 * np.hypot(x, y)).all(axis=1).sum())     # convexHull()은 늘 같은 쪽으로 돌아요.


def _together(a, b):
    """한 물건에서 나온 듯한 짝들의 묶음(bool)을 큰 것부터 SEEDS개까지.

    특징점에는 크기와 방향이 있어서 짝 하나로도 물건이 어디에 얼마나 크게 놓였는지 짐작할 수 있어요. 짝마다 그렇게 짐작하고 따르는 짝을 세요.
    짝을 네 개씩 뽑는 RANSAC만 쓰면, 같은 물건이 여러 개일 때 네 개가 모두 한 물건에서 나오는 일이 드물어 놓쳐요.
    """
    grow = np.log(b[:, 2] / a[:, 2])
    turn = np.radians(b[:, 3] - a[:, 3])
    za, zb = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]
    step = za - za[:, None]                 # [i, j]: 짝 i에서 짝 j까지
    off = np.abs(zb[:, None] + np.exp(grow + 1j * turn)[:, None] * step - zb)
    size = np.exp(grow)[:, None]
    agree = off <= DRIFT * size * np.abs(step) + SLACK * np.maximum(size, 1)
    agree &= np.abs(grow - grow[:, None]) <= np.log(GROW)
    agree &= np.cos(turn - turn[:, None]) >= np.cos(np.radians(TURN))
    left = np.ones(len(a), bool)            # 앞 묶음에 든 짝에서는 다시 시작하지 않아요.
    for _ in range(SEEDS):
        votes = np.where(left, agree.sum(axis=1), 0)
        seed = int(votes.argmax())
        if votes[seed] < 6:
            return
        yield agree[seed]
        left &= ~agree[seed]


def _check(asked, stored, copy):
    """배치 점수를 무늬로 확인해요. asked는 [찾는 그림, 있으면 뒤집은 그림]. (고친 배치 점수, 무늬 점수)"""
    seen = [_scene_score(a, stored) for a in asked]
    scene = max(score for score, _ in seen)
    copy = max([copy] + [score for score, whole in seen if whole])
    return min(copy, DOUBT) if scene < SUPPORT and _rich(asked[0], stored) else copy, scene


def _rich(a, b):
    return min(len(a.bits), len(b.bits)) >= RICH


def _same_frame(H, corners, size):
    """찾는 그림의 네 귀퉁이가 보관한 그림 위에서도 반듯한 상자이고, 범위가 거의 같은지"""
    if not (_depth(H, corners) > 0).all():
        return False
    quad = cv2.perspectiveTransform(corners[None], H)[0]
    lo, hi = quad.min(axis=0), quad.max(axis=0)
    skew = np.minimum(quad - lo, hi - quad).max()
    both = np.prod(np.clip(np.minimum(hi, size) - np.maximum(lo, 0), 0, None))
    return bool(skew < SKEW * np.hypot(*size) and both > COVER * (np.prod(hi - lo) + np.prod(size) - both))


def _depth(H, points):
    return points @ H[2, :2] + H[2, 2]


def _believable(H, points, corners):
    """평면을 다른 쪽에서 본 변환일 수 있는지: 뒤집히지 않고, 크기 변화가 지나치지 않고, 점들이 한 줄이 아니에요."""
    z = _depth(H, points)
    if len(points) < 6 or not (z > 0).all():
        return False
    grow = np.sqrt(np.maximum(np.linalg.det(H) / z ** 3, 0))        # 점마다 길이가 몇 배가 되는지
    if grow.min() < 1 / 10 or grow.max() > 10 or grow.max() > 6 * grow.min():
        return False
    spread = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(points.T)), 0))
    return bool(spread[0] > 0.01 * np.hypot(*corners[2]))


# ---------------------------------------------------------------- 보관함
class ImageIndex:
    """그림을 넣어 두고, 비슷한 것과 중복된 것을 찾아요.

    index = ImageIndex()
    index.add("거실", "living.jpg")
    index.query("photo.jpg", top=3)         # [Hit(key='거실', score=0.97, how='copy'), ...]
    index.save("내 그림들");  index = ImageIndex.load("내 그림들")
    """

    def __init__(self):
        self._entries: dict[str, _Entry] = {}
        self._joined = None         # query()가 쓰는 합친 배열. 목록이 바뀌면 다시 만들어요.

    def __len__(self):
        return len(self._entries)

    def __iter__(self):
        """넣은 차례대로 이름"""
        return iter(list(self._entries))

    def __contains__(self, key):
        return key in self._entries

    def __repr__(self):
        return f"ImageIndex({len(self)}장)"

    # ---- 넣고 빼기
    def add(self, key: str, image) -> None:
        """그림을 이름으로 넣어요. 같은 이름이 있으면 새 그림으로 바꿔요.

        index.add("영수증 3월", "receipt.jpg")
        """
        if not isinstance(key, str) or not key:
            raise ValueError(f"key는 비어 있지 않은 글자여야 해요: {key!r}")
        entry = _describe(as_bgr(image))
        self._entries.pop(key, None)
        self._entries[key] = entry
        self._joined = None

    def add_folder(self, folder) -> list[str]:
        """폴더 안의(속 폴더까지) 사진을 모두 넣고 이름들을 돌려줘요. 이름은 폴더에서 본 경로예요.

        index.add_folder("사진첩")      # ["2024/바다.jpg", ...]
        읽을 수 없는 사진은 경고하고 건너뛰어요.
        """
        folder = Path(folder)
        if not folder.is_dir():
            raise ValueError(f"폴더가 없어요: {folder}")
        added = []
        for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUFFIXES and p.is_file()):
            key = path.relative_to(folder).as_posix()
            try:
                self.add(key, path)
                added.append(key)
            except ImageError as e:
                warnings.warn(f"건너뛰었어요. {e}", RuntimeWarning, stacklevel=2)
        return added

    def remove(self, key: str) -> None:
        """이름으로 빼요. 없으면 ValueError예요.

        index.remove("영수증 3월")
        """
        if key not in self._entries:
            raise ValueError(f"{key!r} 그림이 없어요")
        del self._entries[key]
        self._joined = None

    # ---- 찾기
    def query(self, image, top: int = 5, mirror: bool = False) -> list[Hit]:
        """비슷한 그림을 점수가 높은 것부터 top개. 0.5 이상(hit.same)만 같은 것으로 보세요.

        [hit.key for hit in index.query("photo.jpg") if hit.same]
        90도씩 돌린 것은 언제나 찾고, 좌우를 뒤집은 것은 mirror=True일 때만 찾아요.
        """
        if not isinstance(top, (int, np.integer)) or top < 1:
            raise ValueError(f"top은 1 이상의 정수여야 해요: {top!r}")
        bgr = as_bgr(image)
        if not self._entries:
            return []
        entries, layout, bits, owner = self._join()
        asked = [_describe(bgr)] + ([_describe(np.ascontiguousarray(bgr[:, ::-1]))] if mirror else [])
        copy = _copy_scores(_layout(_turns(asked[0].thumb, mirror)), layout).max(axis=0)
        scene = np.zeros(len(entries))
        alike = np.argsort(-copy, kind="stable")
        likely = {i for a in asked for i in self._candidates(a, bits, owner, len(entries))} | {i for i in alike[:CANDIDATES] if copy[i] >= 0.5}
        for i in np.flatnonzero(copy >= 0.5):
            if i not in likely and _rich(asked[0], entries[i]):     # 더 닮은 것이 많아서 확인하지 않은 그림
                copy[i] = DOUBT
        for i in likely:
            copy[i], scene[i] = _check(asked, entries[i], copy[i])
        score = np.maximum(copy, scene)
        keys = list(self._entries)
        return [Hit(keys[i], round(float(score[i]), 4), "scene" if scene[i] > copy[i] else "copy")
                for i in np.argsort(-score, kind="stable")[:top]]

    @staticmethod
    def _candidates(asked, bits, owner, n):
        """변환까지 확인해 볼 그림 번호. 특징점마다 닮은 그림에 표를 주되, 여러 그림에 흔한 점은 적게 쳐요."""
        pairs = _pairs(bits, asked.bits[:ASKERS])
        picture, point = np.divmod(np.unique(owner[pairs[:, 0]] * ASKERS + pairs[:, 1]), ASKERS)     # 그림마다 점 하나에 한 표
        rare = np.log1p(n / np.maximum(np.bincount(point, minlength=ASKERS), 1))
        votes = np.bincount(picture, weights=rare[point], minlength=n)
        return [i for i in np.argsort(-votes, kind="stable")[:CANDIDATES] if votes[i] > 0]

    def _join(self):
        if self._joined is None:
            entries = list(self._entries.values())
            voters = [e.bits[:VOTERS] for e in entries]
            self._joined = (entries, _layout(np.stack([e.thumb for e in entries])), np.concatenate(voters),
                            np.repeat(np.arange(len(entries)), [len(v) for v in voters]))
        return self._joined

    def duplicates(self, threshold: float = 0.5, mirror: bool = False) -> list[list[str]]:
        """중복된 그림끼리 묶은 이름 목록. 크기·압축·밝기·90도 회전이 다르거나 가장자리를 조금 자른 것까지예요.

        for group in index.duplicates():  print("하나만 남겨도 돼요:", group)
        거의 같은 자리에서 이어 찍은 사진도 묶여요. A와 B, B와 C가 중복이면 셋을 한 묶음으로 봐요. threshold를 올리면 더 똑같은 것만 묶어요.
        """
        if not 0 < threshold <= 1:
            raise ValueError(f"threshold는 0보다 크고 1 이하여야 해요: {threshold!r}")
        n = len(self)
        if n < 2:
            return []
        entries, layout, _, _ = self._join()
        root = list(range(n))

        def find(i):
            while root[i] != i:
                root[i] = i = root[root[i]]
            return i

        for i in range(n - 1):
            rest = tuple(part[i + 1:] for part in layout)
            by_turn = _copy_scores(_layout(_turns(entries[i].thumb, mirror)), rest)
            score, flipped = by_turn.max(axis=0), by_turn.argmax(axis=0) >= 4
            # 조금 자른 사진은 배치 점수가 떨어지고, 글자만 다른 문서는 높아요. 가장 닮은 몇 장은 무늬까지 봐요.
            for rank, j in enumerate(np.argsort(-score, kind="stable")):
                if score[j] < 0.05 or rank >= LINKS and score[j] < threshold:
                    break
                other = entries[i + 1 + j]
                if flipped[j]:          # 뒤집은 특징점은 보관하지 않아서 배치만 믿어요.
                    pass
                elif rank < LINKS:
                    score[j] = _check([entries[i]], other, score[j])[0]
                elif _rich(entries[i], other):
                    continue
                if score[j] >= threshold:
                    root[find(i + 1 + int(j))] = find(i)
        groups: dict[int, list[str]] = {}
        for i, key in enumerate(self._entries):
            groups.setdefault(find(i), []).append(key)
        return [g for g in groups.values() if len(g) > 1]

    # ---- 보관
    def save(self, folder) -> Path:
        """폴더에 저장해요(index.json과 npz 하나). 사진은 저장하지 않고 특징만 저장해요.

        index.save("내 그림들")
        도중에 멈춰도 앞서 저장한 것은 깨지지 않아요.
        """
        folder = Path(folder)
        e = list(self._entries.values())
        many = lambda parts, shape, kind: np.concatenate(parts) if e else np.empty(shape, kind)
        buffer = io.BytesIO()
        np.savez(buffer, thumbs=np.stack([i.thumb for i in e]) if e else np.empty((0, THUMB, THUMB, 3), np.uint8),
                 sizes=many([i.size[None] for i in e], (0, 2), np.float32), counts=np.int64([len(i.bits) for i in e]),
                 points=many([i.points for i in e], (0, 4), np.float32), bits=many([i.bits for i in e], (0, 32), np.uint8))
        data = f"index-{hashlib.sha256(buffer.getvalue()).hexdigest()[:12]}.npz"
        info = json.dumps({"version": VERSION, "data": data, "keys": list(self._entries)}, ensure_ascii=False, indent=1)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            replace_file(folder / data, buffer.getvalue())
            replace_file(folder / "index.json", info.encode("utf-8", "surrogatepass"))      # 이 순간에 새 자료로 바뀌어요.
            for old in folder.glob("index-" + "[0-9a-f]" * 12 + ".npz"):       # 이름이 비슷한 남의 파일은 두어요.
                if old.name != data:
                    old.unlink()
        except OSError as error:
            raise StoreError(f"그림 목록을 저장할 수 없습니다: {folder} ({error.strerror or error})") from error
        return folder

    @classmethod
    def load(cls, folder) -> "ImageIndex":
        """save()로 저장한 폴더를 읽어요.

        index = ImageIndex.load("내 그림들")
        """
        folder, index = Path(folder), cls()
        try:
            info = json.loads(read_file(folder / "index.json").decode("utf-8", "surrogatepass"))     # UTF-8이 아닌 옛 파일 이름도 key예요.
            if info["version"] != VERSION:
                raise StoreError(f"이 버전에서 읽을 수 없는 그림 목록입니다: {folder} (version {info['version']})")
            keys, name = list(info["keys"]), info["data"]
            if Path(name).name != name:
                raise ValueError("data")
            with np.load(folder / name, allow_pickle=False) as z:
                thumbs, sizes, counts, points, bits = (z[k] for k in ("thumbs", "sizes", "counts", "points", "bits"))
            n, total = len(keys), int(counts.sum())
            if (thumbs.shape != (n, THUMB, THUMB, 3) or sizes.shape != (n, 2) or counts.shape != (n,) or (counts < 0).any()
                    or points.shape != (total, 4) or bits.shape != (total, 32) or len(set(keys)) != n
                    or thumbs.dtype != np.uint8 or bits.dtype != np.uint8 or not all(isinstance(k, str) and k for k in keys)):
                raise ValueError("shape")
            ends = np.cumsum(counts)
            for i, key in enumerate(keys):
                part = slice(ends[i] - counts[i], ends[i])
                index._entries[key] = _Entry(thumbs[i], sizes[i].astype(np.float32), points[part].astype(np.float32), bits[part])
        except StoreError:
            raise
        except OSError as e:
            raise StoreError(f"그림 목록을 읽을 수 없습니다: {folder} ({e.strerror or e})") from e
        except Exception as e:          # numpy와 zipfile은 깨진 자리에 따라 온갖 오류를 내요.
            raise StoreError(f"그림 목록이 깨졌습니다: {folder}. 다시 만들어 주세요") from e
        return index
