"""둘레의 모양끼리 견줘 자세를 어림해요. 윤곽 엔진의 첫 단계예요.

통째로 보이는 둘레는 모멘트로 펴서 견주고(whole_poses), 가려지거나 붙은 둘레는 토막끼리 견줘요(piece_poses).
둘레 수백 개를 한꺼번에 견주려고, 모든 둘레를 같은 수의 점과 같은 길이의 기술자로 바꿔 둬요(Shapes).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CONTOUR_N = 96              # 둘레를 고르게 나누는 점 수
PIECE_N = 12                # 둘레 토막 하나의 점 수
WAVES = 5                   # 토막의 모양을 적는 코사인 물결 수. 부드러운 토막은 다섯이면 거의 다 담겨요.
SCENE_PIECES = (0.2, 0.32, 0.48), 6         # 그림에서 떼는 토막의 길이 (둘레에 대한 비율)와, 떼기 시작하는 점의 간격
MODEL_PIECES = tuple(0.12 * 1.22 ** i for i in range(9)), 2     # 등록한 둘레에서 떼는 토막
STRAIGHT = 0.985            # 이만큼 곧은 토막은 어디에나 맞아서 쓸모가 없어요.
PIECE_MISS = 0.012          # 토막 크기의 약 10%만큼 어긋난 것. 토막이 얼마나 맞는지 재는 자예요.
MOST_PIECES = 150           # 등록한 둘레 하나에서 토막으로 어림할 자세 수


def resample(points, n):
    """닫힌 둘레 (N, 2)를 같은 간격의 점 n개로 (복소수 x + iy)"""
    z = points[:, 0] + 1j * points[:, 1]
    z = np.concatenate([z, z[:1]])
    s = np.concatenate([[0], np.cumsum(np.abs(np.diff(z)))])
    return np.interp(np.arange(n) * (s[-1] / n), s, z)


def smooth(points, sigma):
    """픽셀 계단을 없앤 둘레"""
    p = np.ascontiguousarray(points, np.float32).reshape(-1, 1, 2)
    r = min(int(3 * sigma) + 1, len(p) // 2)
    q = cv2.GaussianBlur(np.concatenate([p[-r:], p, p[:r]]), (1, 2 * r + 1), sigmaX=1, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    return q[r:-r].reshape(-1, 2).astype(np.float64)


def outer(piece, corner=(0, 0)):
    """조각의 바깥 둘레. 너무 짧으면 None"""
    found = cv2.findContours(cv2.copyMakeBorder(piece, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    c = max(found, key=len)
    return smooth(c.reshape(-1, 2) + np.array(corner) - 1.0, 1.2) if len(c) >= 24 else None


@dataclass(eq=False)
class Shapes:
    """견주기 좋게 미리 계산해 둔 둘레 S개와, 거기서 뗀 토막 K개"""
    center: np.ndarray      # (S, 2) 넓이의 한가운데
    whiten: np.ndarray      # (S, 2, 2) 어느 쪽으로도 같은 폭이 되게 펴는 변환
    back: np.ndarray        # (S, 2, 2) whiten의 역
    wave: np.ndarray        # (S, CONTOUR_N) 편 둘레의 FFT
    owner: np.ndarray       # (K,) 몇 번째 둘레의 토막인지. 작은 것부터예요.
    pieces: np.ndarray      # (K, 2 * WAVES) float32. 자리, 크기, 방향을 뺀 토막의 모양
    turn: np.ndarray        # (K,) 토막의 방향 (크기 1인 복소수)
    middle: np.ndarray      # (K,) 토막의 한가운데
    spread: np.ndarray      # (K,) 토막의 크기
    share: np.ndarray       # (K,) 토막 길이의 비율

    def __len__(self):
        return len(self.center)


def shapes(lines, lengths, step):
    """둘레 (N, 2)들을 미리 계산해요. 넓이가 없는 둘레는 빼고, (Shapes, 남은 둘레의 차례)를 돌려줘요."""
    m = np.array([[v[k] for k in ("m00", "m10", "m01", "mu20", "mu11", "mu02")] for v in (cv2.moments(np.ascontiguousarray(p, np.float32).reshape(-1, 1, 2)) for p in lines)]).reshape(-1, 6)
    area = np.where(np.abs(m[:, 0]) < 1e-6, np.nan, m[:, 0])
    center, cov = m[:, 1:3] / area[:, None], m[:, [3, 4, 4, 5]].reshape(-1, 2, 2) / area[:, None, None]
    value, axis = np.linalg.eigh(np.nan_to_num(cov))
    kept = np.flatnonzero(np.isfinite(area) & (value[:, 0] > 1e-9 * value[:, 1]))
    center, value, axis = center[kept], value[kept], axis[kept]
    whiten, back = ((axis * value[:, None] ** p) @ axis.transpose(0, 2, 1) for p in (-0.5, 0.5))
    if not len(kept):
        none = np.zeros(0)
        return Shapes(center, whiten, back, np.zeros((0, CONTOUR_N), complex), none.astype(int), np.zeros((0, 2 * WAVES), np.float32), none, none, none, none), kept
    wave = np.stack([resample((lines[i] - c) @ W, CONTOUR_N) for i, c, W in zip(kept, center, whiten)])
    wave = np.fft.fft(wave / np.linalg.norm(wave, axis=1, keepdims=True))
    return Shapes(center, whiten, back, wave, *_pieces(np.stack([resample(lines[i], CONTOUR_N) for i in kept]), lengths, step)), kept


def _pieces(z, lengths, step):
    """고르게 나눈 둘레 (S, CONTOUR_N)에서 토막을 떼요. Shapes의 owner부터 끝까지"""
    start = np.arange(0, CONTOUR_N, step)
    at = np.concatenate([start[:, None] + np.linspace(0, f * CONTOUR_N, PIECE_N) for f in lengths])
    share = np.tile(np.repeat(lengths, len(start)), len(z))
    low = at.astype(int)
    p = z[:, low % CONTOUR_N] * (1 - at % 1) + z[:, (low + 1) % CONTOUR_N] * (at % 1)
    middle = p.mean(2).ravel()
    cosine = np.cos(np.pi * (np.arange(PIECE_N)[:, None] + 0.5) * np.arange(1, WAVES + 1) / PIECE_N) * np.sqrt(2 / PIECE_N)
    p = (p @ cosine).reshape(-1, WAVES)
    spread = np.linalg.norm(p, axis=1)
    p /= np.maximum(spread, 1e-9)[:, None]
    ok = (spread > 1e-9) & (np.abs((p * p).sum(1)) < STRAIGHT)
    p, long = p[ok], np.abs(p[ok, 0])
    # 첫 물결은 토막의 양 끝을 잇는 방향이라, 그 방향을 0으로 돌려 두면 견줄 때 돌려 볼 필요가 없어요.
    turn = np.where(long > 1e-6, p[:, 0] / np.maximum(long, 1e-6), 1)
    p = p * turn.conj()[:, None]
    owner = np.repeat(np.arange(len(z)), len(at))
    return owner[ok], np.concatenate([p.real, p.imag], 1).astype(np.float32), turn, middle[ok], spread[ok], share[ok]


def whole_poses(known: Shapes, seen: Shapes, pairs, alike):
    """둘레가 통째로 같다고 볼 때의 변환 (n, 3, 3)과 몇 번째 짝인지. 기울기(affine)까지 풀어요.

    pairs (P, 2): 견줄 (known 차례, seen 차례). 완전히 같으면 1인 비슷함이 alike보다 커야 해요.
    """
    k, s = pairs.T
    turn = np.fft.ifft(seen.wave[s] * known.wave[k].conj(), axis=1)
    size = np.abs(turn)
    which, at = np.nonzero((size >= np.roll(size, 1, 1)) & (size > np.roll(size, -1, 1)) & (size > alike))
    turn = turn[which, at] / size[which, at]
    k, s = k[which], s[which]
    A = seen.back[s] @ similar(turn, 0 * turn)[:, :2, :2] @ known.whiten[k]
    H = np.zeros((len(A), 3, 3))
    H[:, :2, :2], H[:, 2, 2] = A, 1
    H[:, :2, 2] = seen.center[s] - (A @ known.center[k][..., None])[..., 0]
    return H, which


def piece_poses(known: Shapes, seen: Shapes, pairs, most=MOST_PIECES):
    """둘레의 한 토막만 같다고 볼 때의 닮음 변환 (n, 3, 3)과 몇 번째 짝인지. pairs는 known 차례로 늘어서 있어야 해요."""
    poses, which = [np.zeros((0, 3, 3))], [np.zeros(0, int)]
    first = np.searchsorted(seen.owner, np.arange(len(seen) + 1))
    edges = np.flatnonzero(np.diff(pairs[:, 0], prepend=-1, append=-1)) if len(pairs) else []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mine = slice(*np.searchsorted(known.owner, [pairs[lo, 0], pairs[lo, 0] + 1]))
        rows = [np.arange(first[s], first[s + 1]) for s in pairs[lo:hi, 1]]
        pair = np.repeat(np.arange(lo, hi), [len(r) for r in rows])
        rows = np.concatenate(rows)
        if not len(rows) or mine.start == mine.stop:
            continue
        alike = seen.pieces[rows] @ known.pieces[mine].T
        j = alike.argmax(1)
        left = 1 - alike[np.arange(len(j)), j] ** 2
        near = np.flatnonzero(left < 2.5 * PIECE_MISS)
        i, j, left, pair = rows[near], j[near] + mine.start, left[near], pair[near]
        worth = np.sqrt(seen.share[i] * known.share[j]) * np.exp(-left / PIECE_MISS)      # 길게 잘 맞은 토막부터
        order = np.argsort(-worth, kind="stable")[:most]
        i, j = i[order], j[order]
        a = seen.turn[i] * known.turn[j].conj() * seen.spread[i] / known.spread[j]
        poses.append(similar(a, seen.middle[i] - a * known.middle[j]))
        which.append(pair[order])
    return np.concatenate(poses), np.concatenate(which)


def similar(a, t):
    """복소수로 쓴 닮음 변환 z -> a z + t 를 3x3으로"""
    H = np.zeros((len(a), 3, 3))
    H[:, 0, 0] = H[:, 1, 1] = a.real
    H[:, 0, 1], H[:, 1, 0] = -a.imag, a.imag
    H[:, 0, 2], H[:, 1, 2], H[:, 2, 2] = t.real, t.imag, 1
    return H
