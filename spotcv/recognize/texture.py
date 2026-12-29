"""무늬로 찾기. 글자나 그림이 찍힌 물건을 가려짐, 기울기, 크기, 밝기가 달라도 찾아요.

등록할 때: 물건 사진을 여러 방향으로 눕혀 보고(ASIFT), SIFT 특징점과 설명값을 한데 모아 둬요.
찾을 때는 네 단계예요.
  1. 비교   그림의 특징점마다 닮은 등록 특징점을 전부 골라요. 한 물건 안에 닮은 곳이 여럿이면 한 표를 나눠 가져요.
  2. 모으기 특징점 짝 하나는 자리, 크기, 방향, 눕힌 정도를 모두 알려 주므로 그것만으로 물건의 자리가 정해져요.
            짝마다 그 자리를 세워 보고 다른 짝이 얼마나 찬성하는지 모두 세요. 난수를 쓰지 않아요.
  3. 맞추기 찬성한 짝으로 평면 변환을 점점 엄하게 다시 구해요.
            그다음 그 자리에 맞는 짝을 다시 모아(덜 닮은 짝도) 한 번 더 다듬어요.
  4. 확인   등록 사진과 찾은 자리의 그림을 작은 창마다 견줘요. 창이 많이 닮았거나, 창은 덜 닮아도(다른 빛, 잡음, 옆으로 돌아간 면)
            우연으로 보기에는 너무 많은 특징점이 넓게 퍼져 맞으면 찾은 거예요.
            창으로는 글줄과 색 띠의 자리만 보여요. 그래서 다른 말을 적은 제품과 거울에 비친 그림은 뚜렷한 특징점이 제자리에 있는지로 걸러요.
"""
from __future__ import annotations

from functools import cached_property

import cv2
import numpy as np

from .base import Candidate, Engine, View
from .texture_view import Learned, apply, frame, learned, resize, root, scaling, sift

SCENE_SIDE = 800, 1280      # 찾는 그림의 긴 변이 이 사이에 들게 해요. 작은 그림은 키워야 잔 글자에서 특징점이 나오고, 시간은 넓이에 비례해요.
BUDGET = 60000              # 등록한 사진 전부의 특징점 수. 사진이 많으면 한 장에서 뚜렷한 것만 써서, 찾는 시간이 거의 늘지 않아요.
SCENE_POINTS, CELL = 2500, 16 ** 2      # 그림 하나에서 쓰는 특징점은 많아야 이만큼, 그리고 이 넓이(px²)마다 하나꼴이에요. 더 쓰면 잡음만 늘고 느려져요.
DIMS = 48                   # 설명값 128칸을 주성분으로 줄여요. 길이의 97%가 남고 비교는 2.7배 빨라요.

FAR = 0.5                   # RootSIFT 거리(0~1.41)가 이보다 먼 짝으로는 자리를 세우지 않아요.
FAR_GUIDED = 0.56           # 자리를 세운 다음에는 그 자리에 맞는 짝만 보므로 조금 더 멀어도 믿어요. 잡음이 많은 사진에서 맞는 짝이 두 배쯤 돼요.
RATIO = 0.8                 # 가장 닮은 것보다 이만큼 이상 먼 짝은 버려요 (Lowe의 비율).
LOOSE = 0.12                # 모을 때 허용하는 어긋남 (물건 크기의 비율). 특징점 하나의 방향 5도, 크기 15% 오차에서 나와요.
TURN, GROW = np.cos(np.radians(30)), np.log(1.6)    # 모을 때 허용하는 방향과 크기 차이
CHUNK = 512                 # 한 번에 비교하는 그림 특징점 수
ORDINARY = 1000             # 등록한 특징점 가운데 이보다 여럿과 닮은 점은 어디에나 있는 점이라 증거가 못 되고 시간만 써요.
LEAST = 6.0                 # 찬성표가 이만큼은 있어야 자리를 확인해 봐요.
TRIES = 2                   # 등록 사진 하나에서 이만큼 연달아 실패하면 그만 찾아요.
COMMON = 5                  # 한 물건 안의 이보다 여러 곳과 닮은 점(민무늬 모서리, 동그라미)은 자리를 알려 주지 못해요.
SEEDS, VOTERS = 80, 500    # 자리를 세워 보는 짝과 표를 던지는 짝의 수. 뚜렷한 것부터 써요.
FEW = 5                     # 맞는 특징점이 이보다 적으면 확인할 것도 없어요.
ENOUGH = 14                 # 특징점이 이만큼 맞으면 자리는 믿을 수 있어요. 적으면 그림이 더 많이 닮아야 해요.
# 자리, 크기, 방향이 모두 맞는 특징점은 우연히는 실제 사진에서 7~10개까지 모여요. 그보다 많을수록 그것만으로도 믿어요(15개 = 통과, 최대 1.2배).
CHANCE_POINTS, SURE_POINTS, MOST = 9, 15, 1.2
CHANCE_SEEN, SURE_SEEN = 0.04, 0.14     # 다만 실제로 닮은 곳이 조금은 있어야 해요. 우연히 모인 자리는 닮은 넓이가 0.05를 넘지 않아요.
LINE, PATCH = 0.03, 0.05    # 맞는 점들이 퍼진 폭(물건 크기의 비율). 같은 낱말이 적힌 다른 물건은 글자 한 줄만 맞아서 폭이 좁아요.
# 특징점이 많이 맞을 만큼 또렷한 그림이라면 그림도 그만큼 닮아야 해요. 같은 틀에 같은 글꼴로 다른 말을 적은 제품은 점이 30개나 맞아도 0.3쯤만 닮아요.
MORE_SEEN, MOST_SEEN = 0.015, 0.4        # 점이 SURE_POINTS보다 하나 많을 때마다 더 닮아야 하는 넓이와, 그 한계
OTHER_MOST, OTHER_OK = 0.72, 0.64       # 무늬의 이만큼이 분명히 다르면 특징점이 많이 맞아도 일부만 같은 다른 물건이에요. 옆으로 돌아간 물건은 0.63까지 나와요.
CHANCE = 0.7                # 글자처럼 결이 비슷한 다른 무늬도 닮은 창만 고르면 상관이 0.7대까지 나와요. 진짜는 0.9 안팎이에요.
# 창이 닮은 곳에서 그림의 가장 뚜렷한 특징점 DETAILS개를 봐요. 진짜면 등록 사진 전체에서 가장 닮은 점이 바로 그 자리에 있어요.
# 그린 카드로 재면 글자가 다른 제품은 열에 여덟아홉이 걸러지고, 실제 사진(YCB-V)에서 맞게 찾던 자리는 백에 하나쯤 잃어요. 약한 특징점은 잡음이라 섞으면 갈라지지 않아요.
DETAILS = 40                # 볼 특징점 수
NEAR = 1.5                  # 짝을 모을 때 허용하는 어긋남의 이 배수까지 제자리예요. 돌아간 입체는 평면 변환에서 이만큼 벗어나요.
RIVAL, TWIN = 1.1, 0.4      # 다른 자리의 점이 이 배수보다 가까우면 제자리가 아니에요. 제자리의 점과 거리가 TWIN 안인 점은 되풀이되는 같은 무늬라 빼고 견줘요.
FAR_DETAIL = 0.7            # 제자리에 있어도 이보다 멀면 다른 그림이에요.
WRONG_DETAIL, RIGHT_DETAIL = 0.33, 0.37
CLEAN, CLEANER, MORE_DETAIL = 0.84, 0.92, 0.1       # 창의 상관이 이 사이로 높으면 또렷한 사진이라 진짜는 0.55를 넘어요. 그래서 이만큼 더 바라요.
OVERLAID, REFUTED, LETTERS = 0.6, 0.3, 25       # 윤곽으로 찾은 것은 창이 이만큼 넘게 닮아서 잘 겹쳤고, 볼 특징점이 LETTERS개는 되는데도 이만도 제자리에 없어야 아니라고 해요.
PASS = 0.25                 # 무늬의 1/4이 또렷이 닮으면 딱 0.5점이에요. 절반 넘게 가려져도 찾으면서, 우연히 겹친 자리(0.2 이하)는 걸러요.
# 짝이 적거나 한 줄로 몰려 있으면 변환이 제멋대로 찌그러져요. 처음 어림에서 멀어지지 않게 당기는 힘으로,
# (특징점 자리의 오차 0.015) / (그 값이 어림에서 벗어날 만한 정도: 모양 0.1, 원근 0.05)예요. 자리는 당기지 않아요.
PULL = np.array([0.15, 0.15, 1e-3, 0.15, 0.15, 1e-3, 0.3, 0.3])
INLIER = 0.025              # 다 맞춘 뒤 특징점이 어긋나도 되는 정도 (물건 크기의 비율). 작은 물건은 2px까지
SETTLED = 0.8               # 점수가 이보다 높으면 같은 물건의 다른 사진으로 그 자리를 또 보지 않아요.
TINT_MOST, TINT_OK = 0.45, 0.25         # 닮은 곳의 색(B, G, R이 차지하는 몫)이 이만큼 다르면 글자만 같은 다른 물건이에요. 다른 빛에서는 0.3 안팎까지 달라져요.
WORTH = 0.3                 # 점수가 이보다 낮으면 후보로도 내지 않아요.


class Scene:
    """찾는 그림과 그 특징점. 특징점은 처음 쓸 때 구해요."""

    def __init__(self, bgr):
        self.image = resize(bgr, SCENE_SIDE)
        self.back = scaling(self.image.shape, bgr.shape)        # 이 그림의 px -> 원래 그림의 px

    @cached_property
    def keys(self):
        """(자리, 그림 px로 옮기는 2x3, 설명값, 뚜렷한 정도)"""
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        points, sizes, angles, desc, strength = sift(gray, min(SCENE_POINTS, gray.size // CELL + 1))
        return points, frame(points, sizes, angles), root(desc), strength

    def detail(self, view, H, alike, least=FEW, near=NEAR):
        """창이 닮은 곳(alike)에 있는 가장 뚜렷한 특징점 가운데, 등록 사진에서도 바로 그 자리가 가장 닮은 비율. 볼 점이 least보다 적으면 None"""
        if not len(view.points):
            return None
        points, frames, desc, strength = self.keys
        J, (h, w) = _slope(view, H), alike.shape
        at = np.rint(apply(np.linalg.inv(H @ view.from_thumb), points)).clip(-1, max(h, w)).astype(int)
        seen = np.flatnonzero((at >= 0).all(1) & (at < (w, h)).all(1))
        size = np.sqrt(np.abs(np.linalg.det(frames[seen][:, :, :2]) / np.linalg.det(J)))
        seen = seen[(alike & view.core)[at[seen, 1], at[seen, 0]] & (size > view.finest)]       # 등록 사진에 없을 만큼 잔 것과 테두리는 빼요.
        seen = seen[np.argsort(-strength[seen], kind="stable")[:DETAILS]]
        if len(seen) < least:
            return None
        off = np.linalg.norm(points[seen, None] - apply(H, view.points), axis=2) / _reach(view, J)
        size, turn = _size_turn((np.linalg.inv(J) @ frames[seen][:, None, :, :2]) @ view.frames[:, :, :2])
        known = root(view.desc)
        dist = np.sqrt(np.maximum(2 - 2 * desc[seen] @ known.T, 0))
        fit = np.where((off < near) & (np.abs(size) < GROW) & (np.cos(turn) > TURN), dist, np.inf)
        here, best = fit.min(1), known[fit.argmin(1)]
        rival = np.where((off >= near) & (best @ known.T < 1 - TWIN ** 2 / 2), dist, np.inf).min(1)
        return float(((here < FAR_DETAIL) & (here < RIVAL * rival)).mean())

    def refutes(self, view, matrix) -> bool:
        """다른 엔진이 찾은 자리(등록한 그림의 px -> 원래 그림의 px)에 분명히 다른 글자나 그림이 있는지. 글자가 적은 물건은 말하지 않아요."""
        H = np.linalg.inv(self.back) @ matrix @ np.linalg.inv(view.shrink)
        H /= H[2, 2]
        (seen, *_), alike = view.compare(self.image, H)
        detail = self.detail(view, H, alike, LETTERS, near=1) if seen > OVERLAID else None
        return detail is not None and detail < REFUTED


class TextureEngine(Engine):
    """무늬로 찾는 엔진. 무늬가 없는 물건에는 아무 후보도 내지 않아요."""

    def __init__(self):
        self._views: list[tuple[str, int, Learned]] = []        # (이름, 몇 번째 사진, 구해 둔 것)

    def fit(self, things: dict[str, list[View]]) -> None:
        """사진마다 구해 둔 것을 모으기만 해요. 처음 보는 사진만 새로 구해서, 한 장을 더해도 금방이에요."""
        self._views = [(label, i, learned(v)) for label, views in things.items() for i, v in enumerate(views)]
        counts = _shares([len(v.points) for _, _, v in self._views], BUDGET)
        if not sum(counts):
            self._views = []
            return
        desc = root(np.concatenate([v.desc[:n] for (_, _, v), n in zip(self._views, counts)]))
        self._axes = np.linalg.eigh(desc.T.astype(float) @ desc)[1][:, ::-1][:, :DIMS].astype(np.float32)
        self._desc = np.split(desc @ self._axes, np.cumsum(counts)[:-1])       # 사진마다 따로

    def find(self, bgr: np.ndarray, scene: Scene | None = None) -> list[Candidate]:
        """scene: 이 그림으로 이미 만들어 둔 Scene이 있으면"""
        if not self._views:
            return []
        scene = scene or Scene(bgr)
        points, _, desc, _ = scene.keys
        if len(points) < LEAST:
            return []
        matches = self._match(desc)
        out, free = [], {label: np.ones(len(points), bool) for label, _, _ in self._views}
        for i in np.argsort([-np.count_nonzero(clear) for _, _, _, clear in matches], kind="stable"):       # 짝이 많은 사진부터
            (label, index, view), (query, row, dist, clear) = self._views[i], matches[i]
            pairs = _Pairs(view, query, row, scene, free[label])
            for H, scores in _locate(pairs, dist, clear):
                score = scores.pop("score")
                if score >= SETTLED:
                    free[label] &= ~_inside(apply(H, view.corners), points)
                out.append(Candidate(label, index, score, scene.back @ H @ view.shrink, "texture", scores))
        return out

    def _match(self, desc):
        """등록 사진마다 닮은 짝 전부: (그림 특징점, 등록 특징점, 거리, 뚜렷한가)"""
        q = desc @ self._axes
        out, best, alike = [], np.zeros(len(q), np.float32), np.zeros(len(q), int)
        # 물건마다, 그림 특징점 CHUNK개씩 비교해요. 결과가 프로세서의 캐시에 들어가야 두 배쯤 빨라요. 자리는 한 번만 잡아 되풀이해 써요.
        most = CHUNK * max(len(d) for d in self._desc)
        near, close = np.empty(most, np.float32), np.empty(most + 7, bool)
        for known in self._desc:
            query, row, like = [np.zeros(0, int)], [np.zeros(0, int)], [np.zeros(0, np.float32)]
            for s in range(0, len(q) if len(known) else 0, CHUNK):
                part = q[s:s + CHUNK]
                size = len(part) * len(known)
                np.matmul(part, known.T, out=near[:size].reshape(len(part), len(known)))
                np.greater(near[:size], 1 - FAR_GUIDED ** 2 / 2, out=close[:size])
                close[size:size + 7] = False
                # 닮은 짝은 드물어서, bool 8개를 정수 하나로 보고 빈 묶음을 건너뛰면 np.nonzero보다 훨씬 빨라요.
                cells = (np.flatnonzero(close[:(size + 7) // 8 * 8].view(np.uint64))[:, None] * 8 + np.arange(8)).ravel()
                cells = cells[close[cells]]
                a, b = np.divmod(cells, len(known))
                query.append(a + s)
                row.append(b)
                like.append(near[cells])
            query, row, like = (np.concatenate(v) for v in (query, row, like))
            out.append((query, row, like))
            if len(query):
                starts = np.flatnonzero(np.diff(query, prepend=-1))
                seen = query[starts]
                best[seen] = np.maximum(best[seen], np.maximum.reduceat(like, starts))
                alike[seen] += np.diff(starts, append=len(query))
        nearest = np.sqrt(np.maximum(2 - 2 * best, 0))
        for i, (query, row, like) in enumerate(out):
            useful = alike[query] <= ORDINARY
            query, row, dist = query[useful], row[useful], np.sqrt(np.maximum(2 - 2 * like[useful], 0))
            out[i] = query, row, dist, (dist <= FAR) & (dist * RATIO <= nearest[query])
        return out


def _shares(counts, most):
    """모두 합쳐 most개가 되게 고르게 나눠요. 적게 가진 쪽이 남긴 몫은 많이 가진 쪽이 써요."""
    out, left = [0] * len(counts), most
    for k, i in enumerate(sorted(range(len(counts)), key=lambda i: counts[i])):
        out[i] = min(counts[i], left // (len(counts) - k))
        left -= out[i]
    return out


class _Pairs:
    """등록 사진 하나와 그림 사이의 닮은 짝 전부. 자리를 하나 세우면 거기에 맞는 짝을 골라 줘요."""

    def __init__(self, view, query, row, scene, free):
        self.view, self.query, self.row, self.scene = view, query, row, scene
        self.points, self.frames = scene.keys[:2]
        self.free = free.copy()         # 아직 어느 물건에도 쓰지 않은 그림 특징점
        self.p, self.q = view.points[row], self.points[query]

    def agreeing(self, H):
        """자리, 크기, 방향이 모두 H와 맞는 짝의 번호"""
        J = _slope(self.view, H)
        d = apply(H, self.p) - self.q
        fit = np.flatnonzero(((d * d).sum(1) < _reach(self.view, J) ** 2) & self.free[self.query])
        size, turn = _size_turn(np.linalg.inv(J) @ self.frames[self.query[fit]][:, :, :2] @ self.view.frames[self.row[fit]][:, :, :2])
        return fit[(np.abs(size) < GROW) & (np.cos(turn) > TURN)]

    def count(self, fit, H):
        """맞는 특징점 수. 등록 사진에서든 그림에서든 같은 곳은 하나로 세요."""
        cells = np.floor(self.q[fit] / _reach(self.view, _slope(self.view, H)))
        return min(len(np.unique(self.view.places[self.row[fit]])), len(np.unique(cells, axis=0)))


def _locate(pairs, dist, clear):
    """등록 사진 하나가 있는 자리를 모두. [(변환, 점수들)]"""
    view, query, row, dist = pairs.view, pairs.query[clear], pairs.row[clear], dist[clear]
    # 한 특징점이 같은 곳의 여러 눕힌 모습과 닮았으면 가장 가까운 하나만 남겨요.
    order = np.argsort(dist, kind="stable")
    key = query * (len(view.points) + 1) + view.places[row]
    order = order[np.sort(np.unique(key[order], return_index=True)[1])]
    same = np.bincount(query[order])[query[order]]
    order, same = order[same <= COMMON], same[same <= COMMON]
    order = order[np.argsort(same, kind="stable")[:VOTERS]]     # 뚜렷한 것부터, 그 안에서는 가까운 것부터
    query, row = query[order], row[order]
    share = 1 / np.bincount(query)[query]
    p, q = view.points[row], pairs.points[query]
    M = _compose(pairs.frames[query], view.frames[row])
    size, turn = _size_turn(M)

    found, left = [], pairs.free[query]
    while True:         # 하나라도 찾았으면 남은 짝으로 한 번 더 봐요.
        before = len(found)
        _round(pairs, p, q, share, M, size, turn, left, found)
        if len(found) == before:
            return found


def _round(pairs, p, q, share, M, size, turn, left, found):
    """표를 많이 받은 자리부터 확인해서 found에 넣고, 쓴 짝은 left에서 지워요."""
    view, seeds = pairs.view, np.flatnonzero(left)[:SEEDS]
    if share[left].sum() < LEAST:
        return
    # 물건마다 표를 4만 번씩 견주므로 float32로, 각도 차이의 cos는 곱셈만으로 구해요.
    poses, to, way = (np.asarray(v, np.float32) for v in (M[seeds], q, np.stack([np.cos(turn), np.sin(turn)], 1)))
    guess = poses[:, :, :2].reshape(-1, 2) @ p.T.astype(np.float32) + poses[:, :, 2].reshape(-1, 1)
    off = (guess[0::2] - to[:, 0]) ** 2 + (guess[1::2] - to[:, 1]) ** 2
    agree = ((off < (LOOSE * view.size) ** 2 * np.exp(2 * size[seeds], dtype=np.float32)[:, None])
             & (np.abs(size[seeds][:, None] - size) < GROW) & (way[seeds] @ way.T > TURN)).astype(np.float32)
    fails = 0
    while fails < TRIES:
        votes = agree @ (share * left).astype(np.float32) * left[seeds]
        best = int(np.argmax(votes))
        if votes[best] < LEAST:
            break
        group = (agree[best] > 0) & left
        H = _fit(view, p, q, group, left, M[seeds[best]])
        near = H is not None and _sane(view, H) and np.linalg.norm(apply(H, p[left]) - q[left], axis=1) < _reach(view, _slope(view, H))
        H, scores = _check(pairs, H) if np.count_nonzero(near) >= FEW else (H, dict(score=0.0))
        if scores["score"] >= WORTH:
            found.append((H, dict(scores, votes=float(votes[best]))))
            corners = apply(H, view.corners)
            left &= ~_inside(corners, q)
            pairs.free &= ~_inside(corners, pairs.points)
        else:
            fails += 1
        left &= ~group


def _check(pairs, H):
    """그 자리에 맞는 짝을 더 모아 변환을 다듬고, 특징점과 그림으로 확인해요. (변환, 점수들)"""
    view, fit = pairs.view, pairs.agreeing(H)
    if len(fit) >= FEW:
        J, all_ = _slope(view, H), np.ones(len(fit), bool)
        better = _fit(view, pairs.p[fit], pairs.q[fit], all_, all_, np.column_stack([J, apply(H, view.middle[None])[0] - J @ view.middle]))
        if better is not None and _sane(view, better):
            again = pairs.agreeing(better)
            if len(again) >= len(fit):
                H, fit = better, again
    n = pairs.count(fit, H)
    if n < FEW:
        return H, dict(score=0.0)
    (seen, ncc, other, tint), alike = view.compare(pairs.scene.image, H)
    spread = pairs.p[fit] - pairs.p[fit].mean(0)
    width = float(np.sqrt(max(np.linalg.eigvalsh(spread.T @ spread / len(fit))[0], 0)) / view.size)
    detail = 1.0
    if _score(n, width, seen, ncc, other, tint) >= WORTH:
        # 좌우가 비슷한 물건이 거울에 비치면 자리까지 맞아요. 등록 사진을 뒤집었을 때 더 닮으면 거울상이에요.
        mirrored = view.compare(pairs.scene.image, H @ [[-1, 0, 2 * view.middle[0]], [0, 1, 0], [0, 0, 1]])[0][0] > seen
        detail = 0.0 if mirrored else pairs.scene.detail(view, H, alike) or 0.0         # 특징점은 맞는데 닮은 곳에는 하나도 없으면 우연이에요.
    return H, dict(score=_score(n, width, seen, ncc, other, tint, detail), inliers=float(n), width=width, seen=seen, ncc=ncc, other=other, tint=tint, detail=detail)


def _slope(view, H):
    """물건 한가운데에서 H의 기울기 (2, 2)"""
    H = H / (view.middle @ H[2, :2] + H[2, 2])
    return H[:2, :2] - np.outer(apply(H, view.middle[None])[0], H[2, :2])


def _reach(view, J):
    """특징점이 어긋나도 되는 거리 (찾는 그림의 px)"""
    return max(2.0, view.size * INLIER * np.sqrt((J * J).sum() / 2))


def _size_turn(M):
    """변환마다 (크기의 로그, 돌아간 각도)"""
    a, b, c, d = M[..., 0, 0], M[..., 0, 1], M[..., 1, 0], M[..., 1, 1]
    return np.log(np.maximum(np.abs(a * d - b * c), 1e-12)) / 2, np.arctan2(c - b, a + d)


def _compose(S, F):
    """S(2x3) 다음에 F(2x3)를 붙여요."""
    out = S[:, :, :2] @ F
    out[:, :, 2] += S[:, :, 2]
    return out


def _inside(polygon, q):
    """점 q가 볼록한 polygon 안에 있는지"""
    a, b = polygon, np.roll(polygon, -1, 0)
    e = b - a
    side = e[:, None, 0] * (q[None, :, 1] - a[:, None, 1]) - e[:, None, 1] * (q[None, :, 0] - a[:, None, 0])
    return (side >= 0).all(0) | (side <= 0).all(0)


def _fit(view, p, q, group, left, start):
    """찬성한 짝에서 시작해 평면 변환을 점점 엄하게 다시 구해요. 짝이 모자라면 None"""
    half = view.size / 2
    scale = np.sqrt(abs(np.linalg.det(start[:, :2]))) * half
    center = start[:, :2] @ view.middle + start[:, 2]
    a, b = (p - view.middle) / half, (q - center) / scale       # 물건 크기의 절반이 1
    pixel = 2.0 / scale
    x, y, u, v = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
    one, zero = np.ones(len(a)), np.zeros(len(a))
    rows = np.stack([np.stack([x, y, one, zero, zero, zero, -x * u, -y * u], 1), np.stack([zero, zero, zero, x, y, one, -x * v, -y * v], 1)], 1)
    A = start[:, :2] * half / scale
    first = np.array([*A[0], 0, *A[1], 0, 0, 0])
    use, H = group, None
    weight = group.astype(float)
    for radius in (0.2, 0.12, 0.08, 0.05, 0.05, 0.05):
        w = np.sqrt(weight[use])[:, None]
        if len(w) < 3:
            return None
        J = (rows[use] * w[..., None]).reshape(-1, 8)
        t = (b[use] * w).ravel()
        J, t = np.vstack([J, np.diag(PULL)]), np.concatenate([t, PULL * first])
        h = np.linalg.solve(J.T @ J, J.T @ t)
        H = np.append(h, 1).reshape(3, 3)
        z = np.maximum(a @ H[2, :2] + 1, 0.2)       # 0에 가까우면 점이 끝없이 멀어져요.
        r = np.linalg.norm((a @ H[:2, :2].T + H[:2, 2]) / z[:, None] - b, axis=1)
        radius = max(radius, pixel)
        use = left & (r < radius)
        weight = (1 - (r / radius) ** 2).clip(0) ** 2
    to_unit = np.array([[1 / half, 0, -view.middle[0] / half], [0, 1 / half, -view.middle[1] / half], [0, 0, 1]])
    return np.array([[scale, 0, center[0]], [0, scale, center[1]], [0, 0, 1]]) @ H @ to_unit


def _sane(view, H):
    """카메라로 볼 수 있는 변환인가. 뒤집힘, 심한 원근, 지나친 눕힘과 크기를 걸러요."""
    z = view.corners @ H[2, :2] + H[2, 2]
    if z.min() <= 0 or z.max() / z.min() > 2.5:
        return False
    J = _slope(view, H)
    big, little = np.linalg.svd(J, compute_uv=False)
    return np.linalg.det(J) > 0 and big / max(little, 1e-9) < 4.5 and 0.1 < np.sqrt(big * little) < 12


def _ramp(x, lo, hi):
    """lo에서 0, hi에서 1"""
    return float(np.clip((x - lo) / (hi - lo), 0, 1))


def _score(n, width, seen, ncc, other, tint, detail=1.0):
    """그림이 닮은 정도와 맞는 특징점, 두 증거를 더해요. 합이 1이면 0.5점이에요. 뚜렷한 특징점이 제자리에 없으면 둘 다 믿지 않아요."""
    looks = seen * _ramp(ncc, CHANCE, CHANCE + 0.2) * min(n / ENOUGH, 1.0) / PASS
    points = max(n - CHANCE_POINTS, 0) / (SURE_POINTS - CHANCE_POINTS) * _ramp(width, LINE, PATCH)
    more = min(max(n - SURE_POINTS, 0) * MORE_SEEN, MOST_SEEN - CHANCE_SEEN)
    points = min(points, MOST) * _ramp(seen, CHANCE_SEEN + more, SURE_SEEN + more) * _ramp(-other, -OTHER_MOST, -OTHER_OK) * _ramp(-tint, -TINT_MOST, -TINT_OK)
    clean = MORE_DETAIL * _ramp(ncc, CLEAN, CLEANER)
    return float(1 - 0.5 ** ((looks + points) * _ramp(detail, WRONG_DETAIL + clean, RIGHT_DETAIL + clean)))
