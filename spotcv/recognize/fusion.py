"""후보들을 물건 하나에 답 하나로 합쳐요. 같은 자리를 여러 사진과 두 엔진이 저마다 조금씩 다르게 말하거든요."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .base import Candidate, View

SAME_PLACE = 0.3        # 두 후보의 둘레가 이만큼 겹치면(IoU) 같은 자리예요.
INSIDE = 0.7            # 이만큼이 더 뚜렷한 답 안에 들어 있으면 그 답의 일부를 잘못 본 거예요.
CLOSE = 0.08            # 같은 자리에 다른 이름이 이 차이 안으로 따라오면 보류해요.
SIDE = 100              # 겹침을 잴 때 그리는 그림의 긴 변


@dataclass
class Place:
    """한 자리의 답"""
    label: str
    score: float
    candidate: Candidate        # 둘레를 가져올 후보
    polygon: np.ndarray
    maybe: list = field(default_factory=list)       # 비슷하게 맞는 이름들. 비어 있으면 확실해요.


def gather(candidates: list[Candidate], things: dict[str, list[View]], recolored: list[Candidate] = ()) -> list[Place]:
    """점수가 높은 후보부터 자리를 정하고, 같은 자리의 후보를 거기에 모아요. 나란히 놓인 같은 물건 둘은 둘로 남아요.

    recolored: 무늬는 맞지만 색이 달라서 탈락한 후보. 무늬가 훨씬 덜 맞는 다른 이름만 남았다면,
    그 자리에 있는 것은 등록하지 않은 형제 제품이에요. 비슷하게 맞는 이름이 남았다면 색까지 맞는 그것이 답이에요.
    """
    others = [(c, c.polygon(things[c.label][c.view])) for c in recolored]
    rest = sorted(((c, c.polygon(things[c.label][c.view])) for c in candidates), key=lambda x: -x[0].score)
    out, done = [], []
    while rest:
        best = rest[0][1]
        joined = [i == 0 or _overlap(p, best) for i, (_, p) in enumerate(rest)]
        group = [x for x, j in zip(rest, joined) if j]
        place = _answer(group, things)
        done += [place.polygon, best]
        names = {c.label for c, _ in group}
        if not any(c.label not in names and c.score > place.score + CLOSE and _overlap(p, best) for c, p in others):
            out.append(place)
        rest = [x for x, j in zip(rest, joined) if not j and _hidden(x[1], done) < INSIDE]
    return out


def _answer(group, things):
    by_label: dict[str, list] = {}
    for c, p in group:
        by_label.setdefault(c.label, []).append((c, p))
    ranked = sorted(((_joint([c for c, _ in rows]), label) for label, rows in by_label.items()), key=lambda x: -x[0])
    score, label = ranked[0]
    candidate, polygon = max(by_label[label], key=lambda x: x[0].score / _tilt(x[0].matrix, things[label][x[0].view]) ** 2)
    maybe = [label, ranked[1][1]] if len(ranked) > 1 and score - ranked[1][0] < CLOSE else []
    return Place(label, score, candidate, polygon, maybe)


def _joint(candidates):
    """한 이름의 후보들을 합친 점수. 서로 다른 엔진이 같은 말을 하면 더 믿어요. 사진끼리는 서로 닮아서 여럿이 찬성해도 더 믿지 않아요."""
    miss = 1.0
    for source in {c.source for c in candidates}:
        miss *= 1 - max(c.score for c in candidates if c.source == source)
    return 1 - miss


def _tilt(matrix, view):
    """등록한 사진에 견줘 한쪽으로 얼마나 눌렸는지(1 이상). 물건은 입체라서 비슷한 쪽에서 찍은 사진일수록 둘레가 잘 맞아요."""
    x, y = view.outline.mean(axis=0)
    M = matrix / (matrix[2] @ (x, y, 1))
    slope = M[:2, :2] - np.outer(M[:2] @ (x, y, 1), M[2, :2])
    wide, narrow = np.linalg.svd(slope, compute_uv=False)
    return wide / max(narrow, 1e-9)


def _paint(polygons, lo, k, size):
    out = np.zeros(size, np.uint8)
    for p in polygons:
        cv2.fillPoly(out, [np.rint(np.clip((p - lo) * k, -4 * SIDE, 5 * SIDE)).astype(np.int32)], 1)
    return out


def _overlap(p, q):
    """두 둘레가 같은 자리인지"""
    both = np.concatenate([p, q])
    lo = both.min(axis=0)
    k = SIDE / max(float((both.max(axis=0) - lo).max()), 1.0)
    a, b = (_paint([x], lo, k, (SIDE + 2, SIDE + 2)) for x in (p, q))
    return int((a & b).sum()) > SAME_PLACE * int((a | b).sum())


def _hidden(p, others):
    """p의 넓이에서 others가 덮은 비율"""
    lo = p.min(axis=0)
    k = SIDE / max(float((p.max(axis=0) - lo).max()), 1.0)
    own, cover = _paint([p], lo, k, (SIDE + 2, SIDE + 2)), _paint(others, lo, k, (SIDE + 2, SIDE + 2))
    return int((own & cover).sum()) / max(int(own.sum()), 1)
