"""윤곽 엔진. 무늬 없는 물건을 둘레 모양, 안쪽의 뚜렷한 선, 색으로 찾아요.

  1. 그림을 조각으로 나눠요. 색이 고른 조각을 너그러움을 달리해 여러 번 얻고, "물건에 있는 색"으로 칠해 본 조각도 얻어요.
  2. 조각의 둘레를 등록한 물건의 둘레와 견줘 자세를 어림해요 (contour_shape.py).
     통째로 보이면 모멘트로 기울기까지 풀고, 가려지거나 붙어 있으면 둘레의 토막끼리 맞춰요.
  3. 어림한 자세를 가장자리와 색으로 추려서, 둘레 점마다 진짜 가장자리를 찾아 맞춰요 (contour_fit.py).
  4. 둘레가 얼마나 맞는지, 안쪽 색이 맞는지, 모양이 얼마나 뚜렷한지로 점수를 매겨요.

조각은 그림 하나에 한 번만 나누고, 2~4는 등록한 사진 모두를 한꺼번에 계산해요. 다듬을 자세의 수도 그림마다 정해져 있어서
등록을 늘려도 시간이 조금씩만 늘어요.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..image import fit_within
from .base import Candidate, Engine
from .contour_fit import COVER, FLAT, LOOSE_FLAT, LOOSE_TILTED, TILTED, Bank, Loose, grain, judge, project, refine, sane, turned
from .contour_model import LEAST_REGION, OUTLINE_N, gain_and_cast, gradient, learn, lit, regions, same
from .contour_shape import MODEL_PIECES, SCENE_PIECES, outer, piece_poses, shapes, smooth, whole_poses

WORK_SIDE = 960             # 이보다 큰 그림은 줄여서 봐요.
SEG_SIDE = 640              # 조각을 나눌 때의 긴 변
BINS = 8                    # 가장자리 방향을 나누는 칸 수 (180도를)
FAR = 30                    # 가장자리가 이보다 멀면 (px) 없는 것과 같아요.
STRICT_ALIKE, LOOSE_ALIKE = 0.955, 0.9      # 통째로 견줄 때 바라는 비슷함. 앞은 붙거나 떨어진 조각이 조금 있어도 되는 정도, 뒤는 입체를 돌려 봐서 달라지는 정도
MOST_SEEN = 25              # 등록한 조각 하나와 견줄 조각 수. 색이 가까운 것부터예요.
LEAST_PAINT = 60            # 이보다 작게 칠해진 곳은 모양을 알 수 없어요 (칠한 그림에서 px²).
MOST_PAINTS = 5             # 칠할 때마다 볼 조각의 수
SAME_PAINT = 0.4            # 색이 이만큼 겹치는(IoU) 같은 물건의 사진들은 한 번만 칠해요.
ROUGH_KEEP, ROUGH_BUDGET = 30, 2400     # 점을 듬성듬성 봐서 추릴 때 남길 자세 수: 등록한 사진마다 적어도, 그리고 모두 합쳐 이만큼
KEEP = 10                   # 등록한 사진마다 다듬을 자세 수. 등록한 사진이 적으면 남는 몫만큼 더 봐요.
EACH_PLACE = 6              # 한 자리에서 먼저 고를 자세 수. 같은 물건이 여럿일 때 뚜렷한 하나의 비슷한 자세들이 다른 것의 몫까지 차지하지 않게 해요.
STRICT_BUDGET, LOOSE_BUDGET = 60, 90        # 그림 하나에서 다듬을 자세 수. 등록한 사진 모두가 나눠 써요.
HALFWAY = 30                # 엄격한 길에서 두 번 다듬어 본 뒤 끝까지 다듬을 자세 수
LEAST_WORTH = 0.12          # 다듬어 볼 만한 자세의 그럴듯함
LEAST_SCORE = 0.2           # 이만도 못한 후보는 알리지 않아요.
SAME_PLACE = 0.35           # 이만큼 겹치면 같은 자리예요.


class ContourEngine(Engine):
    """무늬 없는 물건을 찾아요. 네모난 종이처럼 둘레가 흔한 물건은 색과 안쪽 선이 함께 맞아야 해요."""

    def __init__(self):
        self._models = []

    def fit(self, things):
        """물건이 너무 작아 둘레를 알 수 없는 View는 건너뛰어요."""
        self._models = [m for label, views in things.items() for i, v in enumerate(views) for m in [learn(label, i, v)] if m is not None]
        if not self._models:
            return
        self._bank = Bank(self._models)
        # 견줄 둘레마다: 누구의 것인지, 무슨 색인지(정하지 않았으면 nan), 몇 번째 물감으로 칠해 찾을지(-1이면 칠하지 않아요)
        lines, whose, colors, paints, palettes = [], [], [], [], []
        first = {}
        for i, m in enumerate(self._models):
            mine = first.setdefault(m.label, len(palettes))
            rows = [(line, color, m.palette if color is None else None) for line, color in m.outlines] + [(line, None, p) for p, line in m.halves]
            for j, (line, color, palette) in enumerate(rows):
                lines.append(line)
                whose.append(i)
                # 반쪽 둘레는 칠해서만 찾아요. 색을 -1로 적어 배경의 구멍과 견주지 않게 해요.
                colors.append(color if color is not None else [np.nan if j == 0 else -1] * 3)
                paints.append(-1 if palette is None or not m.solid else _paint_number(palette, palettes, mine))
        self._known, kept = shapes(lines, *MODEL_PIECES)
        self._whose, self._colors, self._paints = np.array(whose)[kept], np.array(colors, np.float32)[kept], np.array(paints)[kept]
        self._whole = np.isnan(self._colors[:, 0])
        self._palettes = palettes

    def find(self, bgr):
        if not self._models or min(bgr.shape[:2]) < 16:
            return []
        work, _ = fit_within(bgr, WORK_SIDE)
        small, _ = fit_within(work, SEG_SIDE)
        calm = cv2.medianBlur(small, 5)
        field, loose = _EdgeField(calm), Loose(work)
        seen, colors, plain, painted = self._scene(calm, loose)
        up = _bigger(small, work)
        guesses = [(who, up @ H) for who, H in (self._guess_plain(seen, colors, plain, field), self._guess_painted(seen, painted, field, loose))]
        rows = self._confirm(*guesses, work, loose)
        return self._candidates(rows, _bigger(work, bgr))

    # ---------------------------------------------------------------- 조각
    def _scene(self, calm, loose):
        """그림에서 얻은 둘레들. (Shapes, 색, 견줘 볼 (known, seen) 짝, 칠한 조각끼리 견줘 볼 짝)"""
        lines, colors, pairs, none = [], [], [], np.full(3, np.nan, np.float32)

        def add(line, color, wanted):
            lines.append(line); colors.append(color); pairs.append(wanted)

        found = regions(calm)
        near = self._near(np.array([c for _, _, c in found], np.float32).reshape(-1, 3))
        for (piece, corner, color), wanted in zip(found, near.T):
            line = outer(piece, corner) if wanted.any() else None
            if line is not None:
                add(line, color, wanted)
            # 배경에 뚫린 구멍은 색이 여러 가지인 물건의 둘레예요.
            if cv2.countNonZero(piece) > 0.1 * calm.shape[0] * calm.shape[1]:
                holes, tree = cv2.findContours(piece, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[-2:]
                for c, t in zip(holes, tree[0] if len(holes) else ()):
                    if t[3] >= 0 and cv2.contourArea(c) > 2 * LEAST_REGION:
                        add(smooth(c.reshape(-1, 2)[::-1] + np.array(corner), 1.2), none, self._whole)
        plain = len(lines)
        for i, palette in enumerate(self._palettes):
            for line in _painted(palette[loose.tone], calm.shape):
                add(line, none, self._paints == i)
        seen, kept = shapes(lines, *SCENE_PIECES)
        k, s = np.nonzero(np.array(pairs, bool).reshape(-1, len(self._known)).T[:, kept])
        pairs, colors = np.stack([k, s], 1), np.array(colors, np.float32).reshape(-1, 3)[kept]
        return seen, colors, pairs[kept[s] < plain], pairs[kept[s] >= plain]

    def _near(self, colors):
        """등록한 조각마다 색이 가까운 조각 MOST_SEEN개인지 (known, 조각). 조명만 달라져서 생길 수 있는 차이여야 해요."""
        out = np.zeros((len(self._colors), len(colors)), bool)
        rows = np.flatnonzero(self._colors[:, 0] >= 0)
        if len(rows) and len(colors):
            gain, cast = gain_and_cast(colors[None], self._colors[rows, None])
            far = np.where(lit(gain, cast), cast + 0.3 * np.abs(np.log(gain)), np.inf)
            most = np.partition(far, MOST_SEEN - 1, axis=1)[:, MOST_SEEN - 1:MOST_SEEN] if far.shape[1] > MOST_SEEN else np.inf
            out[rows] = np.isfinite(far) & (far <= most)
        return out

    # ---------------------------------------------------------------- 자세 어림
    def _guess_plain(self, seen, colors, pairs, field):
        """색이 고른 조각과 배경의 구멍에서 어림한 자세 (who, H)"""
        who, H, which = self._poses(seen, pairs, STRICT_ALIKE, field)
        k, s = pairs[which].T
        tint = np.where(self._whole[k, None], 1, (colors[s] + 1) / (self._colors[k] + 1))
        worth = field.edges(self._bank, who, H, 2) * (0.25 + 0.75 * field.color(self._bank, who, H, tint))
        good = self._apart(who, H, worth, STRICT_BUDGET)
        return who[good], H[good]

    def _guess_painted(self, seen, pairs, field, loose):
        """물건의 색으로 칠한 조각에서 어림한 자세 (who, H)"""
        who, H, _ = self._poses(seen, pairs, LOOSE_ALIKE, field)
        inside, around = loose.color(self._bank, who, H, field.shape, 2)
        worth = field.edges(self._bank, who, H, 2) * (0.2 + np.maximum(inside - around, 0))
        good = self._apart(who, H, worth, LOOSE_BUDGET)
        return who[good], H[good]

    def _poses(self, seen, pairs, alike, field):
        """둘레의 짝마다 어림한 자세 가운데 가장자리 위에 있는 것. (누구, 자세, 몇 번째 짝)"""
        found = [whole_poses(self._known, seen, pairs, alike), piece_poses(self._known, seen, pairs)]
        H, which = (np.concatenate(v) for v in zip(*found))
        who = self._whose[pairs[which, 0]]
        ok = sane(H, self._bank.size[who], max(field.shape))
        who, H, which = who[ok], H[ok], which[ok]
        worth = field.edges(self._bank, who, H, 8)
        good = _best_each(who, worth + 2 * (_turn_in_place(self._bank, who, H, worth) < EACH_PLACE), max(ROUGH_KEEP, ROUGH_BUDGET // len(self._models)))
        return who[good], H[good], which[good]

    def _apart(self, who, H, worth, most):
        """worth가 높은 것부터 most개의 차례. 한 물건에서는 비슷한 자세를 빼고, 자리마다 고르게 골라요."""
        reach = np.sqrt(np.abs(np.linalg.det(H[:, :2, :2])))[:, None]
        flat = H[:, :2].reshape(-1, 6) / reach
        each, out, kept = max(KEEP, most // len(self._models)), [], {}
        for i in np.lexsort((-worth, _turn_in_place(self._bank, who, H, worth) >= EACH_PLACE)):
            if len(out) >= most:
                break
            mine = kept.setdefault(int(who[i]), [])
            if worth[i] >= LEAST_WORTH and len(mine) < each and (not mine or np.abs(H[mine, :2].reshape(-1, 6) / reach[i] - flat[i]).max(1).min() > 0.12):
                mine.append(i)
                out.append(i)
        return np.array(out, int)

    # ---------------------------------------------------------------- 확인
    def _confirm(self, plain, painted, work, loose):
        """자세를 다듬고 두 길로 점수를 매겨 [(점수, 누구, 자세, 이유)]를 돌려줘요."""
        bank, rows = self._bank, []

        def sound(*parts):
            who, H = (np.concatenate(v) for v in zip(*parts))
            ok = sane(H, bank.size[who], max(work.shape))
            return who[ok], H[ok]

        if len(plain[0]):
            soft = cv2.GaussianBlur(work, (0, 0), 1.2)
            flat = refine(bank, *plain, soft, FLAT, HALFWAY)
            plain = sound(flat, refine(bank, *flat, soft, TILTED))
            if len(plain[0]):
                rows += _rows(*plain, *judge(bank, *plain, soft, grain(work)))
        if len(painted[0]):
            flat = loose.settle(bank, *painted, LOOSE_FLAT)
            painted = sound(flat, loose.settle(bank, *flat, LOOSE_TILTED))
        who, H = sound(plain, painted)
        who, H = who[bank.solid[who]], H[bank.solid[who]]
        if len(who):
            rows += _rows(who, H, *loose.weigh(bank, who, H))
        return rows

    def _candidates(self, rows, up):
        """점수가 높은 것부터. 같은 가장자리를 두 번 쓰지 않게, 한 이름은 겹친 자리에 하나만"""
        kept, out = {}, []
        for score, who, H, why in sorted(rows, key=lambda r: -r[0]):
            if score < LEAST_SCORE:
                break
            m = self._models[who]
            hull = cv2.convexHull(np.stack(project(H[None], self._bank.points[who, None, :OUTLINE_N]), -1)[0].astype(np.float32))
            others = kept.setdefault(m.label, [])
            if any(_overlap(hull, other) > SAME_PLACE for other in others):
                continue
            others.append(hull)
            M = up @ H @ m.norm
            out.append(Candidate(m.label, m.view, score, M / M[2, 2], "contour", why))
        return out


class _EdgeField:
    """방향마다 가장 가까운 가장자리까지의 거리. 어림한 자세 수천 개를 한꺼번에 추려요."""

    def __init__(self, calm):
        self.image, self.shape = calm.astype(np.float32), calm.shape[:2]
        dx, dy = gradient(calm)
        edge = cv2.Canny(dx, dy, 30, 70, L2gradient=True) > 0
        way = np.arctan2(dy[edge].astype(np.float32), dx[edge]) % np.pi / np.pi * BINS
        ys, xs = np.nonzero(edge)
        # 거리는 가로세로를 반으로 줄여 재요. 어림을 추리는 데는 충분하고 네 배 빨라요.
        ys, xs = ys // 2, xs // 2
        self.far = np.full((BINS, (self.shape[0] + 1) // 2, (self.shape[1] + 1) // 2), FAR, np.float32)
        for b in range(BINS):
            near = np.flatnonzero(np.abs((way - b - 0.5 + BINS / 2) % BINS - BINS / 2) < 0.95)          # 22.5도 칸에 양쪽 10도쯤 겹쳐요.
            if len(near):
                blank = np.ones(self.far.shape[1:], np.uint8)
                blank[ys[near], xs[near]] = 0
                self.far[b] = np.minimum(2 * cv2.distanceTransform(blank, cv2.DIST_L2, 3), FAR)

    def _pixels(self, H, points):
        """(점이 있는 줄, 칸, 화면 안인지)"""
        h, w = self.shape
        x, y = project(H, points)
        inside = (x > -0.5) & (y > -0.5) & (x < w - 0.5) & (y < h - 0.5)
        return np.rint(np.clip(y, 0, h - 1)).astype(np.int32), np.rint(np.clip(x, 0, w - 1)).astype(np.int32), inside

    def edges(self, bank, who, H, step):
        """둘레가 가장자리 위에 있는 정도 0~1. 둘레 점을 step 개마다 하나씩 봐요."""
        yi, xi, inside = self._pixels(H, bank.points[who, :OUTLINE_N:step])
        nx, ny = turned(H, bank.normals[who, :OUTLINE_N:step])
        b = np.minimum((np.arctan2(ny, nx) % np.pi * (BINS / np.pi)).astype(np.intp), BINS - 1)
        reach = 2 + 0.02 * bank.size[who] * np.sqrt(np.abs(np.linalg.det(H[:, :2, :2])))
        return np.exp(-(np.where(inside, self.far[b, yi // 2, xi // 2], FAR) / reach[:, None]) ** 2).mean(1)

    def color(self, bank, who, H, tint):
        """안쪽 색이 tint로 물든 등록한 색과 같은 비율"""
        yi, xi, _ = self._pixels(H, bank.grid[who, ::3])
        return same(self.image[yi, xi], np.minimum(bank.grid_colors[who, ::3] * tint[:, None], 255), 1.3).mean(1)


def _paint_number(palette, palettes, first):
    """palettes[first:] 가운데 색이 비슷한 것의 차례. 없으면 더해요."""
    mine = palette <= COVER[-1]
    for i in range(first, len(palettes)):
        other = palettes[i] <= COVER[-1]
        if (mine & other).sum() >= SAME_PAINT * (mine | other).sum():
            return i
    palettes.append(palette)
    return len(palettes) - 1


def _painted(cover, shape):
    """물건 색으로 칠해진 조각들의 둘레 (크기가 shape인 그림의 px)"""
    out, seen, scale, box = [], [], np.array(shape[1::-1]) / cover.shape[::-1], np.ones((3, 3), np.uint8)
    for level in COVER:
        mask = cv2.morphologyEx(cv2.morphologyEx((cover <= level).astype(np.uint8), cv2.MORPH_OPEN, box), cv2.MORPH_CLOSE, box)
        found = cv2.findContours(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
        area = np.array([cv2.contourArea(c) for c in found])
        for i in np.argsort(-area, kind="stable")[:MOST_PAINTS]:
            key = np.array([*cv2.boundingRect(found[i]), area[i] ** 0.5])
            if area[i] >= LEAST_PAINT and len(found[i]) >= 24 and not any(np.abs(key - k).max() <= 1.5 for k in seen):       # 넓게 칠해도 그대로인 조각은 한 번만
                seen.append(key)
                out.append((smooth(found[i].reshape(-1, 2) - 1.0, 1.0) + 0.5) * scale - 0.5)
    return out


def _bigger(small, large):
    """줄인 그림의 px를 원래 그림의 px로 옮기는 3x3"""
    sx, sy = large.shape[1] / small.shape[1], large.shape[0] / small.shape[0]
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])


def _rows(who, H, score, why):
    return [(float(score[i]), who[i], H[i], {k: float(v[i]) for k, v in why.items()}) for i in range(len(who))]


def _overlap(p, q):
    """두 볼록한 둘레가 겹치는 넓이를 작은 쪽 넓이로 나눈 값"""
    return cv2.intersectConvexConvex(p, q)[0] / max(min(cv2.contourArea(p), cv2.contourArea(q)), 1e-6)


def _best_each(who, worth, most):
    """who마다 worth가 높은 것 most개씩의 차례"""
    order = np.lexsort((-worth, who))
    first = np.searchsorted(who[order], who[order])
    return order[np.arange(len(order)) - first < most]


def _turn_in_place(bank, who, H, worth):
    """같은 물건이 같은 자리에 있다는 자세들 가운데 worth로 몇 번째인지 (0부터). 자리는 물건 크기의 절반쯤 되는 칸이에요."""
    step = np.round(np.log2(0.5 * bank.size[who] * np.sqrt(np.abs(np.linalg.det(H[:, :2, :2]))) + 1e-9))
    cells = np.column_stack([who, step, np.floor(H[:, :2, 2] / 2.0 ** step[:, None])])
    _, place = np.unique(cells, axis=0, return_inverse=True)
    order = np.lexsort((-worth, place := place.ravel()))
    first = np.searchsorted(place[order], place[order])
    out = np.empty(len(order), int)
    out[order] = np.arange(len(order)) - first
    return out
