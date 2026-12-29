"""성적 매기기: 찾은 것을 정답과 견줘 정밀도, 재현율, AP를 내요. 추적은 번호가 바뀐 수, MOTA, IDF1을 내요.

    report = evaluate([recognizer.detect(p) for p in pictures], truths)
    print(report)                   # 이름마다 한 줄인 표
    report.precision, report.recall, report.mean_ap

정답(truth)도 Detection이에요. Detection.from_box("컵", 1, (x, y, w, h))로 만들면 돼요.
잴 것이 없는 값(찾은 것이 없을 때의 정밀도 등)은 0이 아니라 None이에요.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

import numpy as np

from .track import assign
from .types import Detection

__all__ = ["polygon_iou", "Score", "Report", "evaluate", "TrackingReport", "tracking_report"]

SWEEP = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))      # COCO에서 쓰는 0.5, 0.55, ... 0.95
EPS = 1e-6              # 좌표가 float32라서, 딱 기준만큼 겹친 것이 반올림으로 떨어지지 않게
ROWS_AT_ONCE = 2_000_000    # 다각형을 층으로 나눠 잴 때 한 번에 다루는 칸 수. 메모리를 아껴요.


# ---------------------------------------------------------------- 겹침
def polygon_iou(p, q) -> float:
    """두 다각형이 겹치는 정도, 0~1. 오목해도 정확하고, 꼭짓점이 도는 방향은 상관없어요.

        polygon_iou([(0, 0), (10, 0), (10, 10), (0, 10)], detection)

    선이 스스로 엇갈린 다각형은 짝수-홀수 규칙(엇갈려 두 번 덮은 곳은 바깥)으로 봐요.
    """
    p, q = _polygon(p), _polygon(q)
    if (p.max(axis=0) <= q.min(axis=0)).any() or (q.max(axis=0) <= p.min(axis=0)).any():
        return 0.0
    origin = p.mean(axis=0)
    p, q = p - origin, q - origin
    # 꼭짓점과 교차점의 높이마다 가로로 자르면, 층 안에서는 변이 서로 만나지 않아서
    # 겹친 폭이 높이에 따라 곧게 변해요. 그래서 층 한가운데의 폭 x 층의 높이가 정확한 넓이예요.
    a, b = np.concatenate([p, q]), np.concatenate([np.roll(p, -1, axis=0), np.roll(q, -1, axis=0)])
    first = np.arange(len(a)) < len(p)
    slanted = a[:, 1] != b[:, 1]           # 가로로 누운 변은 넓이에 영향이 없어요.
    a, b, first = a[slanted], b[slanted], first[slanted]
    levels = np.unique(np.concatenate([a[:, 1], b[:, 1], _crossing_heights(a, b)]))
    middles, heights = (levels[1:] + levels[:-1]) / 2, np.diff(levels)
    lo, hi, slope = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1]), (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    both = either = 0.0
    for part in _chunks(len(middles), len(a)):
        y = middles[part]
        row, edge = np.nonzero((lo <= y[:, None]) & (y[:, None] < hi))
        count = np.bincount(row, minlength=len(y))
        # 층마다 만나는 변만 왼쪽으로 모아요. 빈칸은 inf라서 정렬하면 맨 뒤로 가요.
        slot = row, np.arange(len(row)) - (np.cumsum(count) - count)[row]
        x, side = np.full((len(y), count.max()), np.inf), np.zeros((len(y), count.max()), int)
        x[slot], side[slot] = a[edge, 0] + (y[row] - a[edge, 1]) * slope[edge], np.where(first[edge], 1, 2)
        order = np.argsort(x, axis=1, kind="stable")
        x, side = np.take_along_axis(x, order, 1), np.take_along_axis(side, order, 1)
        in_p, in_q = (np.cumsum(side == n, axis=1)[:, :-1] % 2 == 1 for n in (1, 2))
        width = np.diff(np.where(side > 0, x, 0.0), axis=1) * (side[:, 1:] > 0)
        both += heights[part] @ (width * (in_p & in_q)).sum(axis=1)
        either += heights[part] @ (width * (in_p | in_q)).sum(axis=1)
    return float(min(1.0, both / either)) if either > 0 else 0.0


def _crossing_heights(a, b):
    """변끼리 만나는 곳의 y"""
    lo, hi, found = np.minimum(a, b), np.maximum(a, b), []
    for part in _chunks(len(a), len(a)):
        near = (lo[part, None] <= hi).all(axis=2) & (lo <= hi[part, None]).all(axis=2)
        i, j = np.nonzero(near)
        i += part.start
        i, j = i[i < j], j[i < j]
        r, s, gap = b[i] - a[i], b[j] - a[j], a[j] - a[i]
        across = r[:, 0] * s[:, 1] - r[:, 1] * s[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):        # 나란한 변은 nan이나 inf가 되어 아래에서 빠져요.
            t = (gap[:, 0] * s[:, 1] - gap[:, 1] * s[:, 0]) / across
            u = (gap[:, 0] * r[:, 1] - gap[:, 1] * r[:, 0]) / across
        meet = (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
        found.append(a[i, 1][meet] + t[meet] * r[meet, 1])
    return np.concatenate(found) if found else np.empty(0)


def _chunks(rows, columns):
    step = max(1, ROWS_AT_ONCE // max(1, columns))
    return [slice(i, i + step) for i in range(0, rows, step)]


def _polygon(p):
    p = np.array(p.polygon if isinstance(p, Detection) else p, float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError("다각형은 (x, y)가 3개 이상이고 모두 유한한 수여야 해요")
    return p


def _overlaps(found, truth, polygon: bool) -> np.ndarray:
    """(찾은 수, 정답 수)의 IoU 표"""
    a, b = (np.array([d.box for d in many], float).reshape(-1, 4) for many in (found, truth))
    corner = np.maximum(a[:, None, :2], b[None, :, :2])
    side = np.minimum((a[:, :2] + a[:, 2:])[:, None], (b[:, :2] + b[:, 2:])[None]) - corner
    both = side.clip(0).prod(axis=2)
    table = both / np.maximum(a[:, 2:].prod(axis=1)[:, None] + b[:, 2:].prod(axis=1)[None] - both, 1e-12)
    if polygon:
        for i, j in zip(*np.nonzero(table)):
            table[i, j] = polygon_iou(found[i], truth[j])
    return table


# ---------------------------------------------------------------- 찾기 성적
@dataclass
class Score:
    """맞은 수와 틀린 수. 정밀도, 재현율, F1은 여기서 나와요."""
    tp: int = 0             # 맞게 찾은 수
    fp: int = 0             # 잘못 찾은 수(이름이 틀렸거나, 없는 것을 찾았거나, 하나를 두 번 찾음)
    fn: int = 0             # 놓친 수
    ap: float | None = None             # 이 이름의 AP. 정답이 없으면 None
    ap_sweep: float | None = None       # IoU 0.5~0.95의 평균 AP. sweep=True일 때만

    @property
    def truths(self) -> int:
        return self.tp + self.fn

    @property
    def precision(self) -> float | None:
        """찾았다고 한 것 가운데 맞은 비율"""
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float | None:
        """정답 가운데 찾은 비율"""
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float | None:
        return _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    def to_dict(self) -> dict:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "precision": _short(self.precision), "recall": _short(self.recall),
                "f1": _short(self.f1), "ap": _short(self.ap), "ap_sweep": _short(self.ap_sweep)}


@dataclass
class Report(Score):
    """evaluate()의 결과. 전체의 tp, precision 등은 바로, 이름별 값은 labels["컵"].recall처럼 꺼내요."""
    iou: float = 0.5
    pictures: int = 0
    labels: dict[str, Score] = field(default_factory=dict)
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)      # {"컵": {"책": 2}}: 컵을 책으로 2번 잘못 봄

    @property
    def mean_ap(self) -> float | None:
        """이름별 AP의 평균. 정답에 없는 이름은 빼요."""
        return self.ap

    @property
    def mean_ap_sweep(self) -> float | None:
        """IoU 0.5부터 0.95까지 잰 mean_ap의 평균. evaluate(..., sweep=True)일 때만"""
        return self.ap_sweep

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["mean_ap"], d["mean_ap_sweep"] = d.pop("ap"), d.pop("ap_sweep")
        return {"iou": self.iou, "pictures": self.pictures, **d, "labels": {k: s.to_dict() for k, s in self.labels.items()},
                "confusion": {k: dict(v) for k, v in self.confusion.items()}}

    def __str__(self):
        sweep = self.ap_sweep is not None
        rows = [["이름", "정답", "맞음", "잘못", "놓침", "정밀도", "재현율", "F1", "AP"] + ["AP50-95"] * sweep]
        for name, s in [*self.labels.items(), ("전체", self)]:
            values = [s.precision, s.recall, s.f1, s.ap] + [s.ap_sweep] * sweep
            rows.append([name, *(str(v) for v in (s.truths, s.tp, s.fp, s.fn)), *(_percent(v) for v in values)])
        lines = [f"그림 {self.pictures}장, IoU {self.iou:g} 이상이면 맞음", *_table(rows)]
        wrong = [f"{a} → {b} {n}번" for a, row in self.confusion.items() for b, n in row.items()]
        return "\n".join(lines + ["이름을 잘못 부른 것: " + ", ".join(wrong)] * bool(wrong))


def evaluate(predictions, truths, iou: float = 0.5, polygon: bool = False, sweep: bool = False) -> Report:
    """그림마다 찾은 것과 정답을 견줘요. 둘 다 그림 수만큼의 목록이고, 그 안이 Detection 목록이에요.

        report = evaluate([detector.detect(p) for p in pictures], truths)
        print(report, report.labels["컵"].recall)

    이름이 같고 iou 이상 겹치면 맞은 것이에요. 점수가 높은 것부터 가장 많이 겹친 정답과 하나씩만 짝지어요.
    polygon: 반듯한 상자 대신 둘레로 겹침을 재요. 기울어지거나 오목한 물건에 정확하고 조금 느려요.
    sweep: IoU 0.5부터 0.95까지 0.05씩 올리며 잰 AP의 평균(COCO의 mAP)도 내요.
    AP는 모든 점 보간이고, 점수가 같은 것들은 한꺼번에 넣어서 순서에 따라 달라지지 않아요.
    """
    predictions, truths = _pictures(predictions, "predictions"), _pictures(truths, "truths")
    _same_length(predictions, truths, "그림")
    _check_iou(iou)
    tables = [_overlaps(p, t, polygon) for p, t in zip(predictions, truths)]
    report = Report(iou=float(iou), pictures=len(truths))
    for name in sorted({d.label for picture in (*predictions, *truths) for d in picture}):
        groups, scores, total = [], [], 0
        for p, t, table in zip(predictions, truths, tables):
            rows, cols = ([i for i, d in enumerate(many) if d.label == name] for many in (p, t))
            groups.append((table[np.ix_(rows, cols)], [p[i].score for i in rows]))
            scores += groups[-1][1]
            total += len(cols)
        right = _hits(groups, iou)
        s = report.labels[name] = Score(int(right.sum()), int((~right).sum()), total - int(right.sum()))
        s.ap = _average_precision(scores, right, total)
        if sweep and total:
            s.ap_sweep = float(np.mean([_average_precision(scores, _hits(groups, at), total) for at in SWEEP]))
    for key in ("tp", "fp", "fn"):
        setattr(report, key, sum(getattr(s, key) for s in report.labels.values()))
    for key in ("ap", "ap_sweep"):
        values = [getattr(s, key) for s in report.labels.values() if getattr(s, key) is not None]
        setattr(report, key, float(np.mean(values)) if values else None)
    _confuse(report, predictions, truths, tables)
    return report


def _match(table, scores, iou) -> np.ndarray:
    """찾은 것마다 짝이 된 정답의 번호, 없으면 -1. 점수 순서로, 점수가 같으면 더 많이 겹친 것부터"""
    pair = np.full(len(table), -1)
    if not table.size:
        return pair
    table = table.copy()
    for i in np.lexsort((-table.max(axis=1), -np.asarray(scores))):
        j = int(table[i].argmax())
        if table[i, j] >= max(iou - EPS, EPS):
            pair[i] = j
            table[:, j] = -1
    return pair


def _hits(groups, iou) -> np.ndarray:
    return np.concatenate([_match(table, scores, iou) >= 0 for table, scores in groups] or [np.empty(0, bool)])


def _average_precision(scores, right, total) -> float | None:
    if not total:
        return None
    if not len(scores):
        return 0.0
    scores = np.asarray(scores)
    order = np.argsort(-scores, kind="stable")
    last = np.append(np.diff(scores[order]) != 0, True)         # 점수가 같은 묶음의 끝
    hits = np.cumsum(right[order])[last]
    precision = hits / (np.flatnonzero(last) + 1)
    best_after = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.diff(hits, prepend=0) @ best_after / total)


def _confuse(report, predictions, truths, tables):
    """제 이름끼리 짝지은 다음, 남은 것 가운데 자리가 겹친 것이 이름을 잘못 부른 것이에요."""
    for p, t, table in zip(predictions, truths, tables):
        names, called = np.array([d.label for d in t], object), np.array([d.label for d in p], object)
        scores = np.array([d.score for d in p])
        pair = _match(np.where(called[:, None] == names[None], table, -1.0) if table.size else table, scores, report.iou)
        rows, cols = np.flatnonzero(pair < 0), np.setdiff1d(np.arange(len(t)), pair)
        for i, j in zip(rows, _match(table[np.ix_(rows, cols)], scores[rows], report.iou)):
            if j >= 0:
                row = report.confusion.setdefault(names[cols[j]], {})
                row[called[i]] = row.get(called[i], 0) + 1


# ---------------------------------------------------------------- 추적 성적
@dataclass
class TrackingReport:
    """tracking_report()의 결과"""
    frames: int
    truths: int             # 화면마다 정답에 있던 것을 모두 더한 수
    matches: int            # 그 가운데 찾은 수
    misses: int             # 놓친 수
    false_alarms: int       # 없는 것을 따라간 수
    id_switches: int        # 같은 것의 번호가 바뀐 횟수
    idf1: float | None      # 처음부터 끝까지 같은 번호로 부른 정도, 0~1
    mean_iou: float | None  # 찾은 것이 정답과 겹친 정도의 평균

    @property
    def mota(self) -> float | None:
        """1 - (놓침 + 헛것 + 번호 바뀜) / 정답. 1이 가장 좋고, 헛것이 많으면 0보다 작아져요."""
        return 1 - (self.misses + self.false_alarms + self.id_switches) / self.truths if self.truths else None

    def to_dict(self) -> dict:
        return {"frames": self.frames, "truths": self.truths, "matches": self.matches, "misses": self.misses,
                "false_alarms": self.false_alarms, "id_switches": self.id_switches, "mota": _short(self.mota),
                "idf1": _short(self.idf1), "mean_iou": _short(self.mean_iou)}

    def __str__(self):
        rows = [["화면", "정답", "맞음", "놓침", "헛것", "번호 바뀜", "MOTA", "IDF1"],
                [*(str(v) for v in (self.frames, self.truths, self.matches, self.misses, self.false_alarms, self.id_switches)),
                 _percent(self.mota), _percent(self.idf1)]]
        return "\n".join(_table(rows))


def tracking_report(frames_pred, frames_true, iou: float = 0.5, polygon: bool = False) -> TrackingReport:
    """영상 전체에서 번호를 얼마나 잘 지켰는지. 화면마다 Track이나 id가 있는 Detection의 목록을 줘요.

        found = [frame.tracks for frame in pipe.run("video.mp4")]
        report = tracking_report(found, truths)
        report.id_switches, report.mota, report.idf1

    정답의 id는 같은 물건이면 화면이 바뀌어도 같은 번호예요. 추적기의 번호와 같을 필요는 없어요.
    이름이 같고 iou 이상 겹쳐야 짝이고, 앞 화면의 짝이 아직 맞으면 그대로 둬요(CLEAR MOT).
    IDF1은 정답의 번호와 추적 번호를 영상 전체에서 하나씩만 짝지었을 때의 F1이에요.
    """
    found, truth = (_with_ids(frames, name) for frames, name in ((frames_pred, "frames_pred"), (frames_true, "frames_true")))
    _same_length(found, truth, "화면")
    _check_iou(iou)
    now, last, together = {}, {}, {}        # 정답 id -> 앞 화면의 짝, 마지막 짝, (정답 id, 추적 id) -> 겹친 화면 수
    matches = switches = 0
    overlap = 0.0
    for p, t in zip(found, truth):
        table = _overlaps([d for _, d in p], [d for _, d in t], polygon)
        for i, (_, a) in enumerate(p):
            for j, (_, b) in enumerate(t):
                if a.label != b.label or table[i, j] < iou - EPS:
                    table[i, j] = 0
        rows, columns = {k: i for i, (k, _) in enumerate(p)}, {k: j for j, (k, _) in enumerate(t)}
        for i, j in zip(*np.nonzero(table)):
            key = t[j][0], p[i][0]
            together[key] = together.get(key, 0) + 1
        kept = [(rows[b], columns[a]) for a, b in now.items() if a in columns and b in rows and table[rows[b], columns[a]] > 0]
        free = table.copy()
        for i, j in kept:
            free[i], free[:, j] = 0, 0
        # 짝의 수가 먼저, 겹친 정도가 그다음이에요.
        new = assign(np.where(free > 0, -(min(free.shape) + 1 + free), np.inf), limit=0.0) if free.any() else ((), ())
        now = {}
        for i, j in [*kept, *zip(*new)]:
            a, b = t[j][0], p[i][0]
            switches += last.get(a, b) != b
            now[a] = last[a] = b
            matches += 1
            overlap += float(table[i, j])
    n_found, n_truth = sum(map(len, found)), sum(map(len, truth))
    return TrackingReport(len(truth), n_truth, matches, n_truth - matches, n_found - matches, switches,
                          _ratio(2 * _longest_together(together), n_found + n_truth), _ratio(overlap, matches))


def _longest_together(together) -> int:
    """번호끼리 하나씩만 짝지어 함께한 화면 수의 합이 가장 클 때의 그 합"""
    if not together:
        return 0
    a, b = ({k: n for n, k in enumerate(dict.fromkeys(key[side] for key in together))} for side in (0, 1))
    table = np.zeros((len(a), len(b)))
    for (i, j), n in together.items():
        table[a[i], b[j]] = n
    return int(table[assign(-table)].sum())


def _with_ids(frames, name) -> list[list]:
    """화면마다 [(id, Detection)]. 지금 안 보이는 Track은 빼요."""
    out = []
    for n, items in enumerate(_pictures(frames, name)):
        for t in items:
            if t.id is None:
                raise ValueError(f"{name}에 id가 없는 것이 있어요. 추적 성적에는 번호가 필요해요")
        out.append([(t.id, getattr(t, "detection", t)) for t in items if getattr(t, "visible", True)])
        if len({i for i, _ in out[-1]}) < len(out[-1]):
            raise ValueError(f"{name}의 {n}번째 화면에 같은 id가 두 번 있어요")
    return out


# ---------------------------------------------------------------- 함께 쓰는 것
def _pictures(many, name) -> list[list]:
    try:
        out = [list(picture) for picture in many]
    except TypeError:
        raise TypeError(f"{name}는 그림(화면)마다 하나씩, 목록의 목록이어야 해요. 한 장이면 [detections]처럼 감싸 주세요") from None
    for x in (x for picture in out for x in picture):
        if not isinstance(getattr(x, "detection", x), Detection):
            raise TypeError(f"{name}에 Detection이 아닌 것이 있어요: {x!r}")
    return out


def _same_length(a, b, what):
    if len(a) != len(b):
        raise ValueError(f"찾은 것은 {what} {len(a)}장, 정답은 {len(b)}장이에요. 수가 같아야 해요")


def _check_iou(iou):
    if not 0 < iou <= 1:
        raise ValueError(f"iou는 0보다 크고 1 이하여야 해요: {iou}")


def _ratio(a, b) -> float | None:
    return float(a / b) if b else None


def _short(v):
    return None if v is None else round(v, 4)


def _percent(v) -> str:
    return "-" if v is None else f"{100 * v:.1f}%"


def _table(rows) -> list[str]:
    """첫 칸은 왼쪽, 나머지는 오른쪽에 맞춘 표. 한글은 두 칸을 차지해요."""
    def width(text):
        return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    widths = [max(map(width, column)) for column in zip(*rows)]
    lines = []
    for row in rows:
        cells = [" " * (w - width(c)) for c, w in zip(row, widths)]
        lines.append("  ".join([row[0] + cells[0], *(pad + c for pad, c in zip(cells[1:], row[1:]))]).rstrip())
    return lines
