"""모든 인식기가 돌려주는 결과 하나, Detection."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

__all__ = ["Detection", "suppress"]

SLIP = 0.01     # 계산하다 0~1에서 이만큼 벗어난 점수는 0이나 1로 맞추고, 더 벗어나면 단위가 틀린 것으로 봐요.


@dataclass(eq=False)
class Detection:
    """찾은 것 하나. 좌표는 모두 준 그림의 px이고, 왼쪽 위 픽셀 한가운데가 (0, 0)이에요."""
    label: str                      # 이름. 등록한 이름, "red", "circle", QR의 종류 등
    score: float                    # 0~1. 1에 가까울수록 확실해요. 확률은 아니에요.
    polygon: np.ndarray             # (N, 2) 둘레 점. N은 3 이상
    kind: str = ""                  # 찾은 인식기: "object", "color", "shape", "code", "marker", "motion"
    angle: float | None = None      # 반시계 방향 도(度). 뜻은 인식기마다 문서에 있어요. 방향이 없으면 None
    data: dict = field(default_factory=dict)    # 인식기마다 다른 값. JSON으로 바꿀 수 있는 것만 넣어요.
    id: int | None = None           # 추적기가 붙인 번호

    def __post_init__(self):
        self.label = str(self.label)
        if not -SLIP <= self.score <= 1 + SLIP:         # nan도 여기서 걸려요.
            raise ValueError(f"score는 0~1이어야 해요: {self.score}. 100점 만점이면 100으로 나누세요")
        self.score = float(np.clip(self.score, 0.0, 1.0))
        points = np.array(self.polygon, np.float32)         # 복사해요. 준 배열을 나중에 고쳐도 바뀌지 않아요.
        if points.ndim > 1 and points.shape[-1] != 2:
            raise ValueError(f"polygon은 (N, 2) 배열이어야 해요: {points.shape}")
        self.polygon = points.reshape(-1, 2)
        if len(self.polygon) < 3 or not np.isfinite(self.polygon).all():
            raise ValueError("polygon에는 유한한 점이 3개 이상 있어야 해요")
        self.angle = None if self.angle is None else float(self.angle)
        if not np.isfinite(self.angle or 0.0):
            raise ValueError(f"angle은 유한한 숫자여야 해요: {self.angle}")
        self.id = None if self.id is None else int(self.id)

    @classmethod
    def from_box(cls, label, score, box, **more) -> "Detection":
        """box: (x, y, w, h)"""
        x, y, w, h = (float(v) for v in box)
        return cls(label, score, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)], **more)

    # ---- 크기와 자리
    @property
    def center(self) -> tuple[float, float]:
        """넓이의 한가운데. 넓이가 없으면 점들의 평균"""
        p = self.polygon.astype(float)
        origin = p.mean(axis=0)
        x, y = (p - origin).T
        x2, y2 = np.append(x[1:], x[0]), np.append(y[1:], y[0])
        cross = x * y2 - x2 * y
        area = cross.sum() / 2
        if abs(area) < 1e-6:
            return float(origin[0]), float(origin[1])
        cx = ((x + x2) * cross).sum() / (6 * area)
        cy = ((y + y2) * cross).sum() / (6 * area)
        return float(origin[0] + cx), float(origin[1] + cy)

    @property
    def box(self) -> tuple[float, float, float, float]:
        """반듯한 상자 (x, y, w, h). 화면 밖으로 나갈 수 있어요."""
        lo, hi = self.polygon.min(axis=0), self.polygon.max(axis=0)
        return float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1])

    @property
    def corners(self) -> np.ndarray:
        """가장 작은 기울어진 상자의 네 꼭짓점 (4, 2)"""
        return cv2.boxPoints(cv2.minAreaRect(self.polygon))

    @property
    def size(self) -> tuple[float, float]:
        """기울어진 상자의 (긴 변, 짧은 변)"""
        w, h = cv2.minAreaRect(self.polygon)[1]
        return float(max(w, h)), float(min(w, h))

    @property
    def area(self) -> float:
        return float(abs(cv2.contourArea(self.polygon)))

    # ---- 다른 것과 견주기
    def iou(self, other: "Detection") -> float:
        """두 반듯한 상자가 겹치는 정도, 0~1"""
        ax, ay, aw, ah = self.box
        bx, by, bw, bh = other.box
        w = min(ax + aw, bx + bw) - max(ax, bx)
        h = min(ay + ah, by + bh) - max(ay, by)
        if w <= 0 or h <= 0:
            return 0.0
        both = w * h
        return float(both / (aw * ah + bw * bh - both))

    # ---- 그림으로
    def mask(self, shape) -> np.ndarray:
        """그림 크기의 bool 배열. 물건 안쪽이 True. shape에는 image.shape를 그대로 줘도 돼요."""
        out = np.zeros(tuple(shape[:2]), np.uint8)
        cv2.fillPoly(out, [np.rint(np.clip(self.polygon, -1e6, 1e6)).astype(np.int32)], 1)
        return out.astype(bool)

    def crop(self, image, margin: float = 0.0) -> np.ndarray:
        """반듯한 상자만큼 오린 그림. margin은 상자 크기의 몇 배를 더 넓힐지. 화면 밖이면 빈 배열이에요."""
        x, y, w, h = self.box
        H, W = image.shape[:2]
        x0, x1 = np.clip([np.floor(x - w * margin), np.ceil(x + w * (1 + margin)) + 1], 0, W).astype(int)
        y0, y1 = np.clip([np.floor(y - h * margin), np.ceil(y + h * (1 + margin)) + 1], 0, H).astype(int)
        return image[y0:y1, x0:x1].copy()

    # ---- 저장
    def to_dict(self) -> dict:
        """JSON으로 바로 쓸 수 있는 dict"""
        r = lambda v: round(float(v), 2)
        return {"label": self.label, "score": round(self.score, 4), "kind": self.kind, "id": self.id,
                "center": [r(v) for v in self.center], "box": [r(v) for v in self.box],
                "angle": None if self.angle is None else round_angle(self.angle, 2),
                "polygon": [[r(x), r(y)] for x, y in self.polygon], "data": self.data}

    @classmethod
    def from_dict(cls, d) -> "Detection":
        return cls(d["label"], d["score"], d["polygon"], d.get("kind", ""), d.get("angle"), dict(d.get("data") or {}), d.get("id"))

    def __repr__(self):
        x, y = self.center
        return (f"Detection({self.label!r}, score={self.score:.2f}, center=({x:.0f}, {y:.0f})"
                + (f", angle={round_angle(self.angle):.0f}" if self.angle is not None else "") + (f", id={self.id}" if self.id is not None else "") + ")")


def round_angle(angle: float, digits: int = 0) -> float:
    """반올림해서 360이 되면 0으로"""
    angle = round(angle, digits)
    return 0.0 if angle == 360 else angle


def suppress(detections, iou: float = 0.5, same_label: bool = True) -> list[Detection]:
    """겹친 것은 점수가 높은 하나만 남겨요. 점수가 높은 것부터 돌려줘요."""
    ordered = sorted(detections, key=lambda d: -d.score)
    boxes = np.array([d.box for d in ordered], float).reshape(-1, 4)
    lo, hi, area = boxes[:, :2], boxes[:, :2] + boxes[:, 2:], boxes[:, 2] * boxes[:, 3]
    numbers: dict[str, int] = {}
    group = np.array([numbers.setdefault(d.label, len(numbers)) if same_label else 0 for d in ordered], int)
    left, kept = np.ones(len(ordered), bool), []
    for i, d in enumerate(ordered):
        if left[i]:
            kept.append(d)
            both = np.maximum(np.minimum(hi[i], hi[i + 1:]) - np.maximum(lo[i], lo[i + 1:]), 0).prod(axis=1)
            left[i + 1:] &= (group[i + 1:] != group[i]) | (both <= iou * (area[i] + area[i + 1:] - both))
    return kept
