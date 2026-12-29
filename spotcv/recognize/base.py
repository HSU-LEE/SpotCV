"""등록한 물건을 찾는 엔진들의 약속. 무늬 엔진과 윤곽 엔진이 이것을 지키고, Recognizer가 둘을 합쳐요."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(eq=False)
class View:
    """등록한 사진 한 장에서 물건 둘레를 오린 것. mask 밖은 배경이라 비교에 쓰지 않아요."""
    image: np.ndarray       # BGR uint8 (h, w, 3)
    mask: np.ndarray        # bool (h, w). 물건이 True

    def __post_init__(self):
        self.mask = np.asarray(self.mask).astype(bool)
        if self.image.shape[:2] != self.mask.shape:
            raise ValueError("그림과 마스크의 크기가 달라요")

    @property
    def outline(self) -> np.ndarray:
        """물건 둘레 (N, 2) float32, 이 그림의 px. 떨어진 조각이 있으면 볼록하게 감싸요."""
        contours = cv2.findContours(self.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
        points = contours[0] if len(contours) == 1 else cv2.convexHull(np.concatenate(contours))
        return points.reshape(-1, 2).astype(np.float32)


@dataclass(eq=False)
class Candidate:
    """엔진이 본 '여기에 이것이 있을지 모름'."""
    label: str
    view: int               # things[label] 안의 차례
    score: float            # 0~1. 0.5 = 엔진이 보기에 겨우 통과. 엔진은 0.5 미만도 돌려줄 수 있어요.
    matrix: np.ndarray      # 3x3. 등록한 그림의 px를 찾는 그림의 px로 옮겨요.
    source: str             # "texture" 또는 "contour"
    scores: dict = field(default_factory=dict)      # 어떻게 나온 점수인지 (float 값만)

    def polygon(self, view: View) -> np.ndarray:
        return cv2.perspectiveTransform(view.outline[None], self.matrix.astype(np.float64))[0]


class Engine:
    """fit()으로 등록한 물건 전부를 받고, find()로 찾아요. 엔진 사이에는 서로를 몰라요."""

    def fit(self, things: dict[str, list[View]]) -> None:
        raise NotImplementedError

    def find(self, bgr: np.ndarray) -> list[Candidate]:
        """같은 물건이 여러 개면 여러 개를 돌려줘요. 같은 자리에 다른 이름의 후보도 그대로 둬요(고르는 것은 Recognizer)."""
        raise NotImplementedError
