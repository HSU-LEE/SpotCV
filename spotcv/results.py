"""그림 한 장에서 찾은 것 전부. list처럼 쓰고, 고르기·그리기·저장이 더 있어요."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .errors import StoreError
from .image import replace_file
from .types import Detection

__all__ = ["Results"]


class Results(list):
    """Detection의 목록.

        found = spotcv.detect("desk.jpg", "color", "shape")
        found.filter(label="red", min_score=0.7).draw(image)
        found.save("found.json")
    """

    # ---- 고르기
    def filter(self, label=None, min_score: float = 0.0, kind=None, min_area: float = 0.0, inside=None) -> "Results":
        """조건에 모두 맞는 것만. label과 kind는 하나 또는 여러 개, inside는 한가운데가 들어 있어야 하는 상자 (x, y, w, h)"""
        labels, kinds = _some(label), _some(kind)

        def fits(d):
            if inside is not None:
                (cx, cy), (x, y, w, h) = d.center, inside
                if not (x <= cx <= x + w and y <= cy <= y + h):
                    return False
            return (labels is None or d.label in labels) and (kinds is None or d.kind in kinds) and d.score >= min_score and d.area >= min_area
        return Results(d for d in self if fits(d))

    def best(self, label=None) -> Detection | None:
        """점수가 가장 높은 것 하나. 없으면 None"""
        return max(self.filter(label), key=lambda d: d.score, default=None)

    def counts(self) -> dict[str, int]:
        """이름마다 몇 개인지"""
        return dict(Counter(d.label for d in self))

    # ---- 배열로
    @property
    def labels(self) -> list[str]:
        return [d.label for d in self]

    @property
    def boxes(self) -> np.ndarray:
        """(N, 4) x, y, w, h"""
        return np.array([d.box for d in self], float).reshape(-1, 4)

    @property
    def centers(self) -> np.ndarray:
        """(N, 2)"""
        return np.array([d.center for d in self], float).reshape(-1, 2)

    @property
    def scores(self) -> np.ndarray:
        return np.array([d.score for d in self], float)

    # ---- 그리기와 저장
    def draw(self, image, **options) -> np.ndarray:
        """찾은 것을 그린 새 그림. 옵션은 spotcv.draw()와 같아요."""
        from .drawing import draw
        return draw(image, self, **options)

    def to_dicts(self) -> list[dict]:
        return [d.to_dict() for d in self]

    def to_json(self, **options) -> str:
        """JSON 글. 옵션은 json.dumps()와 같아요. data에 든 numpy 값은 숫자와 목록으로 바꿔요."""
        return json.dumps(self.to_dicts(), **{"ensure_ascii": False, "default": plain, **options})

    def save(self, path) -> Path:
        """JSON 파일로 저장해요. 쓰는 도중에 끊겨도 예전 파일이 남아요."""
        path = Path(path)
        data = self.to_json(indent=1).encode("utf-8", "backslashreplace")       # UTF-8이 아닌 글자는 JSON의 \udcb0 꼴로 남아요.
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            replace_file(path, data)
        except OSError as e:
            raise StoreError(f"결과를 저장할 수 없습니다: {path} ({e.strerror or e})") from e
        return path

    @classmethod
    def load(cls, path) -> "Results":
        """save()로 저장한 파일을 읽어요."""
        try:
            return cls(Detection.from_dict(d) for d in json.loads(Path(path).read_bytes()))
        except OSError as e:
            raise StoreError(f"결과를 읽을 수 없습니다: {path} ({e.strerror or e})") from e
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
            raise StoreError(f"결과 파일이 아니거나 깨졌습니다: {path} ({type(e).__name__}: {e})") from e

    # list의 +, 자르기, copy()도 Results로 돌려줘요.
    def __add__(self, other):
        return Results([*self, *other])

    def __radd__(self, other):
        return Results([*other, *self])

    def copy(self) -> "Results":
        return Results(self)

    def __getitem__(self, i):
        got = super().__getitem__(i)
        return Results(got) if isinstance(i, slice) else got

    def __repr__(self):
        return f"Results({', '.join(f'{k} {v}개' for k, v in self.counts().items()) or '없음'})"


def plain(value):
    """json.dumps의 default. numpy 값을 숫자와 목록으로"""
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(f"JSON으로 바꿀 수 없는 값이에요: {type(value).__name__}")


def _some(value):
    return None if value is None else {value} if isinstance(value, str) else set(value)
