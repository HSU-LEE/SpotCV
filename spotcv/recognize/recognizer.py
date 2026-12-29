"""사진으로 등록한 물건을 어디서든 찾아요."""
from __future__ import annotations

import threading
import warnings

import cv2
import numpy as np

from ..errors import LearnError
from ..image import as_bgr, fit_within, to_original
from ..registry import Detector, register
from ..results import Results
from ..types import Detection
from . import store, texture_view
from .base import View
from .contour import ContourEngine
from .fusion import gather
from .segment import cut_out, cut_out_with_quality
from .texture import Scene, TextureEngine
from .verify import other_color

__all__ = ["Recognizer"]

WORK_SIDE = 1280        # 이보다 큰 사진은 줄여서 찾아요. 시간이 사진 크기를 따라 끝없이 늘지 않아요.
PASS = 0.5              # 엔진 점수가 이보다 낮으면 버려요. 엔진의 약속이에요: 0.5 = 겨우 통과
ROUGH = 0.5             # 오려 낸 품질이 이보다 낮으면 알려 줘요.
UNSURE = "?"


@register("object")
class Recognizer(Detector):
    """learn()으로 등록하고 detect()로 찾아요. 물건마다 사진은 1장이면 되고, 여러 면을 찍으면 더 잘 찾아요.

        rec = Recognizer()
        rec.learn("컵", "cup.jpg", box=(410, 120, 180, 220))
        for d in rec.detect("desk.jpg"):
            print(d.label, d.score, d.center)
        rec.save("my_things")
    """

    def __init__(self, folder=None):
        """folder: save()로 저장한 폴더. 주면 거기 있는 물건을 불러와요."""
        self._things: dict[str, list[View]] = store.load(folder) if folder is not None else {}
        if folder is not None:
            texture_view.load(folder, self._all_views())
        self._fitted = None                 # 등록이 바뀌면 비우고, 다음에 찾을 때 다시 만들어요.
        self._lock = threading.Lock()

    def __getstate__(self):
        """복사하거나 다른 과정으로 보낼 때는 등록한 사진만 가져가요."""
        return {"_things": self._things}

    def __setstate__(self, state):
        self.__init__()
        self._things = state["_things"]

    # ---------------------------------------------------------------- 등록
    @property
    def labels(self) -> list[str]:
        return list(self._things)

    def __len__(self):
        return len(self._things)

    def __repr__(self):
        return f"Recognizer({', '.join(f'{k} {len(v)}장' for k, v in list(self._things.items())) or '비어 있음'})"

    def learn(self, label, images, box=None, polygon=None, mask=None, background=None) -> int:
        """물건 사진을 등록하고, 그 이름으로 등록된 사진 수를 돌려줘요. 이미 있는 이름이면 사진을 더해요.

        images: 사진 한 장(배열이나 경로) 또는 여러 장의 목록.
        box (x, y, w, h), polygon [(x, y), ...], mask: 물건의 자리. 하나만 주면 돼요. 사진이 여러 장이면 같은 길이의 목록이에요.
        background: 물건을 치운 같은 자리의 사진. 있으면 상자가 없어도 돼요.
        아무것도 안 주면 고른 배경에 물건만 있는 사진으로 봐요.
        하나라도 등록할 수 없으면 LearnError를 내고, 아무것도 바꾸지 않아요.
        """
        label = _name(label)
        if not label or label == UNSURE:
            raise LearnError(f"이름으로 쓸 수 없습니다: {label!r}")
        many = isinstance(images, (list, tuple))
        images = list(images) if many else [images]
        if not images:
            raise LearnError("사진이 없습니다")
        hints = {}
        for name, value in (("box", box), ("polygon", polygon), ("mask", mask)):
            values = [value] * len(images) if value is None else list(value) if many else [value]
            if len(values) != len(images):
                raise LearnError(f"사진은 {len(images)}장인데 {name}은(는) {len(values)}개입니다. 사진마다 하나씩 주세요")
            hints[name] = values
        new = []
        for i, image in enumerate(images):
            try:
                view, quality, note = cut_out_with_quality(as_bgr(image), background=None if background is None else as_bgr(background), **{k: v[i] for k, v in hints.items()})
                self._check(label, view)
            except LearnError as e:
                if many:
                    raise LearnError(f"{i + 1}번째 사진: {e}") from e
                raise
            if quality < ROUGH:
                warnings.warn(f"{label!r} {i + 1}번째 사진에서 {note}", stacklevel=2)
            new.append(view)
        with self._lock:        # 다른 스레드가 찾는 중일 수 있어서, 쓰고 있는 목록은 고치지 않고 새로 만들어요.
            mine = self._things.get(label, []) + new
            self._things = {**self._things, label: mine}
            self._fitted = None
        return len(mine)

    def _check(self, label, view):
        """등록한 사진에서 자기 자신도 못 찾으면 앞으로도 못 찾아요. 그때는 바로 알려 줘요."""
        if not any(c.score >= PASS for c in _Fitted({label: [view]}).candidates(view.image, enough=True)):
            raise LearnError("무늬도 뚜렷한 윤곽도 없어 알아볼 수 없습니다. 배경과 색이 다른 곳에서 더 크고 또렷하게 찍거나 자리를 정확히 알려 주세요")

    def forget(self, label) -> None:
        """등록을 지워요. 폴더에서도 지우려면 save()를 다시 부르세요."""
        with self._lock:
            gone = _known(self._things, label)
            self._things = {k: v for k, v in self._things.items() if k != gone}
            self._fitted = None

    def views(self, label) -> list[np.ndarray]:
        """등록된 사진을 오려 낸 모습 그대로. 물건 밖은 흰색이에요. 제대로 오려졌는지 눈으로 볼 때 써요."""
        things = self._things
        return [np.where(v.mask[..., None], v.image, np.uint8(255)) for v in things[_known(things, label)]]

    # ---------------------------------------------------------------- 찾기
    def detect(self, image, unsure: bool = False) -> Results:
        """찾은 물건들, 점수가 높은 것부터.

        d.angle은 등록한 사진보다 반시계 방향으로 얼마나 돌았는지예요.
        두 이름에 비슷하게 맞는 것은 틀리는 대신 빼요. unsure=True면 이름을 "?"로 해서 함께 주고, data["maybe"]에 두 이름이 있어요.
        """
        found = super().detect(image)
        return found if unsure else Results(d for d in found if d.label != UNSURE)

    def _detect(self, bgr):
        fitted = self._ready()
        small, _ = fit_within(bgr, WORK_SIDE)
        candidates, recolored = [], []
        for c in fitted.candidates(small):
            if c.score >= PASS:
                (recolored if other_color(small, fitted.things[c.label][c.view], c.matrix) else candidates).append(c)
        return [self._detection(p, fitted.things, small.shape, bgr.shape) for p in gather(candidates, fitted.things, recolored)]

    def _ready(self):
        """지금 등록된 것으로 맞춰 둔 엔진들. 처음 한 번만 만들고, 만든 뒤에는 고치지 않아서 여러 스레드가 함께 써도 돼요."""
        with self._lock:
            if self._fitted is None:
                self._fitted = _Fitted(self._things)
            return self._fitted

    def _detection(self, place, things, small, full):
        c = place.candidate
        view = things[c.label][c.view]
        data = {"view": c.view, "source": c.source, "scores": {k: round(float(v), 3) for k, v in c.scores.items()}}
        if place.maybe:
            data["maybe"] = place.maybe
        return Detection(UNSURE if place.maybe else place.label, place.score, to_original(place.polygon, small, full), self.name, _turn(c.matrix, view), data)

    # ---------------------------------------------------------------- 저장
    def save(self, folder) -> None:
        """등록한 것을 폴더에 저장해요. 그 폴더의 예전 등록은 지금 것으로 바뀌어요."""
        store.save(folder, self._things)
        texture_view.save(folder, self._all_views())

    def _all_views(self):
        return [v for views in self._things.values() for v in views]

    @classmethod
    def load(cls, folder) -> "Recognizer":
        return cls(folder)

    @classmethod
    def from_robotarm(cls, folder) -> "Recognizer":
        """옛 robotarm_vision으로 등록한 폴더(ObjectStore 또는 calibration)를 불러와요. 원래 폴더는 그대로 둬요."""
        rec = cls()
        for label, image, mask in store.load_robotarm(folder):
            rec._things.setdefault(label, []).append(cut_out(image, mask=mask))
        return rec


def _name(label):
    """등록할 때도 찾을 때도 이름은 앞뒤 빈칸을 뺀 글이에요. learn(3)으로 등록한 것은 forget(3)으로 지워져요."""
    return str(label).strip()


def _known(things, label):
    name = _name(label)
    if name not in things:
        raise KeyError(f"{name!r}은(는) 등록되어 있지 않아요")
    return name


def _new_engines():
    return [TextureEngine(), ContourEngine()]


class _Fitted:
    """등록한 것 전부에 맞춰 둔 엔진들. 만든 뒤에는 바뀌지 않아요."""

    def __init__(self, things: dict[str, list[View]]):
        self.things = things
        engines = _new_engines()
        # 윤곽 엔진은 오래 걸려서, 글자나 그림이 많은 사진은 맡기지 않아요. 실제 사진에서 그런 물건은 무늬 엔진이 다 찾았어요.
        shared = any(isinstance(e, TextureEngine) for e in engines)
        self._engines = []
        for e in engines:
            skip = shared and isinstance(e, ContourEngine)
            mine = {label: [i for i, v in enumerate(views) if not (skip and texture_view.learned(v).printed)] for label, views in things.items()}
            mine = {label: numbers for label, numbers in mine.items() if numbers}
            if mine:
                e.fit({label: [things[label][i] for i in numbers] for label, numbers in mine.items()})
                self._engines.append((e, mine))

    def candidates(self, bgr, enough=False):
        """enough: 통과한 후보를 낸 엔진이 있으면 다음 엔진은 돌리지 않아요."""
        out, scene = [], Scene(bgr)
        for engine, mine in self._engines:
            for c in engine.find(bgr, scene) if isinstance(engine, TextureEngine) else engine.find(bgr):
                c.view = mine[c.label][c.view]      # 엔진에 준 사진들 안의 차례를 원래 차례로
                # 둘레와 색만 같은 다른 책일 수 있어요. 글자가 보이면 글자도 봐요.
                if c.source != "contour" or c.score < PASS or not scene.refutes(texture_view.learned(self.things[c.label][c.view]), c.matrix):
                    out.append(c)
            if enough and any(c.score >= PASS for c in out):
                break
        return out


def _turn(matrix, view):
    """등록한 사진의 오른쪽 방향이 지금 어디를 보는지. 0~360도, 반시계 방향"""
    x, y = view.outline.mean(axis=0)
    p, q = cv2.perspectiveTransform(np.float64([[[x - 1, y], [x + 1, y]]]), np.asarray(matrix, float))[0]
    return float(np.degrees(np.arctan2(p[1] - q[1], q[0] - p[0])) % 360)
