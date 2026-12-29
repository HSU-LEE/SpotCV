"""여러 인식기를 한 번에, 그리고 영상에서 이어서."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .image import as_bgr
from .registry import Detector, available, create
from .results import Results

__all__ = ["detect", "Frame", "Pipeline"]

USUAL_FPS = 30.0        # 시각도 fps도 모르는 배열의 목록은 1초에 이만큼 찍은 것으로 쳐요.


def detect(image, *detectors, **options) -> Results:
    """그림 한 장에서 찾아요. detectors는 이름이나 인식기이고, options는 이름으로 준 인식기에 넘겨요.

        spotcv.detect("desk.jpg", "color", colors=["red", "blue"])
        spotcv.detect(image, "code", "marker", recognizer)

    영상이나 여러 장에는 Pipeline이 더 빨라요. 인식기를 한 번만 만들거든요.
    """
    if not detectors:
        raise ValueError("무엇을 찾을지 적어 주세요. 예: detect(image, 'color', 'shape')")
    if isinstance(image, str) and "." not in image and image in available():
        raise TypeError(f"그림을 맨 앞에 주세요. 예: detect(image, {image!r})")
    names = [d for d in detectors if isinstance(d, str)]
    if options and len(names) != 1:
        raise ValueError("옵션은 이름을 하나만 줄 때 쓸 수 있어요. 여러 개면 spotcv.create('color', colors=...)로 만들어 넣으세요")
    return Pipeline(*(create(d, **options) if isinstance(d, str) else d for d in detectors)).detect(image)


@dataclass(eq=False)
class Frame:
    """Pipeline.run()이 화면마다 주는 것"""
    image: np.ndarray = field(repr=False)
    found: Results
    tracks: list = field(default_factory=list)      # 추적기를 줬을 때만
    index: int = 0
    time: float = 0.0       # 초. 무엇으로 재는지는 Pipeline.run()에 있어요.
    name: str = ""          # 파일 이름 등

    def draw(self, **options) -> np.ndarray:
        """추적 중이면 추적 결과를, 아니면 찾은 것을 그려요."""
        from .drawing import draw
        return draw(self.image, self.tracks or self.found, **options)


class Pipeline(Detector):
    """인식기를 여러 개 묶은 인식기.

        pipe = Pipeline("color", recognizer, tracker=Tracker())
        for frame in pipe.run("video.mp4"):
            print(frame.index, frame.found, [t.id for t in frame.tracks])
    """
    name = "pipeline"

    def __init__(self, *detectors, tracker=None):
        if not detectors:
            raise ValueError("인식기를 하나 이상 주세요")
        self.detectors = [create(d) if isinstance(d, str) else d for d in detectors]
        for d in self.detectors:
            _check(d, "detect", "인식기", "이름이나 detect(image)가 있는 것을 주세요")
        if tracker is not None:
            _check(tracker, "update", "추적기", "tracker=Tracker()처럼 주세요")
        self.tracker = tracker

    def _detect(self, bgr):
        return [x for d in self.detectors for x in d.detect(bgr)]

    def reset(self):
        for d in [*self.detectors, self.tracker]:
            if hasattr(d, "reset"):
                d.reset()

    def run(self, source=0):
        """source의 화면마다 Frame을 하나씩 줘요. source는 open_source()가 받는 것이면 돼요.

        Frame.time과 추적기의 시각은 언제나 같아요. 차례대로 보고 처음 있는 것을 써요.
          1. Tracker(fps=)를 적었으면 장수 / fps
          2. source가 아는 시각: 카메라는 실제 시계, 영상은 영상 안의 위치, 사진 파일은 한 장에 0.1초, open_source(..., fps=)는 장수 / fps
          3. 둘 다 없는 배열은 1초에 30장으로 쳐요. 처리하는 데 걸린 시간은 결과에 영향을 주지 않아요.
        """
        from .sources import open_source
        with open_source(source) as src:
            for i, image in enumerate(src):
                image = as_bgr(image)
                found = self.detect(image)
                now = self._time(src, i)
                tracks = self.tracker.update(found, image=image, now=now) if self.tracker is not None else []
                yield Frame(image, found, tracks, i, now, str(src.name or ""))

    def _time(self, src, i) -> float:
        fps = getattr(self.tracker, "fps", None)
        if fps is None and src.time is not None:
            return float(src.time)
        return i / (fps or USUAL_FPS)


def _check(x, method, what, how):
    """영상을 연 뒤가 아니라 만들 때 알려요."""
    if isinstance(x, type):
        raise TypeError(f"{what}가 아니라 클래스예요. {x.__name__}()처럼 만들어서 주세요")
    if not callable(getattr(x, method, None)):
        raise TypeError(f"{what}가 아니에요: {type(x).__name__}. {how}")
