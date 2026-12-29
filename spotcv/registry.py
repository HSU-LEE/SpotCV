"""인식기의 약속과 등록부.

새 인식기는 Detector를 물려받아 _detect()만 쓰면 돼요.

    @register("scratch")
    class ScratchDetector(Detector):
        def __init__(self, least=20): self.least = least
        def _detect(self, bgr): return [Detection("scratch", 0.9, polygon)]

    spotcv.detect(image, "scratch", least=30)

다른 패키지는 pyproject.toml의 [project.entry-points."spotcv.detectors"]에 적어 두면 저절로 보여요.
"""
from __future__ import annotations

import inspect

from .image import as_bgr
from .results import Results
from .types import Detection

__all__ = ["Detector", "register", "available", "create"]

GROUP = "spotcv.detectors"
_known: dict[str, type] = {}
_plugins_read = False


class Detector:
    """모든 인식기의 부모. detect(image)는 점수가 높은 것부터 Results(Detection의 목록)를 돌려줘요."""
    name = "detector"       # register()가 채워요.

    def detect(self, image) -> Results:
        found = self._detect(as_bgr(image))
        found = list(found) if hasattr(found, "__iter__") else [found]
        for d in found:
            if not isinstance(d, Detection):
                raise TypeError(f"{type(self).__name__}._detect()는 Detection의 목록을 돌려줘야 해요. 받은 것: {type(d).__name__}")
            d.kind = d.kind or self.name
        return Results(sorted(found, key=lambda d: -d.score))

    __call__ = detect

    def _detect(self, bgr) -> list[Detection]:
        """BGR uint8 그림을 받아요. 받은 그림을 고치면 안 돼요."""
        raise NotImplementedError(f"{type(self).__name__}에 _detect(self, bgr)를 써 주세요. Detection의 목록을 돌려주면 돼요")

    def reset(self):
        """앞 화면을 기억하는 인식기(움직임)는 여기서 잊어요."""


def register(name: str):
    """클래스를 이름으로 등록해요. 같은 이름이 있으면 바꾸지 않고 오류를 내요."""
    def wrap(cls):
        if _known.get(name, cls) is not cls:
            raise ValueError(f"{name!r} 인식기는 이미 있어요")
        cls.name = name
        _known[name] = cls
        return cls
    return wrap


def available() -> list[str]:
    """쓸 수 있는 인식기 이름"""
    _read_plugins()
    return sorted(_known)


def create(name: str, **options) -> Detector:
    """이름으로 인식기를 만들어요."""
    cls = find_class(name)
    _check_options(cls, options)
    try:
        return cls(**options)
    except TypeError as e:          # 글자에 숫자를 견준 것처럼, 파이썬의 말만으로는 어느 값인지 알 수 없는 것
        if not options:
            raise
        raise TypeError(f"옵션 값의 종류가 맞지 않는 것 같아요: {', '.join(options)} ({e})") from e


def find_class(name: str) -> type:
    """이름으로 등록된 클래스"""
    if name not in _known:
        _read_plugins()
    if name not in _known:
        raise ValueError(f"{name!r} 인식기가 없어요. 쓸 수 있는 것: {', '.join(sorted(_known))}")
    return _known[name]


def _check_options(cls, options):
    parameters = inspect.signature(cls).parameters.values()
    named = {p.name: p for p in parameters if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    wrong = [] if any(p.kind is p.VAR_KEYWORD for p in parameters) else [k for k in options if k not in named]
    missing = [k for k, p in named.items() if p.default is p.empty and k not in options]
    if wrong or missing:
        raise TypeError((f"없는 옵션이에요: {', '.join(wrong)}" if wrong else f"꼭 필요한 옵션이 빠졌어요: {', '.join(missing)}")
                        + f". 쓸 수 있는 것: {', '.join(named) or '없음'}")


def _read_plugins():
    global _plugins_read
    if _plugins_read:
        return
    _plugins_read = True
    from importlib.metadata import entry_points
    import warnings
    points = entry_points()
    points = points.select(group=GROUP) if hasattr(points, "select") else points.get(GROUP, [])     # 3.9에는 select가 없어요.
    for p in points:
        if p.name in _known:
            continue
        try:
            register(p.name)(p.load())
        except Exception as e:      # 남의 플러그인 하나가 깨졌다고 전체를 멈추지 않아요.
            warnings.warn(f"spotcv 플러그인 {p.name!r}을(를) 불러오지 못했어요: {type(e).__name__}: {e}", RuntimeWarning, stacklevel=2)
