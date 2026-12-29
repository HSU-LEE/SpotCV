"""SpotCV: 사진 한 장으로 물건을 등록해서 찾는 범용 인식 라이브러리.

    import spotcv

    rec = spotcv.Recognizer()
    rec.learn("컵", "cup.jpg")
    for d in rec.detect("desk.jpg"):
        print(d.label, d.score, d.center)

자주 쓰는 것은 여기에 모두 있고, 나머지는 기능별 모듈에 있어요.
recognize, detectors, features, geometry, track, analytics, search, enhance, quality, metrics, datasets
"""
from . import analytics, datasets, detectors, enhance, features, geometry, metrics, quality, recognize, search
from .analytics import Heatmap, LineCounter, SpeedMeter, Zone, ZoneCounter
from .detectors import CodeDetector, ColorDetector, LineDetector, MarkerDetector, MotionDetector, ShapeDetector, TemplateDetector
from .drawing import draw
from .errors import ImageError, LearnError, SpotCVError, StoreError
from .features import align, difference, match, stitch
from .geometry import Camera, PlaneMap, find_document, rectify, scan
from .image import as_bgr, read, write
from .metrics import evaluate
from .pipeline import Frame, Pipeline, detect
from .recognize import Recognizer
from .registry import Detector, available, create, register
from .results import Results
from .search import ImageIndex
from .sources import SourceError, open_source
from .track import Track, Tracker
from .types import Detection, suppress

__version__ = "0.1.0"

__all__ = [
    # 찾기
    "Recognizer", "detect", "Pipeline", "Frame", "ColorDetector", "ShapeDetector", "LineDetector", "CodeDetector", "MarkerDetector", "MotionDetector", "TemplateDetector",
    # 결과
    "Detection", "Results", "suppress", "draw",
    # 영상
    "open_source", "Tracker", "Track", "LineCounter", "Zone", "ZoneCounter", "Heatmap", "SpeedMeter",
    # 그림
    "read", "write", "as_bgr", "match", "align", "difference", "stitch", "ImageIndex",
    # 카메라와 좌표
    "Camera", "PlaneMap", "rectify", "find_document", "scan",
    # 평가와 확장
    "evaluate", "Detector", "register", "create", "available",
    # 오류
    "SpotCVError", "ImageError", "LearnError", "StoreError", "SourceError",
    # 모듈
    "analytics", "datasets", "detectors", "enhance", "features", "geometry", "metrics", "quality", "recognize", "search",
]
