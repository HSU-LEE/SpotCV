"""등록 없이 쓰는 인식기들. 모두 detect(image)로 찾아요."""
from .codes import CodeDetector, make_qr
from .colors import ColorDetector
from .lines import LineDetector
from .markers import MarkerDetector, make_marker
from .motion import MotionDetector
from .shapes import ShapeDetector
from .template import TemplateDetector

__all__ = ["ColorDetector", "ShapeDetector", "LineDetector", "CodeDetector", "MarkerDetector", "MotionDetector", "TemplateDetector", "make_qr", "make_marker"]
