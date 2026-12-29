"""spotcv가 내는 오류. 모두 SpotCVError라서 하나로 잡을 수 있어요."""

__all__ = ["SpotCVError", "ImageError", "LearnError", "StoreError"]


class SpotCVError(Exception):
    """모든 spotcv 오류의 부모."""


class ImageError(SpotCVError, ValueError):
    """그림으로 쓸 수 없는 값."""


class LearnError(SpotCVError, ValueError):
    """등록할 수 없는 물건. 이유와 해결 방법이 글에 들어 있어요."""


class StoreError(SpotCVError, OSError):
    """등록 자료를 읽거나 쓸 수 없음."""
