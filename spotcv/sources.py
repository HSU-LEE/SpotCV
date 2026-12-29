"""그림이 오는 곳. 무엇을 열든 for로 한 장씩 받아요.

    with open_source("video.mp4") as source:
        for frame in source:
            print(source.name, source.time)

다른 카메라(RealSense, 로봇 SDK, ROS)는 Source를 물려받아 read()와 close()만 쓰면 돼요.
"""
from __future__ import annotations

import glob
import os
import re
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

from .errors import SpotCVError, ImageError
from .image import as_bgr, read

__all__ = ["open_source", "Source", "SourceError", "Pictures", "Frames", "Video", "Camera", "PiCamera"]

PICTURES = (".jpg", ".jpeg", ".jpe", ".jp2", ".png", ".bmp", ".dib", ".webp", ".tif", ".tiff", ".pbm", ".pgm", ".ppm")
CAMERA_SIZE = 1280, 720     # 카메라에 부탁하는 크기. OpenCV의 기본값 640x480은 작은 물건에 모자라요.
WARM_UP_SEC = 1.0           # 카메라를 켠 뒤 노출과 색이 자리 잡는 시간
GIVE_UP_SEC = 2.0           # 카메라가 이만큼 그림을 못 주면 끊긴 것으로 봐요.
MOST = 0.9                  # 영상에서 적힌 장수의 이만큼도 못 읽었으면 깨진 것으로 보고 알려요. 적힌 장수가 조금 틀린 멀쩡한 영상도 있어요.
PICTURE_GAP_SEC = 0.1       # 폴더의 사진 사이의 시간으로 치는 값. 실제 시계를 쓰면 컴퓨터 빠르기에 따라 추적 결과가 달라져요.
LIVE_FPS = "카메라와 실시간 주소는 실제 시계를 보니 fps를 줄 수 없어요. fps는 영상 파일, 사진, 배열에 쓰세요"


class SourceError(SpotCVError, OSError):
    """그림을 받을 수 없음: 없는 파일, 열리지 않는 카메라나 영상."""


class Source:
    """모든 입력의 부모. for로 돌리거나 read()로 한 장씩 받아요. for가 끝나면 저절로 닫혀요."""
    live = False        # 카메라처럼 끝이 없고 놓친 그림은 다시 못 받는 것
    name = ""           # 마지막 그림의 이름: 파일 경로, "video.mp4#12", "camera0#12"
    time = None         # 마지막 그림의 시각(초). 카메라는 time.monotonic(), 영상은 영상 안의 위치, 사진 파일은 한 장에 0.1초.
                        # 배열은 언제 찍은 것인지 알 수 없어서 None이에요. fps를 주면 카메라 말고는 모두 장수 / fps

    def read(self) -> np.ndarray | None:
        """다음 그림(BGR). 끝났으면 None"""
        raise NotImplementedError

    def close(self) -> None:
        """카메라나 파일을 놓아 줘요. 여러 번 불러도 돼요."""

    def __iter__(self):
        return self

    def __next__(self):
        frame = self.read()
        if frame is None:
            self.close()
            raise StopIteration
        return frame

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class Pictures(Source):
    """사진 파일들. 읽지 못한 사진은 경고하고 건너뛰지만, 하나도 못 읽으면 ImageError예요."""

    def __init__(self, files, fps=None):
        self.files, self._gap = [Path(f) for f in files], 1 / fps if fps else PICTURE_GAP_SEC
        self._next, self._error, self._count = iter(self.files), None, 0

    def read(self):
        for path in self._next:
            try:
                frame = read(path)
            except ImageError as e:
                self._error = e
                if len(self.files) > 1:
                    warnings.warn(f"건너뛰었어요. {e}", RuntimeWarning, stacklevel=2)
                continue
            self.name, self.time = str(path), self._count * self._gap
            self._count += 1
            return frame
        if self._error is not None and not self._count:
            raise self._error
        return None

    def close(self):
        self._next = iter(())
        self._error = None


class Frames(Source):
    """배열(또는 as_bgr이 받는 것)을 차례로 주는 모든 것. 하나씩 꺼내니 끝이 없어도 돼요.

    배열에는 시각이 없어요. 꺼낸 때의 시계를 읽으면 컴퓨터 빠르기에 따라 속도가 달라지니, fps를 줘야만 time이 있어요.
    """

    def __init__(self, items, fps=None):
        self._items, self._fps, self._count = iter(items), fps, 0

    def read(self):
        for item in self._items:
            self._count += 1
            try:
                frame = as_bgr(item)
            except ImageError as e:
                raise ImageError(f"{self._count}번째 그림: {e}") from e
            self.name = str(item) if isinstance(item, (str, os.PathLike)) else f"#{self._count}"
            self.time = (self._count - 1) / self._fps if self._fps else None
            return frame
        return None

    def close(self):
        self._items = iter(())


class Video(Source):
    """영상 파일이나 주소(rtsp://, http:// 등)"""

    def __init__(self, where, fps=None):
        self._where = re.sub(r"(?<=://)[^/@]*@", "", str(where))        # 주소에 든 비밀번호를 이름과 오류에 남기지 않아요.
        self._cap = cv2.VideoCapture(_for_cv2(where))
        if not self._cap.isOpened():
            self.close()
            raise SourceError(f"영상을 열 수 없습니다: {self._where} (" + (
                "주소와 네트워크를 확인하세요)" if "://" in self._where else "깨졌거나 모르는 형식입니다. mp4로 바꿔 주세요)"))
        self.live = "://" in self._where and self._cap.get(cv2.CAP_PROP_FRAME_COUNT) <= 0
        if fps and self.live:
            self.close()
            raise ValueError(LIVE_FPS)
        self._given_fps, self._fps = fps, self._cap.get(cv2.CAP_PROP_FPS)
        self._count, self._expected = 0, self._cap.get(cv2.CAP_PROP_FRAME_COUNT)

    def read(self):
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok:
            if self._count == 0:
                raise SourceError(f"영상에서 그림을 한 장도 읽을 수 없습니다: {self._where}")
            if self._count < MOST * self._expected:
                warnings.warn(f"영상이 깨진 것 같아요. {self._expected:.0f}장 가운데 {self._count}장만 읽었어요: {self._where}", RuntimeWarning, stacklevel=2)
            self._expected = 0      # 한 번만 말해요.
            return None
        self._count += 1
        self.name = f"{self._where}#{self._count}"
        self.time = time.monotonic() if self.live else self._position()
        return as_bgr(frame)

    def _position(self):
        if self._given_fps:
            return (self._count - 1) / self._given_fps
        at = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if self._count == 1 or at > self.time:
            return at
        return self.time + (1 / self._fps if self._fps > 0 else 0.0)    # 시각을 모르는 영상은 장수로 세요.

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class Camera(Source):
    """OpenCV가 여는 카메라(USB, 노트북). 그림을 계속 못 받으면 조용히 끝나지 않고 SourceError를 내요."""
    live = True

    def __init__(self, index=0, size=None):
        self._index, self._count = index, 0
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            self.close()
            raise SourceError(f"카메라 {index}번을 열 수 없습니다. 번호와 연결, 카메라 권한을 확인하고, 카메라를 쓰는 다른 프로그램을 닫으세요")
        width, height = size or CAMERA_SIZE
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)       # 쌓아 둔 옛 그림 대신 지금 그림을 받아요.
        end = time.monotonic() + WARM_UP_SEC
        while time.monotonic() < end:
            if not self._cap.read()[0]:
                time.sleep(0.01)

    def read(self):
        end = time.monotonic() + GIVE_UP_SEC
        while self._cap is not None:
            ok, frame = self._cap.read()
            if ok:
                self._count += 1
                self.name, self.time = f"camera{self._index}#{self._count}", time.monotonic()
                return as_bgr(frame)
            if time.monotonic() > end:
                raise SourceError(f"카메라 {self._index}번이 그림을 주지 않습니다. 연결이 끊겼는지 확인하세요")
            time.sleep(0.01)
        return None

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class PiCamera(Source):
    """라즈베리파이 카메라(picamera2)"""
    live = True

    def __init__(self, size=None):
        self._cam, self._count = None, 0
        try:
            from picamera2 import Picamera2
        except ImportError as e:
            raise SourceError("picamera2가 없습니다. 라즈베리파이에서 'sudo apt install python3-picamera2'로 설치하세요") from e
        try:
            self._cam = Picamera2()
            self._cam.configure(self._cam.create_video_configuration(
                main={"size": tuple(size or CAMERA_SIZE), "format": "RGB888"}))         # 이름과 달리 메모리에는 BGR 차례예요.
            self._cam.start()
        except Exception as e:      # picamera2는 카메라가 없을 때 IndexError, RuntimeError 등 여러 오류를 내요.
            self.close()
            raise SourceError(f"라즈베리파이 카메라를 열 수 없습니다. 케이블과 다른 프로그램을 확인하세요 ({type(e).__name__}: {e})") from e
        time.sleep(WARM_UP_SEC)

    def read(self):
        if self._cam is None:
            return None
        frame = as_bgr(self._cam.capture_array())
        self._count += 1
        self.name, self.time = f"picamera2#{self._count}", time.monotonic()
        return frame

    def close(self):
        if self._cam is not None:
            self._cam.stop()
            self._cam.close()
            self._cam = None


def open_source(what, size=None, fps=None) -> Source:
    """무엇이든 열어서 Source로. 못 열면 이유를 담은 SourceError를 내요.

    what: 0이나 "0"                     카메라 번호 (이름이 숫자인 폴더는 "./0"으로)
          "picamera2"                   라즈베리파이 카메라
          "a.jpg", "shots/", "*.png"    사진 한 장, 폴더, 무늬. 이름 순서(2 다음에 10)로, 폴더 속 폴더는 "shots/**/*.jpg"로
          "a.mp4", "rtsp://..."         영상 파일이나 주소
          배열, 배열의 목록이나 generator, 경로의 목록, 이미 연 Source
    size: 카메라에 부탁할 (너비, 높이). 안 주면 1280x720이고, 카메라가 못 하면 가까운 크기가 와요. 사진과 영상에는 안 써요.
    fps: 영상 파일, 사진, 배열이 1초에 몇 장으로 찍은 것인지. 주면 source.time을 장수로 세요. 카메라는 실제 시계를 보니 줄 수 없어요.
         배열은 시각이 없으니, 속도나 머문 시간을 잴 거라면 여기나 Tracker(fps=)에 적어 주세요.
    """
    if fps is not None and not (np.isfinite(fps) and fps > 0):
        raise ValueError(f"fps는 0보다 커야 해요: {fps!r}")
    if isinstance(what, Source):
        if fps:
            raise ValueError("이미 연 Source에는 fps를 줄 수 없어요. 처음 열 때 주세요")
        return what
    if isinstance(what, (int, np.integer)) and not isinstance(what, bool) and what >= 0:
        return _camera(Camera, fps, int(what), size)
    if isinstance(what, (str, os.PathLike)):
        return _open_text(os.fspath(what), size, fps)
    if isinstance(what, np.ndarray):
        return Frames(what if what.ndim == 4 else [what], fps)
    if hasattr(what, "getbands"):       # PIL 그림
        return Frames([what], fps)
    if isinstance(what, (list, tuple)) and what and all(isinstance(w, (str, os.PathLike)) for w in what):
        return Pictures([f for w in what for f in picture_files(w)], fps)
    if hasattr(what, "__iter__") and not isinstance(what, (bytes, bytearray, dict)):
        return Frames(what, fps)
    raise SourceError(f"무엇을 열지 모르겠습니다: {what!r}. 카메라 번호, 파일, 폴더, 주소, 배열의 목록 중 하나를 주세요")


def _camera(kind, fps, *args) -> Source:
    if fps:         # 켜기 전에 알려요. 켜는 데 몇 초가 걸려요.
        raise ValueError(LIVE_FPS)
    return kind(*args)


def _open_text(text, size, fps):
    if text.isdecimal():
        return _camera(Camera, fps, int(text), size)
    if text.lower() == "picamera2":
        return _camera(PiCamera, fps, size)
    if "://" in text:
        return Video(text, fps)
    path = Path(text)
    if path.is_char_device():           # /dev/video0
        return _camera(Camera, fps, text, size)
    if path.is_file() and not _is_picture(path):
        return Video(path, fps)
    return Pictures(picture_files(text), fps)


def _is_picture(path):
    """확장자로 알아보고, 모르는 확장자면 내용을 봐요. gif는 움직이니까 영상이에요."""
    suffix = path.suffix.lower()
    return suffix in PICTURES or (suffix != ".gif" and cv2.haveImageReader(_for_cv2(path)))


def _for_cv2(path) -> str:
    """cv2에 줄 이름. UTF-8이 아닌 이름(리눅스의 옛 파일)을 그대로 주면 cv2가 오류도 없이 프로세스를 죽여요."""
    try:
        str(path).encode()
    except UnicodeEncodeError as e:
        raise SourceError(f"파일 이름이 UTF-8이 아니라서 열 수 없습니다: {str(path)!r}. 이름을 바꿔 주세요") from e
    return str(path)


def picture_files(where) -> list[Path]:
    """파일 하나, 폴더, 무늬("shots/*.jpg", "shots/**/*.jpg")에 맞는 사진 파일들. 이름 순서로"""
    text = os.fspath(where)
    path = Path(text)
    if text and path.is_file():         # 이름에 [ ]가 든 파일도 있어서 무늬보다 먼저 봐요.
        return [path]
    if text and path.is_dir():
        found = path.iterdir()
    elif any(c in text for c in "*?["):
        found = map(Path, glob.glob(text, recursive=True))
    else:
        raise SourceError(f"파일이나 폴더가 없습니다: {text!r}")
    files = [p for p in found if p.suffix.lower() in PICTURES and not p.name.startswith(".") and p.is_file()]
    if not files:
        raise SourceError(f"사진이 없습니다: {text} (읽을 수 있는 것: {' '.join(PICTURES)}. 영상은 파일을 하나씩 주세요)")
    return sorted(files, key=_natural)


def _natural(path):
    """사람이 세는 순서: 2 다음에 10. 같으면 글자 그대로의 순서"""
    return [[int(t) if t.isdecimal() else t.casefold() for t in re.split(r"(\d+)", part)] for part in path.parts], str(path)
