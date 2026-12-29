"""그림을 읽고, 어떤 모양의 배열이든 BGR uint8로 맞춰요."""
from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np

from .errors import ImageError

__all__ = ["read", "write", "as_bgr", "fit_within", "to_original"]

MAX_SIDE = 32000        # 이보다 긴 그림은 OpenCV의 여러 기능이 받지 않아요.


def as_bgr(image) -> np.ndarray:
    """BGR uint8 (높이, 너비, 3) 배열. 이미 그렇다면 복사하지 않고 그대로 돌려줘요.

    받는 것: 파일 경로, 회색조, BGR, BGRA(투명한 곳은 흰색으로), PIL 그림(RGB로 보고, 휴대폰 사진의 회전 표시대로 돌려요),
    bool, uint16(0~65535), float(최댓값이 1 이하면 0~1, 아니면 0~255로 봐요).
    """
    if isinstance(image, (str, os.PathLike)):
        return read(image)
    if image is None:
        raise ImageError("그림이 없습니다(None). 파일 경로가 맞는지, 카메라가 그림을 주는지 확인하세요")
    if hasattr(image, "getbands") and hasattr(image, "convert"):       # PIL. 필수 의존성이 아니라서 모양으로 알아봐요.
        a = _from_pil(image)
    else:
        try:
            a = np.asarray(image)
        except ValueError as e:
            raise ImageError("그림의 줄마다 길이가 다릅니다. (높이, 너비, 3) 배열을 주세요") from e
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[2] not in (3, 4)):
        hint = (". 채널이 맨 앞에 있는 것 같으니 image.transpose(1, 2, 0)으로 바꿔 주세요" if a.ndim == 3 and a.shape[0] in (1, 3, 4)
                else ". 여러 장의 묶음이면 한 장씩 주세요" if a.ndim == 4 else "")
        raise ImageError(f"그림의 모양이 이상합니다: {a.shape}. (높이, 너비) 또는 (높이, 너비, 3 또는 4)여야 합니다{hint}")
    if 0 in a.shape:
        raise ImageError(f"빈 그림입니다: {a.shape}")
    _check_side(a.shape)
    a = _as_uint8(a)
    if a.ndim == 2:
        a = cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_GRAY2BGR)
    elif a.shape[2] == 4:
        alpha = a[..., 3:].astype(np.float32) / 255
        a = np.rint(a[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return np.ascontiguousarray(a)


def _check_side(shape):
    if max(shape[:2]) > MAX_SIDE:
        raise ImageError(f"그림이 너무 큽니다: {shape[1]}x{shape[0]}. 한 변이 {MAX_SIDE}px 이하여야 합니다")


def _from_pil(image):
    try:
        if image.getexif().get(0x0112, 1) != 1:         # 회전 표시. 파일을 읽을 때(read)와 같게 돌려요.
            from PIL import ImageOps
            image = ImageOps.exif_transpose(image)
        if image.mode[0] in "IF":                       # 16비트와 실수 그림. convert()는 255에서 잘라 버려요.
            return np.asarray(image)
        a = np.asarray(image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB"))
    except (OSError, SyntaxError) as e:                 # PIL은 쓸 때가 되어서야 파일을 읽어요.
        raise ImageError(f"PIL 그림을 읽을 수 없습니다. 파일이 깨진 것 같습니다 ({e})") from e
    return a[..., [2, 1, 0, 3] if a.shape[2] == 4 else [2, 1, 0]]


def _as_uint8(a):
    if a.dtype == np.uint8:
        return a
    if a.dtype == bool:
        return a.astype(np.uint8) * 255
    if a.dtype.kind == "u" and a.dtype.itemsize == 2:
        return (a >> 8).astype(np.uint8)
    if a.dtype.kind == "f":
        with np.errstate(over="ignore"):
            a = a.astype(np.float32)
        top = a.max()
        if not np.isfinite(top):        # 깊이 카메라의 빈 px(nan, inf)이 0~1인지 0~255인지를 바꾸지 않게 빼고 봐요.
            top = a.max(where=np.isfinite(a), initial=0)
            a = np.where(np.isnan(a), np.float32(0), a)
        return np.rint(np.clip(a * 255 if top <= 1 else a, 0, 255)).astype(np.uint8)
    if a.dtype.kind in "iu":
        return np.clip(a, 0, 255).astype(np.uint8)
    raise ImageError(f"그림의 자료형을 알 수 없습니다: {a.dtype}")


def read(path) -> np.ndarray:
    """사진 파일을 읽어요. cv2.imread와 달리 한글 경로도 되고, 실패하면 이유를 말해요.

    휴대폰 사진의 회전 표시(EXIF)대로 돌리고, png와 webp의 투명한 곳은 흰색으로 채워요.
    """
    path = Path(path)
    try:
        data = path.read_bytes()
    except (OSError, ValueError) as e:      # ValueError: 이름에 널 문자
        raise ImageError(f"사진을 읽을 수 없습니다: {path} ({getattr(e, 'strerror', None) or e})") from e
    image = _decode(data, cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise ImageError(f"사진 형식을 알 수 없습니다: {path} (깨졌거나, 너무 크거나, 모르는 형식입니다. jpg나 png로 바꿔 주세요)")
    _check_side(image.shape)
    if _may_be_clear(data):
        full = _decode(data, cv2.IMREAD_UNCHANGED)
        # 회전 표시는 IMREAD_COLOR에만 적용돼요. 색이 서로 다르면 투명도의 자리를 알 수 없으니 쓰지 않아요.
        if full is not None and full.ndim == 3 and full.shape[2] == 4 and np.array_equal(_as_uint8(full[..., :3]), image):
            return as_bgr(full)
    return image


def _decode(data, flags):
    try:
        return cv2.imdecode(np.frombuffer(data, np.uint8), flags)
    except cv2.error:
        return None


def _may_be_clear(data) -> bool:
    """머리말만 보고 투명도가 있을 수 있는 png나 webp인지"""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return data[25:26] in (b"\x04", b"\x06") or data.find(b"tRNS", 0, max(data.find(b"IDAT"), 0)) > 0
    return data[:4] == b"RIFF" and data[8:12] == b"WEBP" and (data[12:16] == b"VP8L" or data[12:16] == b"VP8X" and bool(data[20] & 16))


def write(path, image, quality: int | None = None) -> Path:
    """그림을 저장해요. 폴더가 없으면 만들고, 형식은 확장자로 정해요(없으면 .png를 붙여요).

    quality: jpg와 webp의 화질 1~100. None이면 OpenCV의 기본값(95)이에요.
    """
    path = Path(path)
    if not path.name:
        raise ImageError("저장할 파일 이름이 없습니다")
    if not path.suffix:
        path = path.with_name(path.name + ".png")
    try:
        options = [] if quality is None else [cv2.IMWRITE_WEBP_QUALITY if path.suffix.lower() == ".webp" else cv2.IMWRITE_JPEG_QUALITY, int(quality)]
        ok, data = cv2.imencode(path.suffix, as_bgr(image), options)
    except cv2.error as e:
        raise ImageError(f"이 형식으로는 저장할 수 없습니다: {path.suffix}") from e
    if not ok:
        raise ImageError(f"사진을 저장할 수 없습니다: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.tobytes())
    return path


def replace_file(path, data: bytes) -> None:
    """다 쓴 뒤에 한 번에 바꿔요. 도중에 끊기거나 여럿이 함께 써도, 예전 것이나 새것 하나가 온전히 남아요."""
    temporary = path.with_name(f".spotcv-{os.urandom(6).hex()}.tmp")
    try:
        with open(temporary, "xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())        # 전원이 갑자기 꺼져도 빈 파일이 되지 않게
        _when_free(lambda: os.replace(temporary, path))
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def read_file(path) -> bytes:
    """replace_file()로 쓰는 파일을 읽어요. 다른 프로그램이 바꾸는 중이면 끝나기를 기다려요."""
    return path.read_bytes() if path.is_dir() else _when_free(path.read_bytes)


def _when_free(job):
    """윈도우에서는 누가 읽는 동안 바꿀 수 없고, 바꾸는 동안 읽을 수 없어요. 1초까지 다시 해 봐요."""
    for left in reversed(range(20)):
        try:
            return job()
        except PermissionError:
            if os.name != "nt" or not left:
                raise
            time.sleep(0.05)


def fit_within(image, side: int):
    """긴 변이 side를 넘으면 줄여요. (그림, 배율)을 돌려주고, 배율로 나누면 원래 좌표예요.

    픽셀 한가운데끼리 맞추려면 to_original()을 쓰세요.
    """
    h, w = image.shape[:2]
    if max(h, w) <= side:
        return image, 1.0
    k = side / max(h, w)
    size = max(1, round(w * k)), max(1, round(h * k))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), k


def to_original(points, small_shape, full_shape) -> np.ndarray:
    """줄인 그림의 좌표를 원래 그림의 좌표로. 픽셀 한가운데가 (0, 0)인 규칙을 지켜요."""
    scale = np.array([full_shape[1] / small_shape[1], full_shape[0] / small_shape[0]])
    return (np.asarray(points, float) + 0.5) * scale - 0.5
