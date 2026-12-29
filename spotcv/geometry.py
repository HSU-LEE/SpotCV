"""카메라 보정, 화면과 실제 좌표 바꾸기, 문서 펴기.

    camera = Camera.calibrate(pictures, board=(9, 6), square=25)       # 체스판 사진 3장 이상
    straight = camera.undistort(image)                                 # 휜 직선이 펴져요.

    table = PlaneMap.from_points(pixels, world)                        # 바닥이나 책상 위의 점 4개 이상
    x, y = table.to_world(detection)                                   # 화면에서 찾은 것의 실제 자리

    page = scan("receipt.jpg")                                         # 문서를 찾아 반듯하고 하얗게
"""
from __future__ import annotations

import json
import os
import warnings
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from .enhance import _paper_light
from .errors import ImageError, LearnError, StoreError
from .features import _resize_matrix
from .image import MAX_SIDE, as_bgr, fit_within, replace_file, to_original
from .types import Detection

__all__ = ["Camera", "PlaneMap", "order_corners", "rectify", "find_document", "scan"]

MIN_BOARDS = 3              # 체스판 사진이 이보다 적으면 초점 거리가 정해지지 않아요.
BOARD_SIDE = 1600           # 이보다 큰 사진은 줄여서 체스판을 찾고, 원래 크기에서 다듬어요(12MP에서 몇 배 빨라요).
FOCAL_SHIFT = 1.25          # 초점 거리를 이만큼 틀리게 했을 때
FOCAL_RISE = 1.5            # 오차가 이만큼은 커져야 사진들이 초점 거리를 정해 준다고 봐요.
DISTORTION_SIZES = (4, 5, 8, 12, 14)        # OpenCV가 받는 왜곡 계수의 수
UNDISTORT_STEPS = 20        # 왜곡을 거꾸로 푸는 뉴턴법의 반복. 보통 렌즈는 4번이면 1/1000px 안으로 들어와요.
UNDISTORT_PX = 0.1          # 다 풀고도 이만큼(px) 어긋나면 렌즈 모델로는 나올 수 없는 자리예요.

OUTLIER_PX = 3.0            # 평면에서 이보다 벗어난 점은 잘못 찍은 점으로 봐요(px).
FLAT_RATIO = 0.01           # 점들의 (짧은 폭 / 긴 폭)이 이보다 작으면 한 줄로 봐요.
FAR_SCALE = 0.25            # top_view는 기준 자리보다 4배 넘게 작게 보이는 먼 곳을 빼요.
MAX_PIXELS = 200_000_000    # 펴 낸 그림이 이보다 크면 메모리가 모자라기 쉬워서 멈춰요(600MB).


# ---------------------------------------------------------------- 함께 쓰는 것
def _as_points(points, dims=2, name="점"):
    """((N, dims) float64, 점 하나였는지)"""
    try:
        a = np.asarray(points, np.float64)
    except (TypeError, ValueError):
        a = np.empty((0, 0))
    if a.shape == (0,):         # 아무것도 못 찾은 빈 목록
        a = np.empty((0, dims))
    single = a.shape == (dims,)
    if single:
        a = a[None]
    elif a.ndim == 3 and a.shape[1:] == (1, dims):      # OpenCV가 주는 (N, 1, 2)
        a = a[:, 0]
    if a.ndim != 2 or a.shape[1] != dims:
        raise ValueError(f"{name}은 {'(x, y)' if dims == 2 else '(x, y, z)'} 하나이거나 (N, {dims}) 배열이어야 해요")
    return a, single


def _warp(H, points):
    """평면 변환. 지평선 너머(나누는 값이 0 이하)는 뜻이 없어서 nan이에요."""
    p = np.c_[points, np.ones(len(points))] @ H.T
    w = np.where(p[:, 2] > 1e-9, p[:, 2], np.nan)
    return p[:, :2] / w[:, None]


def _flatten(bgr, to_image, size, flags=cv2.INTER_LINEAR, border=cv2.BORDER_CONSTANT):
    """결과의 px를 그림의 px로 옮기는 3x3으로 펴요. 많이 줄일 때는 그림을 먼저 줄여서 가는 줄이 깨지지 않게 해요."""
    (w, h), N = size, to_image
    if w * h > MAX_PIXELS or max(w, h) > MAX_SIDE:
        raise ValueError(f"결과가 {w}x{h}로 너무 커요. scale이나 size를 줄이거나 범위를 좁혀 주세요")
    depth = np.array([(0, 0, 1), (w - 1, 0, 1), (w - 1, h - 1, 1), (0, h - 1, 1)]) @ N[2]
    if depth.min() > 0:
        step = np.sqrt(abs(np.linalg.det(N)) / depth.max() ** 3)        # 결과의 1px이 그림의 몇 px인지. 가장 촘촘한 곳에서 재요.
        if step > 1.4:
            small, _ = fit_within(bgr, max(1, round(max(bgr.shape[:2]) / step * 1.2)))
            N, bgr = np.linalg.inv(_resize_matrix(small.shape, bgr.shape)) @ N, small
    return cv2.warpPerspective(bgr, N, (w, h), flags=flags | cv2.WARP_INVERSE_MAP, borderMode=border)


def _write_json(path, kind, values):
    """도중에 끊겨도 앞서 저장한 것이 남아요."""
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        replace_file(path, json.dumps({"type": kind, **values}, indent=2).encode())
    except OSError as e:
        raise StoreError(f"저장할 수 없어요: {path} ({e.strerror or e})") from e
    return path


def _read_json(path, kind, build):
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d["type"] != kind:
            raise ValueError(f"{d['type']} 파일이에요")
        return build(d)
    except OSError as e:
        raise StoreError(f"읽을 수 없어요: {path} ({e.strerror or e})") from e
    except (KeyError, TypeError, ValueError, OverflowError) as e:
        raise StoreError(f"{kind} 파일이 아니거나 깨졌어요: {path} ({e})") from e


# ---------------------------------------------------------------- 카메라
class Camera:
    """카메라의 초점 거리와 렌즈 왜곡.

        camera = Camera.calibrate(["a.jpg", "b.jpg", "c.jpg", ...], board=(9, 6), square=25)
        camera.save("camera.json")

    matrix      3x3 [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], 단위 px
    distortion  OpenCV 순서의 왜곡 계수 (k1, k2, p1, p2, k3, ...)
    size        보정한 그림의 (너비, 높이). 모르면 None
    error       보정할 때 남은 오차(rms px). 보통 0.5보다 작으면 좋아요. 보정한 것이 아니면 None
    skipped     체스판을 못 찾아서 뺀 사진의 순서(0부터)
    """

    def __init__(self, matrix, distortion=None, size=None):
        K = np.array(matrix, np.float64)
        if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], (0, 0, 1)):
            raise ValueError("matrix는 [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] 모양이고 fx, fy가 0보다 커야 해요")
        d = np.zeros(5) if distortion is None else np.array(distortion, np.float64).ravel()
        if len(d) not in DISTORTION_SIZES or not np.isfinite(d).all():
            raise ValueError(f"distortion에는 유한한 수가 {', '.join(map(str, DISTORTION_SIZES))}개 중 하나만큼 있어야 해요")
        if size is not None:
            size = tuple(int(v) for v in size)
            if len(size) != 2 or min(size) < 1:
                raise ValueError("size는 (너비, 높이)이고 1 이상이어야 해요")
        self.matrix, self.distortion, self.size = K, d, size
        self.error: float | None = None
        self.skipped: list[int] = []

    @classmethod
    def calibrate(cls, images, board=(9, 6), square=25.0) -> "Camera":
        """체스판을 여러 각도로 찍은 사진으로 카메라를 보정해요.

            camera = Camera.calibrate(sorted(Path("board").glob("*.jpg")), board=(9, 6), square=25)

        board는 **안쪽 모서리**의 수(칸 수에서 1을 뺀 값), square는 한 칸의 길이예요. 이 길이의 단위가 project()의 단위가 돼요.
        판을 못 찾은 사진은 경고하고 빼요. 10장 안팎을, 판을 서로 다른 쪽으로 30도쯤 기울이고 화면 구석까지 채워 찍으면 좋아요.
        """
        cols, rows = _board_size(board)
        if not (np.isfinite(square) and square > 0):
            raise ValueError("square(한 칸의 길이)는 0보다 커야 해요")
        if isinstance(images, (str, os.PathLike)) or (isinstance(images, np.ndarray) and images.ndim < 4):
            raise ValueError("사진 하나가 아니라 사진 목록을 주세요")
        size, found, skipped = None, [], []
        for i, image in enumerate(images):
            gray = cv2.cvtColor(as_bgr(image), cv2.COLOR_BGR2GRAY)
            if size is not None and gray.shape[::-1] != size:
                raise ImageError(f"{i}번째 사진의 크기가 달라요: {gray.shape[::-1]}, 앞 사진은 {size}. 같은 카메라, 같은 크기로 찍어 주세요")
            size = gray.shape[::-1]
            corners = _board_corners(gray, (cols, rows))
            if corners is None:
                skipped.append(i)
            else:
                found.append(corners)
        where = f"체스판(안쪽 모서리 {cols}x{rows})을 못 찾은 사진: {', '.join(map(str, skipped))}번째(0부터)" if skipped else ""
        if len(found) < MIN_BOARDS:
            raise LearnError(f"체스판이 보이는 사진이 {MIN_BOARDS}장 이상 필요한데 {len(found)}장이에요. {where or '사진을 더 찍어 주세요'}. "
                             "board는 칸 수가 아니라 안쪽 모서리 수(칸 수 - 1)이고, 판 둘레에 흰 여백이 보여야 해요")
        if skipped:
            warnings.warn(where + ". 나머지로 보정했어요", UserWarning, stacklevel=2)

        grid = np.zeros((cols * rows, 3), np.float32)
        grid[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2) * square
        flat = LearnError("사진들의 각도가 비슷해서 초점 거리를 정할 수 없어요. 판을 앞뒤, 좌우로 30도쯤씩 기울여 더 찍어 주세요")
        try:
            # k3는 화면 구석까지 채운 사진이 많아야 정해져서 0으로 둬요.
            fix = cv2.CALIB_FIX_K3
            rms, K, d = cv2.calibrateCamera([grid] * len(found), found, size, None, None, flags=fix)[:3]
            # 초점 거리를 일부러 틀리게 해도 오차가 그대로면, 사진들이 초점 거리를 정해 주지 못하는 거예요.
            fix |= cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_FOCAL_LENGTH
            guess = K * (np.eye(3) * (FOCAL_SHIFT - 1) + 1)
            guess[2, 2] = 1
            wrong = cv2.calibrateCamera([grid] * len(found), found, size, guess, d.copy(), flags=fix)[0]
        except cv2.error as e:
            raise flat from e
        if not wrong > FOCAL_RISE * rms:
            raise flat
        camera = cls(K, d, size)
        camera.error, camera.skipped = float(rms), skipped
        return camera

    @classmethod
    def from_fov(cls, size, horizontal_deg) -> "Camera":
        """제품 설명에 적힌 가로 화각으로 어림한 카메라. 왜곡은 없다고 봐요.

            camera = Camera.from_fov((1280, 720), 70)
        """
        if not 0 < horizontal_deg < 180:
            raise ValueError("가로 화각은 0도와 180도 사이여야 해요")
        w, h = size
        f = w / 2 / np.tan(np.radians(horizontal_deg) / 2)
        return cls([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]], size=size)

    def undistort(self, image) -> np.ndarray:
        """렌즈 때문에 휜 그림을 펴요. 초점 거리와 크기는 그대로예요.

            straight = camera.undistort(image)

        보정한 크기와 다른 그림은 가로세로 비율이 같을 때만 받아요.
        """
        bgr = as_bgr(image)
        return cv2.undistort(bgr, self._matrix_for(bgr), self.distortion)

    def undistort_points(self, points) -> np.ndarray:
        """휜 그림의 점이 undistort()한 그림에서는 어디인지. 점 하나를 주면 하나를 돌려줘요.

            camera.undistort_points([(12, 30), (600, 400)])

        렌즈 모델로는 나올 수 없는, 화면에서 한참 벗어난 점은 nan이에요. 점은 보정한 크기(size)의 px로 주세요.
        """
        points, single = _as_points(points)
        flat = self._normalized(points) * self.matrix[[0, 1], [0, 1]] + self.matrix[:2, 2]
        return flat[0] if single else flat

    def project(self, points3d, rvec=(0, 0, 0), tvec=(0, 0, 0)) -> np.ndarray:
        """3차원 점이 화면 어디에 보이는지(px). 카메라 뒤에 있는 점은 nan이에요.

            camera.project([(0, 0, 0), (25, 0, 0)], rvec, tvec)

        rvec(회전 벡터)와 tvec은 물건 좌표를 카메라 좌표(x 오른쪽, y 아래, z 앞)로 옮겨요. 안 주면 이미 카메라 좌표로 봐요.
        """
        points, single = _as_points(points3d, 3, "3차원 점")
        rvec, tvec = (np.asarray(v, np.float64).reshape(-1) for v in (rvec, tvec))
        if rvec.shape != (3,) or tvec.shape != (3,):
            raise ValueError("rvec과 tvec에는 수가 3개씩 있어야 해요")
        if not len(points):
            return np.empty((0, 2))
        px = cv2.projectPoints(points, rvec, tvec, self.matrix, self.distortion)[0].reshape(-1, 2)
        px[(points @ cv2.Rodrigues(rvec)[0].T + tvec)[:, 2] <= 0] = np.nan
        return px[0] if single else px

    def ray(self, points) -> np.ndarray:
        """화면의 점이 바라보는 방향. 카메라 좌표(x 오른쪽, y 아래, z 앞)의 길이 1인 화살표예요. 렌즈 모델 밖의 점은 nan이에요.

            camera.ray((640, 360))      # 화면 한가운데면 거의 (0, 0, 1)
        """
        points, single = _as_points(points)
        d = np.c_[self._normalized(points), np.ones(len(points))]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return d[0] if single else d

    def save(self, path) -> Path:
        """JSON으로 저장해요. `camera.save("camera.json")`"""
        return _write_json(path, "spotcv.Camera", {"matrix": self.matrix.tolist(), "distortion": self.distortion.tolist(),
                                                     "size": self.size, "error": self.error, "skipped": self.skipped})

    @classmethod
    def load(cls, path) -> "Camera":
        """저장한 카메라를 읽어요. `camera = Camera.load("camera.json")`"""
        def build(d):
            camera = cls(d["matrix"], d["distortion"], d["size"])
            camera.error, camera.skipped = None if d["error"] is None else float(d["error"]), list(d["skipped"])
            return camera
        return _read_json(path, "spotcv.Camera", build)

    def _matrix_for(self, image):
        h, w = image.shape[:2]
        if self.size is None or self.size == (w, h):
            return self.matrix
        kx, ky = w / self.size[0], h / self.size[1]
        if abs(kx / ky - 1) > 0.01:
            raise ImageError(f"그림의 가로세로 비율이 보정한 카메라와 달라요: {w}x{h}, 보정은 {self.size[0]}x{self.size[1]}")
        return np.array([[kx, 0, (kx - 1) / 2], [0, ky, (ky - 1) / 2], [0, 0, 1]]) @ self.matrix

    def _normalized(self, points):
        """px를 왜곡이 없는 (x/z, y/z)로"""
        if not len(points):
            return np.empty((0, 2))
        f = self.matrix[[0, 1], [0, 1]]
        flat = (points - self.matrix[:2, 2]) / f
        if not self.distortion.any():
            return flat
        # cv2.undistortPoints는 5번만 반복해서 화면 구석이 덜 맞고, 많이 휜 렌즈에서는 엉뚱한 값을 줘요. 그래서 뉴턴법으로 풀어요.
        for _ in range(UNDISTORT_STEPS):
            seen, slope = cv2.projectPoints(np.c_[flat, np.ones(len(flat))], np.zeros(3), np.zeros(3), self.matrix, self.distortion)[:2]
            (a, b), (c, d) = slope[:, 3:5].reshape(-1, 2, 2).transpose(1, 2, 0)        # z가 1이라 tvec으로 미분한 것과 같아요.
            off = points - seen.reshape(-1, 2)
            det = a * d - b * c
            lost = ~((det > 0) & (np.abs(off).max(axis=1) < 1e6))      # 렌즈 모델이 접히는 곳을 넘어갔어요.
            det[lost] = np.nan
            flat = flat + np.stack([d * off[:, 0] - b * off[:, 1], a * off[:, 1] - c * off[:, 0]], axis=1) / det[:, None]
        flat[~(np.abs(off).max(axis=1) < UNDISTORT_PX)] = np.nan
        return flat

    def __repr__(self):
        K = self.matrix
        return (f"Camera(f=({K[0, 0]:.1f}, {K[1, 1]:.1f}), center=({K[0, 2]:.1f}, {K[1, 2]:.1f}), size={self.size}"
                + (f", error={self.error:.2f}px)" if self.error is not None else ")"))


def _board_size(board):
    try:
        cols, rows = (int(v) for v in board)
    except (TypeError, ValueError):
        cols = rows = 0
    if min(cols, rows) < 3:
        raise ValueError("board는 체스판 안쪽 모서리의 (가로 수, 세로 수)이고 둘 다 3 이상이어야 해요. 예: (9, 6)")
    return cols, rows


def _board_corners(gray, board):
    """체스판 안쪽 모서리 (N, 1, 2) float32. 못 찾으면 None"""
    small, k = fit_within(gray, BOARD_SIDE)
    ok, corners = False, None
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, corners = cv2.findChessboardCornersSB(small, board, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY)
    rough = not ok
    if not ok:      # 새 방식은 흐리거나 여백이 좁은 판을 가끔 놓쳐요.
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
        ok, corners = cv2.findChessboardCorners(small, board, flags=flags)
    if not ok:
        return None
    corners = to_original(corners.reshape(-1, 2), small.shape, gray.shape).astype(np.float32)
    if rough or k < 1:
        grid = corners.reshape(board[1], board[0], 2)
        gap = min(np.linalg.norm(np.diff(grid, axis=a), axis=2).min() for a in (0, 1))
        half = int(np.clip(gap / 4, 2, 15))         # 옆 모서리가 들어오지 않는 창
        cv2.cornerSubPix(gray, corners, (half, half), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001))
    return corners.reshape(-1, 1, 2)


# ---------------------------------------------------------------- 평면
class PlaneMap:
    """평평한 면(책상, 바닥, 벽) 위에서 화면의 px와 실제 좌표를 서로 바꿔요.

        table = PlaneMap.from_points([(102, 80), (560, 95), (610, 400), (60, 390)], [(0, 0), (600, 0), (600, 400), (0, 400)])
        x, y = table.to_world((320, 240))
        table.distance((100, 100), (300, 100))      # 실제 거리

    실제 좌표의 단위는 준 그대로예요(mm를 주면 mm). 카메라나 면이 움직이면 다시 만들어야 해요.
    면에서 떠 있는 높은 물건의 윗부분은 어긋나고, 렌즈가 많이 휘면 먼저 Camera.undistort()로 펴는 것이 좋아요.

    matrix      px를 실제 좌표로 옮기는 3x3
    error       쓴 점들이 어긋난 정도(rms, 실제 단위). 점이 4개면 늘 0이라서 뜻이 없어요.
    skipped     다른 점들과 맞지 않아서 뺀 점의 순서(0부터)
    """

    def __init__(self, matrix, reference=(0, 0)):
        """보통은 from_points()나 from_marker()로 만들어요. reference는 확실히 면 위에 있는 화면의 점이에요."""
        H = np.array(matrix, np.float64)
        if H.shape != (3, 3) or not np.isfinite(H).all():
            raise ValueError("matrix는 유한한 수로 된 3x3이어야 해요")
        reference = tuple(float(v) for v in reference)
        if len(reference) != 2 or not np.isfinite(reference).all():
            raise ValueError("reference는 화면의 점 (x, y)이어야 해요")
        w = H[2] @ (*reference, 1)
        if abs(w) < 1e-12 or abs(np.linalg.det(H / w)) < 1e-300:
            raise ValueError("matrix를 거꾸로 풀 수 없거나, reference가 지평선 위에 있어요")
        self.matrix = H / w             # 기준점에서 나누는 값이 1. 그래서 지평선 너머는 0 이하가 돼요.
        self.reference = reference
        self.error = 0.0
        self.skipped: list[int] = []

    @classmethod
    def from_points(cls, pixels, world) -> "PlaneMap":
        """화면의 점과 그 점의 실제 좌표로 만들어요. 순서만 서로 맞으면 돼요.

            table = PlaneMap.from_points(pixels, world)     # 둘 다 (N, 2), N은 4 이상

        6개 이상이면 잘못 찍은 점을 골라내요. 점을 넓게 퍼뜨릴수록 정확해요.
        """
        p, q = _as_points(pixels, name="화면의 점")[0], _as_points(world, name="실제 좌표")[0]
        if len(p) != len(q):
            raise ValueError(f"화면의 점은 {len(p)}개, 실제 좌표는 {len(q)}개예요. 수가 같아야 해요")
        if len(p) < 4:
            raise LearnError(f"점이 4개 이상 필요한데 {len(p)}개예요")
        if not (np.isfinite(p).all() and np.isfinite(q).all()):
            raise ValueError("점에 nan이나 무한대가 있어요")
        if _in_a_row(p) or _in_a_row(q):
            raise LearnError("점들이 거의 한 줄에 있거나 겹쳐서 면을 정할 수 없어요. 네 귀퉁이처럼 넓게 퍼진 점을 주세요")

        # 좌표가 크거나 멀리 있어도 정확하도록, 가운데를 0으로 옮기고 크기를 1쯤으로 맞춰서 풀어요.
        (a, A), (b, B) = _centered(p), _centered(q)
        used = np.ones(len(p), bool)
        if len(p) >= 6:     # 5개까지는 어느 점이 틀렸는지 알 수 없어요.
            _, mask = cv2.findHomography(b, a, cv2.RANSAC, OUTLIER_PX * A[0, 0], maxIters=5000, confidence=0.9999)
            used = mask.ravel().astype(bool) if mask is not None else ~used
            if used.sum() < max(5, len(p) / 2) or _in_a_row(p[used]) or _in_a_row(q[used]):
                raise LearnError("점들이 한 평면으로 맞지 않아요. 화면의 점과 실제 좌표의 순서가 같은지 확인해 주세요")
        H = cv2.findHomography(b[used], a[used], 0)[0]
        crossed = LearnError("점의 순서가 서로 맞지 않아요. 같은 순서로(예: 왼쪽 위부터 시계 방향으로) 적었는지 확인해 주세요")
        if H is None or abs(np.linalg.det(H)) < 1e-12:
            raise crossed
        plane = cls(np.linalg.inv(B) @ np.linalg.inv(H) @ A, p[used].mean(axis=0))
        off = np.linalg.norm(plane.to_world(p[used]) - q[used], axis=1)
        if np.isnan(off).any():         # 점들 사이로 지평선이 지나가면 순서가 꼬인 거예요.
            raise crossed
        plane.error, plane.skipped = float(np.sqrt((off ** 2).mean())), np.flatnonzero(~used).tolist()
        return plane

    @classmethod
    def from_marker(cls, detection, size) -> "PlaneMap":
        """면에 붙인 정사각형 마커 하나로 만들어요. size는 마커 한 변의 실제 길이예요.

            table = PlaneMap.from_marker(spotcv.detect(image, "marker")[0], size=50)

        마커의 첫 꼭짓점이 (0, 0), 둘째 꼭짓점 쪽이 x, 넷째 꼭짓점 쪽이 y예요. 마커에서 멀수록 부정확해요.
        """
        corners = getattr(detection, "polygon", detection)
        if len(corners) != 4:
            raise ValueError(f"꼭짓점이 4개인 마커가 필요한데 {len(corners)}개예요")
        if not (np.isfinite(size) and size > 0):
            raise ValueError("size(마커 한 변의 길이)는 0보다 커야 해요")
        return cls.from_points(corners, [(0, 0), (size, 0), (size, size), (0, size)])

    def to_world(self, points) -> np.ndarray:
        """화면의 점을 실제 좌표로. Detection을 주면 그 한가운데예요. 지평선 너머는 nan이에요.

            table.to_world((320, 240))              # (2,)
            table.to_world(detections)              # (N, 2)
        """
        if isinstance(points, Detection):
            return self._center_of(points)
        if isinstance(points, (list, tuple)) and any(isinstance(p, Detection) for p in points):
            return np.array([self.to_world(p) for p in points])
        p, single = _as_points(points)
        out = _warp(self.matrix, p)
        return out[0] if single else out

    def to_pixels(self, points) -> np.ndarray:
        """실제 좌표를 화면의 점으로. 카메라 뒤쪽은 nan이에요. `table.to_pixels([(0, 0), (100, 0)])`"""
        p, single = _as_points(points)
        out = _warp(self._inverse(), p)
        return out[0] if single else out

    def distance(self, p, q):
        """화면의 두 점(또는 Detection) 사이의 실제 거리. 점을 여러 개씩 주면 짝마다 재요.

            table.distance((100, 100), (300, 100))
        """
        d = np.linalg.norm(self.to_world(p) - self.to_world(q), axis=-1)
        return float(d) if d.ndim == 0 else d

    def visible_area(self, image) -> tuple[float, float, float, float]:
        """그림에 보이는 면의 실제 범위 (x0, y0, x1, y1). 지평선에 가까워 아주 작게 보이는 먼 곳은 빼요.

            x0, y0, x1, y1 = table.visible_area(image)
        """
        h, w = as_bgr(image).shape[:2]
        p = np.stack(np.meshgrid(np.linspace(0, w - 1, 65), np.linspace(0, h - 1, 65)), -1).reshape(-1, 2)
        p = np.r_[p, [self.reference]]
        depth = p @ self.matrix[2, :2] + self.matrix[2, 2]      # 기준점이 1. 길이가 보이는 크기는 depth^1.5에 비례해요.
        world = _warp(self.matrix, p[depth > FAR_SCALE ** (2 / 3)])
        return tuple(float(v) for v in (*world.min(axis=0), *world.max(axis=0)))

    def top_view(self, image, scale=None, area=None) -> np.ndarray:
        """면을 바로 위에서 내려다본 그림.

            flat = table.top_view(image, scale=2, area=(0, 0, 600, 400))        # 1mm가 2px인 1200x800 그림

        scale   실제 길이 1이 몇 px인지. 안 주면 원래 그림과 비슷한 크기로 보이게 해요.
        area    실제 범위 (x0, y0, x1, y1). 안 주면 visible_area()예요.
        그림의 (u, v)는 실제 (x0 + u/scale, y0 + v/scale)이에요. 실제 좌표의 y가 화면 위쪽이면
        글자가 뒤집히지 않도록 y1이 맨 위로 가요: (x0 + u/scale, y1 - v/scale).
        """
        bgr = as_bgr(image)
        area = tuple(float(v) for v in (self.visible_area(bgr) if area is None else area))
        x0, y0, x1, y1 = area if len(area) == 4 else (np.nan,) * 4
        if not (np.isfinite([x0, y0, x1, y1]).all() and x1 > x0 and y1 > y0):
            raise ValueError("area는 (x0, y0, x1, y1)이고 x0 < x1, y0 < y1이어야 해요")
        det = np.linalg.det(self.matrix)
        if scale is None:       # 기준 자리의 크기를 지키되, 원래 그림의 두 배를 넘지 않게
            scale = min(abs(det) ** -0.5, 2 * max(bgr.shape[:2]) / max(x1 - x0, y1 - y0))
        if not (np.isfinite(scale) and scale > 0):
            raise ValueError("scale은 0보다 커야 해요")
        w, h = (max(1, int(round(v * scale))) for v in (x1 - x0, y1 - y0))
        flip = det < 0
        to_world = np.array([[1 / scale, 0, x0], [0, (-1 if flip else 1) / scale, y1 if flip else y0], [0, 0, 1]])
        M = self._inverse() @ to_world
        out = _flatten(bgr, M, (w, h))
        depth = M[2, 0] * np.arange(w) + M[2, 2]
        for y in range(h):              # 카메라 뒤쪽이 거꾸로 비치는 것을 막아요. 큰 그림에서 메모리를 아끼려고 한 줄씩 해요.
            out[y, depth + M[2, 1] * y <= 0] = 0
        return out

    def save(self, path) -> Path:
        """JSON으로 저장해요. `table.save("table.json")`"""
        return _write_json(path, "spotcv.PlaneMap", {"matrix": self.matrix.tolist(), "reference": self.reference,
                                                       "error": self.error, "skipped": self.skipped})

    @classmethod
    def load(cls, path) -> "PlaneMap":
        """저장한 것을 읽어요. `table = PlaneMap.load("table.json")`"""
        def build(d):
            plane = cls(d["matrix"], d["reference"])
            plane.error, plane.skipped = float(d["error"]), list(d["skipped"])
            return plane
        return _read_json(path, "spotcv.PlaneMap", build)

    def _inverse(self):
        H = np.linalg.inv(self.matrix)
        return H / (H[2] @ (*_warp(self.matrix, np.array([self.reference]))[0], 1))

    def _center_of(self, d):
        """비스듬히 보면 화면의 한가운데와 실제 한가운데가 달라서, 둘레를 옮긴 뒤에 가운데를 구해요."""
        world = _warp(self.matrix, d.polygon.astype(np.float64))
        if np.isnan(world).any():
            return np.full(2, np.nan)
        mid = world.mean(axis=0)
        return mid + Detection("", 1, world - mid).center

    def __repr__(self):
        return f"PlaneMap(error={self.error:.3g}, skipped={self.skipped})"


def _in_a_row(p):
    """한 점을 빼면 나머지가 모두 한 줄에 있는지. 그러면 평면 변환이 하나로 정해지지 않아요."""
    p = p - p.mean(axis=0)
    n = len(p) - 1
    rest = (p.T @ p) - p[:, :, None] * p[:, None, :]       # 하나씩 뺀 나머지의 흩어짐 (평균은 -p/n)
    spread = np.linalg.eigvalsh(rest / n - (p / n)[:, :, None] * (p / n)[:, None, :])
    return bool((spread[:, 0] <= FLAT_RATIO ** 2 * spread[:, 1]).any())


def _centered(p):
    """(가운데가 0이고 크기가 1쯤인 점, 그렇게 옮기는 3x3)"""
    mid = p.mean(axis=0)
    k = 1 / np.abs(p - mid).max()
    return (p - mid) * k, np.array([[k, 0, -mid[0] * k], [0, k, -mid[1] * k], [0, 0, 1]])


# ---------------------------------------------------------------- 문서
WORK_SIDE = 640             # 문서를 찾을 때의 긴 변(px). 마지막에 원래 크기에서 다듬어요.
FOCAL_RANGE = (0.5, 2.5)    # 그럴듯한 (초점 거리 / 긴 변). 벗어나면 1로 봐요. 휴대폰은 0.7~1.3쯤이에요.


def order_corners(points) -> np.ndarray:
    """네 점을 화면에서 왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래 순서로 놓아요. (4, 2) float64

        order_corners([(300, 20), (10, 15), (5, 200), (310, 190)])
    """
    p = _as_points(points, name="꼭짓점")[0]
    if len(p) != 4 or not np.isfinite(p).all():
        raise ValueError(f"꼭짓점은 유한한 점 4개여야 해요. 받은 것: {len(p)}개")
    mid = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(*(p - mid).T[::-1]), kind="stable")]        # y가 아래쪽이라 화면에서는 시계 방향
    side = np.roll(p, -1, axis=0) - p
    turn = side[:, 0] * np.roll(side[:, 1], -1) - side[:, 1] * np.roll(side[:, 0], -1)
    if turn.min() <= 1e-3 * (side ** 2).sum(axis=1).max():
        raise ValueError("네 점이 볼록한 사각형을 이루지 않아요. 한 줄에 있거나 겹친 점이 있어요")
    # 직사각형이면 45도까지 돌아가도 왼쪽 위가 x+y가 가장 작아요. 꼭 45도면 위쪽 점부터예요.
    first = min(range(4), key=lambda i: (round(p[i].sum(), 3), p[i, 1]))
    return np.roll(p, -first, axis=0)


def _aspect(corners, shape):
    """비스듬히 찍힌 직사각형의 진짜 (너비 / 높이). 그림 한가운데가 렌즈 한가운데라고 봐요.

    Zhang & He, "Whiteboard scanning and image enhancement"의 방법이에요. 거의 정면이면 초점 거리가
    정해지지 않는 대신 결과에 영향도 거의 없어서, 보통 카메라의 값을 써요.
    """
    long = max(shape[:2])
    m = np.c_[(corners - (np.array(shape[1::-1]) - 1) / 2) / long, np.ones(4)]
    tl, tr, br, bl = m
    u = (np.cross(tl, br) @ bl) / (np.cross(tr, br) @ bl) * tr - tl        # 가로 변의 방향
    v = (np.cross(tl, br) @ tr) / (np.cross(bl, br) @ tr) * bl - tl        # 세로 변의 방향
    across = u[2] * v[2]
    f2 = -(u[:2] @ v[:2]) / across if abs(across) > 1e-9 else 0
    if not FOCAL_RANGE[0] ** 2 <= f2 <= FOCAL_RANGE[1] ** 2:
        f2 = 1.0
    return float(np.sqrt((u[:2] @ u[:2] / f2 + u[2] ** 2) / (v[:2] @ v[:2] / f2 + v[2] ** 2)))


def rectify(image, corners, size=None) -> np.ndarray:
    """그림 속의 비스듬한 사각형을 정면에서 본 것처럼 펴요.

        sign = rectify(image, [(102, 80), (560, 95), (610, 400), (60, 390)])

    corners는 네 꼭짓점(순서는 상관없어요)이나 Detection이에요. size는 결과의 (너비, 높이)이고,
    안 주면 원근에서 진짜 가로세로 비율을 짐작해요. 잘라 낸 사진이면 이 짐작이 빗나갈 수 있어요.
    """
    bgr = as_bgr(image)
    if isinstance(corners, Detection):
        corners = corners.polygon if len(corners.polygon) == 4 else corners.corners
    c = order_corners(corners)
    if size is None:
        top, right, bottom, left = np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)
        w, h = max(top, bottom), max(left, right)
        ratio = _aspect(c, bgr.shape)
        w, h = max(w, h * ratio), max(h, w / ratio)         # 짧은 쪽을 늘려요. 줄이면 글자가 뭉개져요.
        size = round(w) + 1, round(h) + 1
    try:
        w, h = (int(v) for v in size)
    except (TypeError, ValueError, OverflowError):
        w = h = 0
    if not (2 <= w <= MAX_SIDE and 2 <= h <= MAX_SIDE):
        raise ValueError(f"size는 (너비, 높이)이고 2~{MAX_SIDE}px이어야 해요: {size}")
    flat = np.float32([(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)])
    M = cv2.getPerspectiveTransform(flat, c.astype(np.float32))
    return _flatten(bgr, M, (w, h), cv2.INTER_CUBIC, cv2.BORDER_REPLICATE)


EDGE_LEVELS = 12, 30        # Canny의 두 문턱. 소벨 값이라 밝기 차이 6~8쯤이면 경계로 봐요.
TEXT_SIZE = 11              # 이보다 가는 어두운 것(글자, 줄)은 지우고 찾아요(px, WORK_SIDE에서).
MAX_LINES = 32              # 문서의 변 후보로 볼 직선의 수
MIN_LINE = 0.10             # 직선에 실린 경계 픽셀이 그림 긴 변의 이 비율은 되어야 해요.
MIN_SHARE = 0.06            # 문서는 그림 넓이의 6% 이상
SPILL = 0.03                # 꼭짓점이 그림 밖으로 이만큼(긴 변의 비율)은 나가도 돼요.
SIDE_SAMPLES = 32           # 변 하나를 살펴보는 자리의 수
BAND = 4.0                  # 변에서 안팎으로 이만큼 떨어진 곳을 견줘요(px, WORK_SIDE에서).
MIN_STEP = 4.0              # 종이와 바닥의 색 차이가 이보다 작으면 경계가 아니에요(Lab, 0~255).
MIN_SIDE_SUPPORT, MIN_SUPPORT = 0.6, 0.8    # 변마다, 그리고 네 변 평균으로 경계가 보여야 하는 비율
PAST_CORNER = np.arange(8.0, 25.0, 2.0)     # 변이 귀퉁이를 지나 이어지는지 보는 자리(px, WORK_SIDE에서)
PAPER_WHITE = 250.0         # scan()이 종이를 이 밝기로 맞춰요. 255로 하면 종이의 결이 잘려서 얼룩져 보여요.
MIN_WHITE = 0.35            # 종이다움(밝고 색이 옅은 정도, 0~1)의 최소. 어두운 화면이나 진한 색 판을 걸러요.


def find_document(image) -> Detection | None:
    """그림에서 문서(종이, 영수증, 카드처럼 밝고 네모난 것) 하나를 찾아요. 없으면 None이에요.

        page = find_document(image)
        if page: flat = rectify(image, page)

    네 변이 모두 보여야 하고(귀퉁이는 조금 가려져도 돼요), 여럿이면 크고 하얀 것을 골라요. polygon은 문서가 45도 넘게
    돌아가지 않았다고 보고 왼쪽 위부터 시계 방향, angle은 윗변의 방향, data["aspect"]는 짐작한 너비/높이예요.
    """
    bgr = as_bgr(image)
    small, _ = fit_within(bgr, WORK_SIDE)
    if min(small.shape[:2]) < 32:       # 이보다 작으면 네 변의 안팎을 견줄 자리가 없어요.
        return None
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1.0), cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.morphologyEx(lab[..., 0], cv2.MORPH_CLOSE, np.ones((TEXT_SIZE, TEXT_SIZE), np.uint8))
    lab[..., 1:] = cv2.medianBlur(lab, 5)[..., 1:]
    edges, dx, dy = _color_edges(lab)
    quads = _quads(_lines(edges, dx, dy), edges)
    if not len(quads):
        return None
    support, white = _judge_quads(lab, quads)
    if not white.any():
        return None
    area = np.abs(_cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])) / 2
    best = int(np.argmax(np.sqrt(area) * support.mean(axis=1) ** 2 * white))
    corners = order_corners(_refine(bgr, to_original(quads[best], small.shape, bgr.shape), max(bgr.shape[:2]) / max(small.shape[:2])))
    across = corners[1] - corners[0]
    return Detection("document", support[best].mean() * min(1.0, 0.5 + white[best]), corners, "document",
                     float(np.degrees(np.arctan2(-across[1], across[0]))), {"aspect": round(_aspect(corners, bgr.shape), 3)})


def scan(image, size=None) -> np.ndarray:
    """문서를 찾아서 반듯하게 펴고, 그늘을 없애 종이를 하얗게 해요. 복사기로 읽은 것 같은 그림이고, 넓게 색칠한 면도 제 색으로 남아요.

        spotcv.write("page.png", scan("photo.jpg"))

    문서를 못 찾으면 ImageError예요. 그때는 네 귀퉁이를 직접 정해서 rectify()를 쓰세요. size는 rectify()와 같아요.
    """
    bgr = as_bgr(image)
    page = find_document(bgr)
    if page is None:
        raise ImageError("문서를 찾지 못했어요. 네 변이 모두 보이고 바닥과 색이 다르게 찍거나, rectify()에 네 귀퉁이를 직접 주세요")
    flat = rectify(bgr, page, size)
    return np.clip(flat * (PAPER_WHITE / _paper_light(flat)[0]), 0, 255).astype(np.uint8)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _color_edges(lab):
    """(경계 그림, dx, dy). 픽셀마다 밝기와 두 색 가운데 가장 크게 바뀌는 것을 봐요."""
    dx, dy = (cv2.Sobel(lab, cv2.CV_16S, *d, ksize=3) for d in ((1, 0), (0, 1)))
    pick = np.argmax(np.abs(dx) + np.abs(dy), axis=2)[..., None]
    dx, dy = (np.ascontiguousarray(np.take_along_axis(d, pick, axis=2)[..., 0]) for d in (dx, dy))
    return cv2.Canny(dx, dy, *EDGE_LEVELS, L2gradient=True), dx, dy


def _lines(edges, dx, dy):
    """많이 겹친 직선 (N, 3): x*a + y*b = c. 경계의 방향도 보는 허프 변환이라 어수선한 곳에서도 헛된 직선이 적어요."""
    y, x = np.nonzero(edges)
    if not len(x):
        return np.empty((0, 3))
    reach = int(np.hypot(*edges.shape)) + 3
    # 픽셀에서 잰 방향은 몇 도쯤 틀려서, 픽셀마다 앞뒤 4도까지 표를 줘요. 자리도 1px씩 넓혀요.
    deg = np.rint(np.degrees(np.arctan2(dy[y, x], dx[y, x]))[:, None] + np.arange(-4, 5)).astype(int) % 180
    angle = np.radians(np.arange(180))
    cos, sin = np.cos(angle), np.sin(angle)
    rho = np.rint(x[:, None] * cos[deg] + y[:, None] * sin[deg]).astype(int) + reach
    wide = 2 * reach + 1
    where = (deg * wide + rho)[..., None] + np.arange(-1, 2)
    votes = np.bincount(where.ravel(), minlength=180 * wide)
    least, found = MIN_LINE * max(edges.shape), []
    while len(found) < MAX_LINES:
        best = int(votes.argmax())
        if votes[best] < least:
            break
        d, c = best // wide, best % wide - reach
        found.append((cos[d], sin[d], c))
        # 이 직선을 만든 픽셀의 표를 거둬요. 그러면 가까이서 엇갈리는 다른 직선은 남아요.
        mine = (np.abs(x * cos[d] + y * sin[d] - c) <= 2.5) & (np.abs((deg[:, 4] - d + 90) % 180 - 90) <= 8)
        np.subtract.at(votes, where[mine].ravel(), 1)
        x, y, deg, where = x[~mine], y[~mine], deg[~mine], where[~mine]
        if not len(x):
            break
    return np.array(found, float).reshape(-1, 3)


def _quads(lines, edges):
    """직선 넷이 만드는 그럴듯한 사각형 (N, 4, 2)"""
    none = np.empty((0, 4, 2))
    pairs = [(i, j) for i, j in combinations(range(len(lines)), 2) if abs(lines[i, :2] @ lines[j, :2]) > np.cos(np.radians(45))]
    if len(pairs) < 2:
        return none
    pairs = np.array(pairs)
    p, q = np.triu_indices(len(pairs), 1)
    a, b = lines[pairs[p]], lines[pairs[q]]         # 마주 보는 두 변씩 (N, 2, 3)
    corners = np.empty((len(p), 4, 2))
    slant = np.empty((len(p), 4))
    for k, (i, j) in enumerate(((0, 0), (0, 1), (1, 1), (1, 0))):
        u, v = a[:, i], b[:, j]
        slant[:, k] = _cross(u, v)
        with np.errstate(divide="ignore", invalid="ignore"):
            corners[:, k] = np.c_[u[:, 2] * v[:, 1] - v[:, 2] * u[:, 1], u[:, 0] * v[:, 2] - v[:, 0] * u[:, 2]] / slant[:, k, None]
    ok = np.abs(slant).min(axis=1) > np.sin(np.radians(40))         # 네 각이 40~140도
    corners = corners[ok]
    h, w = edges.shape
    spill = SPILL * max(h, w)
    side = np.roll(corners, -1, axis=1) - corners
    turn = _cross(side, np.roll(side, -1, axis=1))
    ok = ((corners >= -spill) & (corners <= (w - 1 + spill, h - 1 + spill))).all(axis=(1, 2))
    ok &= (turn > 0).all(axis=1) | (turn < 0).all(axis=1)
    ok &= np.abs(_cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])) / 2 >= MIN_SHARE * h * w
    ok &= np.linalg.norm(side, axis=2).min(axis=1) > 6 * BAND
    corners = corners[ok]
    if not len(corners):
        return none
    # 자세히 보기 전에, 변 위에 경계가 거의 없는 것을 빨리 버려요.
    near = cv2.dilate(edges, np.ones((5, 5), np.uint8)) > 0
    x, y = np.moveaxis(np.rint(_along(corners, 12)).astype(int), -1, 0)
    inside = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    hit = (near[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)] & inside).sum(axis=2)
    return corners[(hit >= 0.5 * np.maximum(inside.sum(axis=2), 1)).all(axis=1)]


def _along(quads, n):
    """변마다 고르게 n개씩, 귀퉁이는 피해서. (N, 4, n, 2)"""
    t = np.linspace(0.04, 0.96, n)[:, None]
    return quads[:, :, None] * (1 - t) + np.roll(quads, -1, axis=1)[:, :, None] * t


def _outward(quads):
    """변마다 바깥쪽을 보는 길이 1인 화살표 (N, 4, 1, 2)"""
    side = np.roll(quads, -1, axis=1) - quads
    n = np.stack([side[..., 1], -side[..., 0]], -1) / np.linalg.norm(side, axis=2, keepdims=True)
    return (n * np.sign((n * (quads - quads.mean(axis=1, keepdims=True))).sum(axis=2, keepdims=True)))[:, :, None]


def _sample(image, points):
    """점 자리의 색 (..., 3) float32"""
    p = points.reshape(-1, 2).astype(np.float32)
    step = 30000        # remap은 한 변이 32767을 넘지 못해요.
    parts = [cv2.remap(image, p[None, i:i + step], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0] for i in range(0, len(p), step)]
    return np.concatenate(parts).reshape(*points.shape[:-1], 3).astype(np.float32)


def _judge_quads(lab, quads):
    """(변마다 경계가 보이는 비율 (N, 4), 종이다움 (N,)). 문서가 아닌 것은 종이다움이 0이에요.

    종이라면 변의 바로 안쪽은 색이 고르고, 바로 바깥은 그 색과 달라요. 바깥끼리는 달라도 돼요(어수선한 책상).
    """
    h, w = lab.shape[:2]
    out = _outward(quads) * BAND
    spots = _along(quads, SIDE_SAMPLES)
    inner = _sample(lab, spots - out)
    paper = np.median(inner, axis=(1, 2))[:, None, None]
    paper[..., 0] = np.percentile(inner[..., 0], 80, axis=(1, 2))[:, None, None]       # 절반이 그늘져도 종이의 밝기는 밝은 쪽이에요.
    rough = np.median(np.linalg.norm(np.diff(inner, axis=2), axis=3), axis=2)[..., None]       # 안쪽의 거친 정도(나뭇결 등)

    def edge(spots, out, inner, paper, rough, darkest=0.45, brightest=1.6):
        """(종이의 경계가 보이는지, 그림 안에 있는지)"""
        outer = _sample(lab, spots + out)
        light = inner[..., 0] / np.maximum(paper[..., 0], 1)        # 그늘은 괜찮고, 색은 같아야 해요.
        same = (light > darkest) & (light < brightest) & (np.abs(inner[..., 1:] - paper[..., 1:]).max(axis=3) < 14)
        step = np.linalg.norm(outer - inner, axis=3) > np.maximum(MIN_STEP, 4 * rough)
        seen = ((spots + out >= 0) & (spots + out <= (w - 1, h - 1))).all(axis=3)
        return step & same & seen, seen

    hit, seen = edge(spots, out, inner, paper, rough)
    count = seen.sum(axis=2)            # 그림 밖으로 나간 자리는 셈에서 빼요.
    support = np.where(count >= SIDE_SAMPLES / 2, hit.sum(axis=2) / np.maximum(count, 1), 0)
    tint = np.linalg.norm(paper[:, 0, 0, 1:] - 128, axis=1)
    white = paper[:, 0, 0, 0] / 255 * np.clip(1.25 - tint / 60, 0, 1)
    white[(support.min(axis=1) < MIN_SIDE_SUPPORT) | (support.mean(axis=1) < MIN_SUPPORT) | (white < MIN_WHITE)] = 0
    # 밝기가 종이와 다른 변이 많으면 깎아요. 절반만 깎아서, 그늘진 문서 전체가 밝은 조각에 지지 않아요.
    white *= 0.5 + 0.5 * (np.abs(inner[..., 0] / np.maximum(paper[..., 0], 1) - 1) < 0.2).mean(axis=(1, 2))

    # 어떤 변의 양쪽 이웃 변이 귀퉁이를 지나서도 이어지면, 문서 가운데의 굵은 줄이나 사진에서 잘린 조각이에요.
    left = np.flatnonzero(white)
    if len(left):
        q, o = quads[left], out[left]
        nxt = np.roll(q, -1, axis=1)
        ahead = ((nxt - q) / np.linalg.norm(nxt - q, axis=2, keepdims=True))[:, :, None] * PAST_CORNER[:, None]
        after, before = ((edge(p, o, _sample(lab, p - o), paper[left], rough[left], 0.85, 1.2)[0].mean(axis=2) > 0.7)
                         for p in (nxt[:, :, None] + ahead, q[:, :, None] - ahead))
        white[left[(np.roll(after, 1, axis=1) & np.roll(before, -1, axis=1)).any(axis=1)]] = 0
    return support, white


def _refine(bgr, corners, k):
    """원래 크기의 그림에서 네 변을 1px보다 잘게 다시 맞춰요. k는 줄인 비율이에요."""
    reach = np.arange(-BAND, BAND + 0.01, 0.25) * k
    spots, out = _along(corners[None], 96)[0], _outward(corners[None])[0]
    profile = _sample(bgr, spots[:, :, None] + out[:, :, None] * reach[:, None])            # (4, 96, M, 3)
    away = np.linalg.norm(profile - profile[:, :, :3].mean(axis=2, keepdims=True), axis=3)      # 종이 색에서 멀어진 정도
    full = away[:, :, -3:].mean(axis=2)
    half = full[..., None] / 2
    at = np.argmax(away > half, axis=2)
    before, after = (np.take_along_axis(away, np.maximum(at + d, 0)[..., None], axis=2)[..., 0] for d in (-1, 0))
    shift = reach[at] - (after - half[..., 0]) / np.maximum(after - before, 1e-6) * (reach[1] - reach[0])
    lines = []
    for s in range(4):
        ok = (full[s] > 2 * MIN_STEP) & (at[s] > 0)
        if ok.sum() < 12:
            return corners
        p = (spots[s] + out[s] * shift[s][:, None])[ok]
        vx, vy, x, y = cv2.fitLine(p.astype(np.float32), cv2.DIST_WELSCH, 0, 0.01, 0.001).ravel().astype(float)
        lines.append((-vy, vx, vx * y - vy * x))
    fine = []
    for (a, b, c), (d, e, f) in zip([lines[-1]] + lines[:-1], lines):
        det = a * e - b * d
        if abs(det) < 1e-3:
            return corners
        fine.append(((c * e - b * f) / det, (a * f - c * d) / det))
    fine = np.array(fine)
    return fine if np.abs(fine - corners).max() <= 3 * BAND * k else corners
