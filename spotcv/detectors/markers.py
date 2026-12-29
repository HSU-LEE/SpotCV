"""ArUco와 AprilTag 마커. 번호를 읽고, 카메라 값과 마커 크기를 알면 3차원 자리와 방향까지 재요."""
from __future__ import annotations

import cv2
import numpy as np

from ..registry import Detector, register
from ..types import Detection, suppress

__all__ = ["MarkerDetector", "make_marker"]

NAMES = {name[5:].lower(): name for name in dir(cv2.aruco) if name.startswith("DICT_")}     # "4x4_50", "apriltag_36h11", "aruco_original" 등
# "auto"가 보는 것. 칸이 적은 사전은 우연히 맞기 쉬워서 4칸은 흔한 50개만 보고, AprilTag 16h5와 25h9는 직접 고를 때만 써요.
AUTO = ("4x4_50", "5x5_250", "6x6_250", "7x7_250", "aruco_original", "apriltag_36h11")
# 마커 하나에서도 후보 네모가 겹겹이 나와요: 흰 카드의 테두리, 마커의 둘레, 이진화 창의 크기마다 조금씩 안쪽인 둘레.
# OpenCV는 이 거리(둘레의 배수)보다 가까운 후보를 한 묶음으로 보는데, 묶은 뒤에 하는 일이 버전마다 달라요. 4.7은 가장 큰 것만 읽어서
# 카드만 남고 마커를 버리고, 5.x도 카드와 묶인 마커를 놓칠 때가 있어요. 그래서 거의 묶지 않아요. 겹친 답은 _settle과 suppress가 정리해요.
GROUPING = 0.0125
LEAST_MATCH = 0.75      # 번호대로 그린 마커와 실제 밝기의 상관. 제대로 읽은 것은 흐려도 0.85를 넘고, 우연히 맞은 것은 0.7 아래예요.


def _dictionary(name):
    key = str(name).lower().replace("dict_", "").replace("-", "_").replace(" ", "_")
    if key.startswith(("16h", "25h", "36h")):
        key = "apriltag_" + key
    if key not in NAMES:
        raise ValueError(f"{name!r} 마커 사전이 없어요. 쓸 수 있는 것: auto, {', '.join(sorted(NAMES))}")
    return key, cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, NAMES[key]))


def _camera(camera):
    """(3x3 행렬, 왜곡 계수)"""
    matrix, distortion = camera, None
    if hasattr(camera, "matrix"):
        matrix, distortion = camera.matrix, getattr(camera, "distortion", None)
    matrix = np.asarray(matrix, float)
    if matrix.shape == (4,):
        fx, fy, cx, cy = matrix
        matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
        raise ValueError("camera는 3x3 행렬이나 (fx, fy, cx, cy)여야 해요. 초점 거리는 0보다 커야 해요")
    distortion = np.zeros(5) if distortion is None else np.asarray(distortion, float).ravel()
    if len(distortion) not in (4, 5, 8, 12, 14):
        raise ValueError(f"렌즈 왜곡 계수는 4, 5, 8, 12, 14개 중 하나여야 해요 (지금 {len(distortion)}개)")
    return matrix, distortion


def _cells(dictionary, index):
    """마커를 칸 하나에 픽셀 하나로. 검은 테두리 한 칸이 들어 있어요."""
    n = dictionary.markerSize + 2
    return cv2.aruco.generateImageMarker(dictionary, index, n)


def _frame(corners, n):
    """칸 좌표(0~n)를 그림의 px로 옮기는 변환"""
    return cv2.getPerspectiveTransform(np.float32([(0, 0), (n, 0), (n, n), (0, n)]), corners.astype(np.float32))


def _match(gray, corners, cells):
    """마커 자리의 밝기와 번호대로 그린 마커의 상관, -1~1"""
    n = len(cells)
    H = _frame(corners, n)
    offsets = (np.arange(3 * n) + 0.5) / 3          # 한 칸에 3x3점
    grid = cv2.perspectiveTransform(np.stack(np.meshgrid(offsets, offsets), -1), H).astype(np.float32)
    seen = cv2.remap(gray, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)
    seen = seen.reshape(n, 3, n, 3).mean((1, 3)).ravel()
    seen, ideal = seen - seen.mean(), cells.ravel() - cells.mean()
    return float(seen @ ideal / (np.linalg.norm(seen) * np.linalg.norm(ideal) + 1e-9))


def _sharpen_corners(gray, corners):
    """네 변을 가로질러 밝기가 바뀌는 자리를 재고, 변마다 직선을 맞춰 만나는 점을 꼭짓점으로 삼아요. 못 맞추면 None."""
    lines = []
    side = np.linalg.norm(corners - np.roll(corners, -1, 0), axis=1).min()
    reach = float(np.clip(side / 12, 1.5, 6))       # 테두리 한 칸(변의 1/9 이상)보다 좁게 봐야 안쪽 무늬가 안 섞여요.
    t = np.linspace(-reach, reach, 25)
    for a, b in zip(corners, np.roll(corners, -1, 0)):
        d = (b - a) / np.linalg.norm(b - a)
        out = np.array([d[1], -d[0]])               # 꼭짓점이 시계 방향이라 이쪽이 바깥이에요.
        along = np.linspace(0.08, 0.92, 40)[:, None] * (b - a) + a
        grid = (along[:, None] + t[None, :, None] * out).astype(np.float32)
        profile = cv2.remap(gray, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)
        slope = np.clip(np.diff(profile, axis=1), 0, None)      # 안은 검고 밖은 희어요.
        weight = slope.sum(1)
        good = weight > 0.5 * np.median(weight) + 1e-6
        if good.sum() < 10:
            return None
        peak = np.abs(t[:-1] - t[slope.argmax(1)][:, None]) < reach / 2
        slope = slope * peak
        where = (slope * (t[:-1] + t[1:]) / 2).sum(1)[good] / slope.sum(1)[good]
        points = (along[good] + where[:, None] * out).astype(np.float32)
        lines.append(cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel().astype(float))
    found = []
    for (ux, uy, x, y), (vx, vy, p, q) in zip([lines[-1]] + lines[:-1], lines):
        cross = ux * vy - uy * vx
        if abs(cross) < 0.1:
            return None
        k = ((p - x) * vy - (q - y) * vx) / cross
        found.append((x + k * ux, y + k * uy))
    found = np.array(found)
    return found if np.linalg.norm(found - corners, axis=1).max() < reach else None


def _settle(gray, corners, cells):
    """(다듬은 꼭짓점, 상관).

    OpenCV는 가끔 검은 테두리의 안쪽이나 흰 여백의 바깥을 마커로 봐요. 그래서 한 칸 안팎으로 옮겨 보고 가장 잘 맞는 자리에서 다듬어요.
    """
    n = len(cells)
    H = _frame(corners, n)
    shifts = np.linspace(-1, 1, 9)
    frames = cv2.perspectiveTransform(np.array([[(d, d), (n - d, d), (n - d, n - d), (d, n - d)] for d in shifts]), H)
    scores = [_match(gray, f, cells) for f in frames]
    best = int(np.argmax(scores))
    sharp = _sharpen_corners(gray, frames[best])
    if sharp is not None:
        score = _match(gray, sharp, cells)
        if score > scores[best] - 0.02:         # 변에 맞춘 꼭짓점이 더 정확해요. 다른 가장자리에 붙었으면 상관이 뚝 떨어져요.
            return sharp, score
    return frames[best], scores[best]


def _erase(gray, markers):
    """마커를 둘레의 흰 종이 밝기로 칠한 새 그림"""
    gray = gray.copy()
    for d in markers:
        middle = d.polygon.mean(axis=0)
        around = middle + (d.polygon - middle) * 1.08           # 번진 둘레까지. 여백 한 칸(변의 1/10 이상)의 절반이라 옆 마커에는 안 닿아요.
        paper = cv2.remap(gray, around[None], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cv2.fillConvexPoly(gray, np.rint(around).astype(np.int32), int(np.median(paper)))
    return gray


@register("marker")
class MarkerDetector(Detector):
    """ArUco와 AprilTag 마커를 찾아요.

        MarkerDetector("apriltag_36h11").detect(image)
        MarkerDetector(size=0.05, camera=(fx, fy, cx, cy)).detect(image)[0].data["position"]    # 미터

    dictionary: "4x4_50", "5x5_100", "6x6_250", "aruco_original", "apriltag_36h11" 등이나 "auto"(흔한 것을 모두 봐요. 그만큼 느려요).
    size: 검은 정사각형 한 변의 실제 길이. 거리는 이것과 같은 단위로 나와요.
    camera: 3x3 행렬, (fx, fy, cx, cy), 또는 matrix와 distortion을 가진 것. 픽셀 단위예요.

    label은 번호, polygon은 마커 자신의 왼쪽 위부터 시계 방향, angle은 윗변의 방향(반시계 방향 도)이에요.
    data에는 id, dictionary가 있고, size와 camera를 주면 카메라에서 본 자리도 들어가요.
      position  마커 한가운데 [x, y, z]. x는 오른쪽, y는 아래, z는 앞이에요.
      rotation  회전 벡터 [rx, ry, rz](라디안). cv2.Rodrigues에 그대로 넣어요. 마커의 x는 오른쪽, y는 위, z는 앞면 바깥이에요.
      distance  카메라에서 마커 한가운데까지의 거리
    마커가 작거나 정면에 가까우면 방향은 덜 정확해요. 자리와 거리는 괜찮아요.
    """

    def __init__(self, dictionary: str = "4x4_50", size: float | None = None, camera=None):
        if (size is None) != (camera is None):
            raise ValueError("거리와 방향을 재려면 size와 camera를 모두 주세요")
        if size is not None and not (np.isfinite(size) and size > 0):
            raise ValueError(f"size는 0보다 커야 해요 (지금 {size})")
        self.size = size
        self.camera = None if camera is None else _camera(camera)
        settings = cv2.aruco.DetectorParameters()
        settings.minMarkerPerimeterRate = 0.01      # 긴 변의 1%. 기본값(3%)은 큰 사진의 작은 마커를 놓쳐요. 틀린 후보는 _match가 걸러요.
        settings.minMarkerDistanceRate = GROUPING
        settings.perspectiveRemovePixelPerCell = 8          # 칸마다 4x4점(기본값) 대신 8x8점의 가운데만 읽어요. 작고 흐린 마커에서
        settings.perspectiveRemoveIgnoredMarginPerCell = 0.25       # 옆 칸이 번진 가장자리를 빼려는 거예요.
        self._readers = []
        for name in AUTO if str(dictionary).lower() == "auto" else (dictionary,):
            key, book = _dictionary(name)
            self._readers.append((key, book, cv2.aruco.ArucoDetector(book, settings)))

    def _detect(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        found = []
        for key, book, reader in self._readers:
            left, new = gray, None
            while new is None or new:
                # 5.x는 겹친 후보 가운데 안쪽을 먼저 읽고 바깥은 건너뛰는데, 그 수를 그림 전체에서 세다가 어긋나면 멀쩡한 마커를
                # 읽어 보지도 않고 끝내요. 그래서 찾은 것을 지우고, 더 나오지 않을 때까지 다시 봐요.
                new = self._read(left, key, book, reader)
                found += new
                left = _erase(left, new)
        return suppress(found, 0.3, same_label=False)

    def _read(self, gray, key, book, reader):
        quads, ids, _ = reader.detectMarkers(gray)
        found = []
        for quad, index in zip(quads, [] if ids is None else ids.ravel()):
            corners, score = _settle(gray, quad.reshape(4, 2).astype(float), _cells(book, int(index)))
            if score >= LEAST_MATCH:
                (x0, y0), (x1, y1) = corners[:2]
                found.append(Detection(str(index), score, corners, angle=np.degrees(np.arctan2(y0 - y1, x1 - x0)),
                                       data={"id": int(index), "dictionary": key, **self._pose(corners)}))
        return found

    def _pose(self, corners):
        if self.camera is None:
            return {}
        h = self.size / 2
        square = np.array([(-h, h, 0), (h, h, 0), (h, -h, 0), (-h, -h, 0)])
        # 네모 하나는 거의 똑같이 보이는 방향이 둘이에요. 다시 비춰 봤을 때 더 잘 맞는 쪽을 골라요.
        _, turns, moves, errors = cv2.solvePnPGeneric(square, corners[:, None], *self.camera, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        best = int(np.argmin(np.ravel(errors)))
        turn, move = cv2.solvePnPRefineLM(square, corners[:, None], *self.camera, turns[best], moves[best])
        return {"position": [float(v) for v in move.ravel()], "rotation": [float(v) for v in turn.ravel()], "distance": float(np.linalg.norm(move))}


def make_marker(id: int, dictionary: str = "4x4_50", side: int = 400) -> np.ndarray:
    """마커 그림을 만들어요. side x side 회색조이고, 찾는 데 필요한 흰 여백 한 칸이 들어 있어요.

    MarkerDetector의 size에는 여백을 뺀 검은 정사각형의 길이를 재서 넣으세요.
    """
    key, book = _dictionary(dictionary)
    if not 0 <= id < len(book.bytesList):
        raise ValueError(f"{key}의 번호는 0~{len(book.bytesList) - 1}이에요 (지금 {id})")
    cells = cv2.copyMakeBorder(_cells(book, int(id)), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=255)
    if side < 2 * len(cells):
        raise ValueError(f"side가 {2 * len(cells)} 이상이어야 해요 (지금 {side})")
    cells = np.kron(cells, np.ones((side // len(cells),) * 2, np.uint8))
    before = (side - len(cells)) // 2
    after = side - len(cells) - before
    return cv2.copyMakeBorder(cells, before, after, before, after, cv2.BORDER_CONSTANT, value=255)
