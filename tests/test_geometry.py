"""카메라 보정, 평면 좌표, 문서 펴기. 정답을 아는 카메라로 그린 그림으로 확인해요."""
import json

import cv2
import numpy as np
import pytest

from spotcv import Detection, ImageError, LearnError, Results, StoreError
from spotcv.geometry import Camera, PlaneMap, find_document, order_corners, rectify, scan
from benchmarks.scenes import background, camera as shoot

SIZE = (640, 480)
K = np.array([[610.0, 0, 331], [0, 604.0, 228], [0, 0, 1]])
DIST = np.array([-0.22, 0.09, 0.001, -0.0015, 0])
BOARD, SQUARE = (8, 5), 30.0


# ---------------------------------------------------------------- 그림 그리기
@pytest.fixture(scope="module")
def rays():
    """픽셀을 2x2로 나눈 자리마다 바라보는 방향. OpenCV의 왜곡 함수로 따로 구해서 모듈의 계산과 섞이지 않아요."""
    x, y = np.meshgrid(np.arange(SIZE[0] * 2) / 2 - 0.25, np.arange(SIZE[1] * 2) / 2 - 0.25)
    goal = (np.stack([x, y], -1).reshape(-1, 2) - K[:2, 2]) / K[[0, 1], [0, 1]]
    k1, k2, p1, p2, _ = DIST
    p = goal.copy()
    for _ in range(8):
        a, b = p.T
        r = a * a + b * b
        radial = 1 + k1 * r + k2 * r * r
        p = (goal - np.stack([2 * p1 * a * b + p2 * (r + 2 * a * a), p1 * (r + 2 * b * b) + 2 * p2 * a * b], 1)) / radial[:, None]
    return np.c_[p, np.ones(len(p))]


def board_picture(rays, rvec, tvec, seed=0):
    R, t = cv2.Rodrigues(np.float64(rvec))[0], np.float64(tvec)
    q = rays * ((R[:, 2] @ t) / (rays @ R[:, 2]))[:, None] - t
    x, y = q @ R[:, 0] / SQUARE, q @ R[:, 1] / SQUARE
    dark = (np.floor(x) + np.floor(y)) % 2 == 0
    on = (x >= -1) & (x < BOARD[0]) & (y >= -1) & (y < BOARD[1])
    paper = (x >= -2) & (x < BOARD[0] + 1) & (y >= -2) & (y < BOARD[1] + 1)
    img = np.where(on & dark, 30, np.where(paper, 230, 110)).astype(np.uint8).reshape(SIZE[1] * 2, SIZE[0] * 2)
    img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
    return np.clip(img + np.random.default_rng(seed).normal(0, 2, img.shape), 0, 255).astype(np.uint8)


POSES = [((0.5, 0, 0), (-140, -70, 420)), ((-0.5, 0.1, 0.1), (-60, -40, 380)), ((0, 0.55, 0), (-150, -90, 450)),
         ((0.1, -0.55, 0.2), (-70, -110, 400)), ((0.4, 0.4, -0.3), (-130, 0, 480)), ((-0.4, 0.4, 0.5), (-40, -110, 460)),
         ((0.05, 0.02, 0), (-110, -60, 330))]


@pytest.fixture(scope="module")
def pictures(rays):
    return [board_picture(rays, r, t, i) for i, (r, t) in enumerate(POSES)]


@pytest.fixture(scope="module")
def calibrated(pictures):
    return Camera.calibrate(pictures, BOARD, SQUARE)


# ---------------------------------------------------------------- 카메라
def test_calibrate_recovers_the_camera(calibrated):
    assert calibrated.matrix[0, 0] == pytest.approx(K[0, 0], rel=0.01)
    assert calibrated.matrix[1, 1] == pytest.approx(K[1, 1], rel=0.01)
    assert calibrated.matrix[:2, 2] == pytest.approx(K[:2, 2], abs=5)
    assert calibrated.error < 0.3 and calibrated.size == SIZE and calibrated.skipped == []
    # 계수 하나하나보다 화면 구석까지 어디에 비치는지가 중요해요.
    corners = [(-0.45, -0.33, 1), (0.45, 0.33, 1), (0.3, -0.3, 1)]
    assert np.abs(calibrated.project(corners) - Camera(K, DIST).project(corners)).max() < 3


def test_calibrate_skips_pictures_without_a_board(pictures):
    empty = np.full(SIZE[::-1], 120, np.uint8)
    with pytest.warns(UserWarning, match="1번째"):
        c = Camera.calibrate([pictures[0], empty, *pictures[1:4]], BOARD, SQUARE)
    assert c.skipped == [1] and c.matrix[0, 0] == pytest.approx(K[0, 0], rel=0.02)
    with pytest.raises(LearnError, match="0, 1번째"):
        Camera.calibrate([empty, empty, pictures[0], pictures[1]], BOARD, SQUARE)


def test_calibrate_refuses_views_that_do_not_fix_the_focal_length(rays):
    same = [board_picture(rays, (0, 0, 0), (-105 + 5 * i, -60, 400), i) for i in range(3)]
    with pytest.raises(LearnError, match="각도"):
        Camera.calibrate(same, BOARD, SQUARE)


def test_calibrate_bad_input(pictures):
    with pytest.raises(LearnError):
        Camera.calibrate([], BOARD)
    with pytest.raises(ValueError, match="목록"):
        Camera.calibrate(pictures[0], BOARD)
    with pytest.raises(ValueError, match="목록"):
        Camera.calibrate("board.jpg", BOARD)
    for board in [(2, 5), 9, (9,)]:
        with pytest.raises(ValueError, match="board"):
            Camera.calibrate(pictures, board)
    with pytest.raises(ValueError, match="square"):
        Camera.calibrate(pictures, BOARD, 0)
    with pytest.raises(ImageError, match="1번째 사진의 크기"):
        Camera.calibrate([pictures[0], pictures[1][:400]], BOARD)


def test_from_fov():
    c = Camera.from_fov((1280, 720), 90)
    assert c.matrix[0, 0] == pytest.approx(640) and c.matrix[1, 1] == pytest.approx(640)
    assert c.ray((639.5, 359.5)) == pytest.approx((0, 0, 1))
    left, right = c.ray([(-0.5, 359.5), (1279.5, 359.5)])       # 그림의 양쪽 끝 사이가 화각
    assert np.degrees(np.arccos(left @ right)) == pytest.approx(90)
    for bad in (0, 180, -10):
        with pytest.raises(ValueError, match="화각"):
            Camera.from_fov((640, 480), bad)


def test_project_ray_and_undistort_points_agree():
    c = Camera(K, DIST, SIZE)
    world = np.array([(-150, -100, 0), (150, -110, 20), (140, 90, -30), (0, 0, 0.0)])
    rvec, tvec = (0.2, -0.3, 0.1), (5, -8, 420)
    px = c.project(world, rvec, tvec)
    seen = world @ cv2.Rodrigues(np.float64(rvec))[0].T + tvec
    assert c.ray(px) == pytest.approx(seen / np.linalg.norm(seen, axis=1, keepdims=True), abs=1e-6)
    straight = c.undistort_points(px)
    assert straight == pytest.approx((seen[:, :2] / seen[:, 2:]) * K[[0, 1], [0, 1]] + K[:2, 2], abs=1e-3)
    assert c.ray(px[0]).shape == (3,) and c.undistort_points(px[0]).shape == (2,) and c.project(world[0], rvec, tvec).shape == (2,)
    assert np.isnan(c.project((0, 0, -10))).all()               # 카메라 뒤
    assert c.undistort_points(np.empty((0, 2))).shape == (0, 2)
    for bad in ([1, 2, 3], "가", [(1, 2, 3)]):
        with pytest.raises(ValueError, match="배열"):
            c.ray(bad)
    with pytest.raises(ValueError, match="rvec"):
        c.project(world, (0, 0), tvec)


def test_points_the_lens_cannot_show_are_nan():
    f = np.array([[800, 0, 639.5], [0, 800, 359.5], [0, 0, 1.0]])
    edge = [(0, 0), (1279, 719), (640, 0), (0, 360)]
    for bend in ((-0.35, 0.12), (-0.6, 0.4), (0.4, 0.2), (2, 3), (-0.2, 0.05, 0.002, -0.001)):     # 많이 휜 렌즈도 구석까지
        c = Camera(f, np.r_[bend, np.zeros(5 - len(bend))])
        assert c.project(c.ray(edge)) == pytest.approx(np.float64(edge), abs=1e-3)
    c = Camera(f, (-0.5, 0, 0, 0, 0))       # 이 모델은 가운데에서 435px 안쪽만 만들 수 있어요.
    assert np.isnan(c.undistort_points(edge)[[0, 1, 3]]).all() and np.isfinite(c.undistort_points(edge)[2]).all()
    assert np.isnan(c.ray([(np.nan, 5), (np.inf, 5)])).all()


def test_nothing_found_means_nothing_to_move():
    m, c = PlaneMap(np.eye(3)), Camera(K, DIST)
    for empty in ([], (), Results(), np.empty((0, 2))):
        assert m.to_world(empty).shape == m.to_pixels(empty).shape == (0, 2)
        assert c.undistort_points(empty).shape == (0, 2) and c.ray(empty).shape == (0, 3)
    assert c.project([]).shape == (0, 2) and m.distance([], []).shape == (0,)


def test_undistort_straightens_lines():
    c = Camera(K, DIST, SIZE)
    line = c.project(np.c_[np.linspace(-0.5, 0.5, 200), np.full(200, -0.33), np.ones(200)])
    img = np.zeros(SIZE[::-1], np.uint8)
    cv2.polylines(img, [np.int32(np.rint(line * 16))], False, 255, 2, cv2.LINE_AA, 4)
    before = img.copy()

    def bend(a):
        row = (a[:200] * np.arange(200)[:, None]).sum(0) / np.maximum(a[:200].sum(0), 1)
        return np.ptp(row[60:-60])
    out = c.undistort(img)
    assert out.shape == (480, 640, 3) and (img == before).all()
    assert bend(img.astype(float)) > 5 and bend(out[..., 0].astype(float)) < 1
    # 같은 비율로 줄인 그림도 받아요.
    half = c.undistort(cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA))
    assert np.abs(half.astype(int) - cv2.resize(out, (320, 240), interpolation=cv2.INTER_AREA)).mean() < 1.5
    with pytest.raises(ImageError, match="비율"):
        c.undistort(img[:300])


def test_camera_values_are_checked():
    for bad in (np.eye(2), np.zeros((3, 3)), np.full((3, 3), np.nan)):
        with pytest.raises(ValueError, match="matrix"):
            Camera(bad)
    with pytest.raises(ValueError, match="distortion"):
        Camera(K, [1, 2])
    with pytest.raises(ValueError, match="size"):
        Camera(K, size=(0, 5))
    given = K.copy()
    assert Camera(given).matrix is not given and Camera(K).distortion.shape == (5,)


def test_camera_save_and_load(calibrated, tmp_path):
    path = calibrated.save(tmp_path / "카메라" / "a.json")
    back = Camera.load(path)
    assert (back.matrix == calibrated.matrix).all() and (back.distortion == calibrated.distortion).all()
    assert (back.size, back.error, back.skipped) == (calibrated.size, calibrated.error, calibrated.skipped)
    with pytest.raises(StoreError):
        Camera.load(tmp_path / "없음.json")
    with pytest.raises(StoreError):
        calibrated.save(tmp_path / "카메라")             # 폴더가 있는 자리
    assert [p.name for p in tmp_path.iterdir()] == ["카메라"] and len(list(path.parent.iterdir())) == 1     # 임시 파일이 남지 않아요.
    (tmp_path / "깨짐.json").write_text("{", encoding="utf-8")
    with pytest.raises(StoreError, match="깨졌"):
        Camera.load(tmp_path / "깨짐.json")
    with pytest.raises(StoreError, match="PlaneMap"):
        Camera.load(PlaneMap(np.eye(3)).save(tmp_path / "b.json"))
    good = json.loads(path.read_text(encoding="utf-8"))
    for wrong in ([1], {**good, "size": [float("inf"), 5]}, {**good, "error": "x"}):
        (tmp_path / "c.json").write_text(json.dumps(wrong), encoding="utf-8")
        with pytest.raises(StoreError):
            Camera.load(tmp_path / "c.json")


# ---------------------------------------------------------------- 평면
TABLE = np.array([(0, 0), (600, 0), (600, 400), (0, 400), (300, 200), (150, 330), (500, 90), (80, 120)], float)


def table_view(world, height=0.0, center=(-300, -200, 900)):
    """책상 좌표(mm)를 비스듬히 보는 카메라의 px로"""
    c = Camera.from_fov((1280, 720), 60)
    return c.project(np.c_[world, np.full(len(world), height)], (-0.8, 0.1, 0.05), center)


def test_plane_from_four_points():
    m = PlaneMap.from_points(table_view(TABLE[:4]), TABLE[:4])
    assert m.to_world(table_view(TABLE)) == pytest.approx(TABLE, abs=0.01)
    assert m.to_pixels(TABLE) == pytest.approx(table_view(TABLE), abs=0.01)
    assert m.to_pixels((300, 200)).shape == m.to_world((640, 360)).shape == (2,)
    a, b = table_view(TABLE[[0, 2]])
    assert m.distance(a, b) == pytest.approx(np.hypot(600, 400), abs=0.01) and isinstance(m.distance(a, b), float)
    assert m.distance(table_view(TABLE[:3]), table_view(TABLE[1:4])) == pytest.approx([600, 400, 600], abs=0.01)


def test_plane_is_exact_far_from_zero():
    far = TABLE + (4e6, -7e6)
    m = PlaneMap.from_points(table_view(TABLE), far)
    assert m.to_world(table_view(TABLE)) == pytest.approx(far, abs=0.05)


def test_plane_drops_wrong_points_and_reports_the_error():
    px = table_view(TABLE) + np.random.default_rng(1).normal(0, 0.4, TABLE.shape)
    px[5] += (60, -35)
    m = PlaneMap.from_points(px, TABLE)
    assert m.skipped == [5] and 0 < m.error < 2
    assert m.to_world(table_view(TABLE)) == pytest.approx(TABLE, abs=3)


def test_plane_refuses_points_that_cannot_work():
    line = [(0, 0), (10, 10), (20, 20), (30, 30.01)]
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    for p, q in [(line, square), (square, line), ([(0, 0), (5, 5), (9, 9), (0, 9)], square), ([(0, 0), (0, 0), (9, 9), (0, 9)], square)]:
        with pytest.raises(LearnError, match="한 줄"):
            PlaneMap.from_points(p, q)
    with pytest.raises(LearnError, match="4개"):
        PlaneMap.from_points(square[:3], square[:3])
    with pytest.raises(LearnError, match="순서"):
        PlaneMap.from_points([(0, 0), (90, 0), (100, 80), (0, 90)], [(0, 0), (1, 1), (1, 0), (0, 1)])
    rng = np.random.default_rng(3)
    with pytest.raises(LearnError, match="평면으로"):
        PlaneMap.from_points(rng.uniform(0, 600, (12, 2)), rng.uniform(0, 600, (12, 2)))
    with pytest.raises(ValueError, match="수가 같아야"):
        PlaneMap.from_points(square, square[:3])
    with pytest.raises(ValueError, match="nan"):
        PlaneMap.from_points([(np.nan, 0), *square[1:]], square)


def test_plane_from_marker_and_detections():
    corners = np.array([(100, 100), (150, 100), (150, 150), (100, 150)], float)
    marker = Detection("7", 1, table_view(corners), "marker")
    m = PlaneMap.from_marker(marker, 50)
    assert m.to_world(table_view(corners + (60, 20))) == pytest.approx(corners - 100 + (60, 20), abs=0.1)
    # 비스듬히 보면 화면에서의 한가운데와 실제 한가운데가 달라요.
    big = Detection("상자", 1, table_view(TABLE[:4]))
    assert m.to_world(big) == pytest.approx((200, 100), abs=0.5)
    assert m.to_world([marker, big]) == pytest.approx(np.array([(25, 25), (200, 100)]), abs=0.5)
    assert m.distance(marker, big) == pytest.approx(np.hypot(175, 75), abs=0.5)
    with pytest.raises(ValueError, match="4개"):
        PlaneMap.from_marker(Detection("a", 1, [(0, 0), (1, 0), (0, 1)]), 50)
    with pytest.raises(ValueError, match="size"):
        PlaneMap.from_marker(marker, 0)


def test_nothing_beyond_the_horizon():
    # 거의 눕혀서 보면 그림 위쪽에 지평선이 있어요.
    look = lambda w: Camera.from_fov((640, 480), 60).project(np.c_[w, np.zeros(len(w))], (-1.35, 0, 0), (-300, 60, 700))
    m = PlaneMap.from_points(look(TABLE[:4]), TABLE[:4])
    assert np.isnan(m.to_world((320, 5))).all() and np.isfinite(m.to_world(look(TABLE[4:]))).all()
    assert np.isnan(m.distance((320, 5), (320, 400)))
    x0, y0, x1, y1 = m.visible_area(np.zeros((480, 640), np.uint8))
    assert np.isfinite([x0, y0, x1, y1]).all() and max(x1 - x0, y1 - y0) < 20000


def test_top_view():
    M = cv2.getPerspectiveTransform(np.float32(TABLE[:4]), np.float32(table_view(TABLE[:4])))
    top = np.full((400, 600, 3), 200, np.uint8)
    cv2.circle(top, (150, 100), 40, (0, 0, 255), -1)
    cv2.rectangle(top, (400, 250), (500, 300), (255, 0, 0), -1)
    scene = cv2.warpPerspective(top, M, (1280, 720))
    m = PlaneMap.from_points(table_view(TABLE[:4]), TABLE[:4])
    flat = m.top_view(scene, scale=0.5, area=(0, 0, 600, 400))
    assert flat.shape == (200, 300, 3)
    assert np.abs(flat.astype(int) - cv2.resize(top, (300, 200), interpolation=cv2.INTER_AREA))[5:-5, 5:-5].mean() < 3
    # y가 위로 커지는 실제 좌표여도 거울처럼 뒤집히지 않아요.
    up = PlaneMap.from_points(table_view(TABLE[:4]), TABLE[:4] * (1, -1) + (0, 400))
    assert np.abs(up.top_view(scene, 0.5, (0, 0, 600, 400)).astype(int) - flat).mean() < 2
    auto = m.top_view(scene)
    assert max(auto.shape) <= 2 * 1280 + 1 and (auto[..., 2].astype(int) - auto[..., 0] > 150).sum() > 1000
    with pytest.raises(ValueError, match="scale"):
        m.top_view(scene, scale=1000)
    with pytest.raises(ValueError, match="scale"):
        m.top_view(scene, scale=-1)
    for area in ((5, 5, 5, 9), (1, 2, 3)):
        with pytest.raises(ValueError, match="area"):
            m.top_view(scene, area=area)
    for reference in ((np.nan, 0), (1,)):
        with pytest.raises(ValueError, match="reference"):
            PlaneMap(np.eye(3), reference)


def test_shrinking_does_not_make_jaggies():
    fine = (np.random.default_rng(0).random((1000, 1000)) > 0.5).astype(np.uint8) * 255
    corners = [(0, 0), (999, 0), (999, 999), (0, 999)]
    want = cv2.resize(fine, (100, 100), interpolation=cv2.INTER_AREA).std()
    assert rectify(fine, corners, (100, 100)).std() < 1.5 * want
    assert PlaneMap.from_points(corners, corners).top_view(fine, scale=0.1).std() < 1.5 * want
    # 먼저 줄여도 자리는 그대로예요.
    dot = np.zeros((1000, 1000), np.uint8)
    cv2.circle(dot, (300, 700), 60, 255, -1)
    y, x = np.nonzero(rectify(dot, corners, (100, 100))[..., 0] > 127)
    assert (x.mean(), y.mean()) == pytest.approx((300 * 99 / 999, 700 * 99 / 999), abs=0.1)


def test_huge_results_are_refused_before_memory_runs_out():
    image, m = np.zeros((50, 50), np.uint8), PlaneMap(np.eye(3))
    with pytest.raises(ValueError, match="너무 커요"):
        m.top_view(image, scale=1, area=(0, 0, 30000, 30000))
    with pytest.raises(ValueError, match="너무 커요"):
        rectify(image, [(0, 0), (49, 0), (49, 49), (0, 49)], (30000, 30000))


def test_plane_save_and_load(tmp_path):
    px = table_view(TABLE)
    px[2] += 80
    m = PlaneMap.from_points(px, TABLE)
    back = PlaneMap.load(m.save(tmp_path / "table.json"))
    assert back.to_world(px) == pytest.approx(m.to_world(px), nan_ok=True)
    assert (back.error, back.skipped) == (m.error, [2])
    with pytest.raises(StoreError):
        PlaneMap.load(tmp_path)


# ---------------------------------------------------------------- 문서
def test_order_corners():
    want = np.array([(10, 15), (300, 20), (310, 190), (5, 200)], float)
    for order in ([2, 0, 3, 1], [0, 1, 2, 3], [3, 2, 1, 0]):
        assert (order_corners(want[order]) == want).all()
    # 길쭉한 직사각형은 40도 돌아가도 왼쪽 위가 그대로예요.
    for deg in (-40, 0, 40):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        p = np.array([(-50, -200), (50, -200), (50, 200), (-50, 200)]) @ np.array([[c, s], [-s, c]])
        assert order_corners(p[[1, 3, 0, 2]]) == pytest.approx(p)
    assert order_corners([(1, 0), (0, 1), (-1, 0), (0, -1)])[0] == pytest.approx((0, -1))
    for bad in ([(0, 0), (1, 1), (2, 2), (3, 3)], [(0, 0), (0, 0), (5, 5), (0, 5)], [(0, 0), (9, 0), (3, 3), (0, 9)], [(0, 0), (1, 0), (0, 1)],
                [(0, 0), (1, 0), (1, np.nan), (0, 1)]):
        with pytest.raises(ValueError):
            order_corners(bad)


def paper(w=420, h=594, tone=240):
    p = np.full((h, w, 3), tone, np.uint8)
    cv2.putText(p, "REPORT", (40, 60), cv2.FONT_HERSHEY_DUPLEX, 1.2, (30, 30, 30), 2, cv2.LINE_AA)
    for y in range(110, h - 50, 24):
        cv2.putText(p, "lorem ipsum dolor sit", (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
    return p


def lay(page, bg, rvec, z=1000.0, xy=(0, 0)):
    """종이를 바닥에 비스듬히 놓은 그림과 네 귀퉁이"""
    H, W = bg.shape[:2]
    h, w = page.shape[:2]
    flat = np.array([(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)], float)
    c = Camera([[950, 0, (W - 1) / 2], [0, 950, (H - 1) / 2], [0, 0, 1]])
    px = c.project(np.c_[flat - flat.mean(0), np.zeros(4)], rvec, (*xy, z))
    M = cv2.getPerspectiveTransform(np.float32(flat), np.float32(px))
    on = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H))[..., None]
    return np.uint8(bg * (1 - on) + cv2.warpPerspective(page, M, (W, H), borderMode=cv2.BORDER_REPLICATE) * on), px


TILT = (0.35, -0.3, 0.25)


def corner_error(found, truth):
    return np.linalg.norm(found.polygon - order_corners(truth), axis=1).max()


def test_rectify_guesses_the_true_shape():
    scene, px = lay(paper(), background("dark", 1), (0.6, -0.4, 0.2))
    before = scene.copy()
    out = rectify(scene, px[[2, 0, 1, 3]])
    assert out.shape[1] / out.shape[0] == pytest.approx(420 / 594, rel=0.02)
    assert (scene == before).all()
    assert np.abs(cv2.resize(out, (420, 594)).astype(int) - paper()).mean() < 12
    assert rectify(scene, px, (200, 300)).shape == (300, 200, 3)
    assert rectify(scene, Detection("종이", 1, px)).shape == out.shape
    h, w = scene.shape[:2]
    assert (rectify(scene, [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]) == scene).all()        # 그림 전체면 그대로
    for size in ((0, 5), 7, (100, 99999)):
        with pytest.raises(ValueError, match="size"):
            rectify(scene, px, size)
    with pytest.raises(ImageError):
        rectify(None, px)


@pytest.mark.parametrize("kind", ["dark", "wood", "blobs", "clutter"])
def test_find_document_on_desks(kind):
    for seed in (1, 2):
        scene, px = lay(paper(), background(kind, seed), TILT)
        d = find_document(shoot(scene, seed))
        assert corner_error(d, px) < 2.5
        assert d.kind == d.label == "document" and d.score > 0.8
        assert d.data["aspect"] == pytest.approx(420 / 594, rel=0.03)
        across = d.polygon[1] - d.polygon[0]
        assert d.angle == pytest.approx(np.degrees(np.arctan2(-across[1], across[0])), abs=0.1)


def test_find_document_in_hard_light():
    desk = np.full((720, 960, 3), (222, 226, 228), np.uint8)
    scene, px = lay(paper(tone=242), desk, TILT)
    assert corner_error(find_document(shoot(scene, 3)), px) < 3             # 흰 책상 위의 흰 종이
    scene, px = lay(paper(), background("wood", 4), TILT)
    shade = np.where(np.arange(960)[None] + 0.5 * np.arange(720)[:, None] > 620, 0.6, 1.0)
    assert corner_error(find_document(shoot(np.uint8(scene * shade[..., None]), 4)), px) < 3        # 그늘이 가로지름
    scene, px = lay(paper(), background("clutter", 5), TILT)
    cv2.circle(scene, tuple(int(v) for v in px[1]), 26, (120, 150, 205), -1)
    assert corner_error(find_document(shoot(scene, 5)), px) < 3             # 손가락이 귀퉁이를 가림
    assert corner_error(find_document(shoot(scene, 5, gain=0.6, noise=8, blur=1.2, jpeg=50)), px) < 6


def test_no_document_in_empty_or_cluttered_pictures():
    for kind in ("dark", "white", "wood", "blobs", "clutter"):
        assert find_document(shoot(background(kind, 50), 0)) is None
    assert find_document(np.zeros((480, 640), np.uint8)) is None
    assert find_document(np.full((9, 9), 255, np.uint8)) is None
    assert find_document(np.random.default_rng(0).integers(0, 256, (300, 400, 3), np.uint8)) is None
    ball = background("dark", 1)
    cv2.circle(ball, (480, 360), 200, (240, 240, 240), -1, cv2.LINE_AA)
    assert find_document(ball) is None


def test_a_picture_inside_a_cut_off_page_is_not_a_page():
    p = paper()
    p[230:400, 12:-12] = (150, 60, 40)
    scene, px = lay(p, background("dark", 2), (0.1, 0.1, 0.1), z=900)
    assert corner_error(find_document(scene), px) < 3
    assert find_document(scene[:-160]) is None           # 아래가 잘리면 위 조각만 문서라고 하지 않아요.


def test_scan_gives_a_white_flat_page():
    p = paper(tone=225)
    cv2.rectangle(p, (250, 480), (380, 560), (40, 40, 200), -1)
    scene, _ = lay(p, background("wood", 7), TILT)
    light = np.linspace(1.05, 0.55, 960)[None, :, None]
    out = scan(shoot(np.uint8(np.clip(scene * light, 0, 255)), 7))
    page = cv2.resize(out, (420, 594), interpolation=cv2.INTER_AREA)
    assert out.shape[1] / out.shape[0] == pytest.approx(420 / 594, rel=0.03)
    blank = np.stack([page[80:90, 60 + 80 * i:100 + 80 * i].mean() for i in range(4)])
    assert blank.min() > 235 and np.ptp(blank) < 10
    assert page[30:60, 45:200].min() < 110                                       # 글자는 진하게 남고
    b, g, r = page[510:530, 300:330].reshape(-1, 3).mean(0)
    assert r > b + 60 and r > g + 60                                             # 색도 남아요.
    with pytest.raises(ImageError, match="문서를 찾지 못했어요"):
        scan(background("wood", 1))


def test_scan_keeps_the_color_of_a_large_bar():
    p = paper(tone=240)
    p[200:360, 30:390] = (70, 170, 60)
    scene, _ = lay(p, background("dark", 7), TILT)
    for light in (1.0, np.linspace(1.0, 0.5, 960)[None, :, None]):
        page = cv2.resize(scan(np.uint8(scene * light)), (420, 594), interpolation=cv2.INTER_AREA)
        assert np.abs(page[230:330, 60:360].mean((0, 1)) - np.multiply((70, 170, 60), 250 / 240)).max() < 10
        assert page[570:585, 60:360].mean() > 240


def test_a_brick_floor_does_not_pull_the_corners_away():
    floor = np.full((720, 960, 3), 175, np.uint8)            # 줄눈이 종이와 나란한 벽돌 바닥
    for i, y in enumerate(range(0, 720, 60)):
        for x in range(-90 * (i % 2), 960, 180):
            cv2.rectangle(floor, (x + 4, y + 4), (x + 176, y + 56), (118, 120, 124), -1)
    for turn in (0.0, 0.05):
        scene, px = lay(paper(), floor, (0.05, 0, turn))
        assert corner_error(find_document(shoot(scene, 8)), px) < 3
