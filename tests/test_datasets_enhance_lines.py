"""예제 그림, 그림 보정, 직선 인식기."""
import itertools

import cv2
import numpy as np
import pytest

import spotcv
from spotcv import Detection, ImageError
from spotcv import datasets, enhance
from spotcv.detectors.lines import LineDetector, _hough_segments


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / max(np.mean((a.astype(float) - b.astype(float)) ** 2), 1e-9))


# ------------------------------------------------------------------ datasets
@pytest.fixture(scope="module")
def samples():
    return {n: datasets.load(n) for n in datasets.names()}


def test_every_sample_is_a_ready_picture_with_truth(samples):
    assert {"desk", "shapes", "colors", "codes", "markers", "document", "chessboard", "product", "shelf"} <= set(samples)
    for name, s in samples.items():
        assert s.image.shape == (720, 960, 3) and s.image.dtype == np.uint8, name
        assert s.truth and s.description, name
        for d in s.truth:
            x, y, w, h = d.box
            assert x >= 0 and y >= 0 and x + w <= 959 and y + h <= 719 and min(w, h) > 12, (name, d)


def test_samples_are_deterministic(samples):
    again = datasets.load("desk")
    assert np.array_equal(again.image, samples["desk"].image)
    assert [d.to_dict() for d in again.truth] == [d.to_dict() for d in samples["desk"].truth]


def test_unknown_names_say_what_exists():
    with pytest.raises(ValueError, match="desk"):
        datasets.load("없는것")
    with pytest.raises(ValueError, match="conveyor"):
        next(datasets.video("없는것"))
    with pytest.raises(ValueError, match="wood"):
        datasets.make_scene(["mug"], background="없는것")
    with pytest.raises(ValueError, match="mug"):
        datasets.make_scene(["없는것"])


def test_qr_codes_really_decode_where_the_truth_says(samples):
    s = samples["codes"]
    for d in s.truth:
        crop = cv2.resize(d.crop(s.image, 0.15), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        assert cv2.QRCodeDetector().detectAndDecode(crop)[0] == d.data["text"]


def test_markers_match_the_truth(samples):
    s = samples["markers"]
    found = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)).detectMarkers(s.image)
    corners = {int(i): c.reshape(4, 2) for i, c in zip(found[1].ravel(), found[0])}
    assert set(corners) == {d.data["id"] for d in s.truth}
    for d in s.truth:
        assert np.abs(corners[d.data["id"]] - d.polygon).max() < 2.0


def test_marker_detector_finds_every_sample_marker(samples):
    s = samples["markers"]
    found = {d.label: d for d in spotcv.MarkerDetector().detect(s.image)}
    assert set(found) == {t.label for t in s.truth}
    assert all(np.abs(found[t.label].polygon - t.polygon).max() < 1 for t in s.truth)


def test_document_is_a_view_a_camera_can_see(samples):
    s = samples["document"]
    page = spotcv.find_document(s.image)
    assert np.abs(page.polygon - s.truth[0].polygon).max() < 1
    flat = spotcv.scan(s.image)
    assert flat.shape[1] / flat.shape[0] == pytest.approx(210 / 297, rel=0.01)          # 진짜 A4의 비율


def test_chessboard_corners_match_the_truth(samples):
    s = samples["chessboard"]
    d = s.truth[0]
    ok, found = cv2.findChessboardCorners(cv2.cvtColor(s.image, cv2.COLOR_BGR2GRAY), tuple(d.data["pattern"]))
    assert ok
    truth, found = np.float32(d.data["corners"]), found.reshape(-1, 2)
    assert min(np.abs(found - truth).max(), np.abs(found[::-1] - truth).max()) < 2.0


def test_color_truth_sits_on_that_color(samples):
    s = samples["colors"]
    hue = cv2.cvtColor(s.image, cv2.COLOR_BGR2HSV)[..., 0]
    want = {"red": 0, "orange": 12, "yellow": 27, "green": 62, "blue": 108, "purple": 142}
    for d in s.truth:
        h = np.median(hue[d.mask(s.image.shape)].astype(float))
        assert min(abs(h - want[d.label]), 180 - abs(h - want[d.label])) < 12, (d.label, h)


def test_shelf_holds_the_same_product_several_times(samples):
    product, shelf = samples["product"], samples["shelf"]
    label = product.truth[0].label
    assert len(product.truth) == 1 and len(shelf.truth) >= 3 and {d.label for d in shelf.truth} == {label}
    # 정답 자리의 그림이 정말 그 물건인지, 펴서 견줘요.
    flat = lambda s, d: cv2.warpPerspective(s.image, cv2.getPerspectiveTransform(d.polygon, np.float32([[0, 0], [89, 0], [89, 119], [0, 119]])), (90, 120))
    want = flat(product, product.truth[0]).astype(float).ravel()
    for d in shelf.truth:
        assert np.corrcoef(want, flat(shelf, d).astype(float).ravel())[0, 1] > 0.85, d


@pytest.mark.parametrize("name", ["crossing", "conveyor"])
def test_videos_move_with_steady_ids(name):
    frames = list(itertools.islice(datasets.video(name), 24))
    assert len(frames) == 24 and all(f.shape == (720, 960, 3) for f, _ in frames)
    tracks = {}
    for _, truth in frames:
        assert len({d.id for d in truth}) == len(truth)
        for d in truth:
            tracks.setdefault(d.id, []).append(d.center)
    long = [np.array(t) for t in tracks.values() if len(t) > 15]
    assert len(long) >= 2
    for t in long:
        step = np.linalg.norm(np.diff(t, axis=0), axis=1)
        assert 1 < np.median(step) < 30 and step.max() < 40
    first, _ = next(datasets.video(name))
    assert np.array_equal(first, frames[0][0])


def test_make_scene_places_my_own_picture_where_asked():
    mine = np.zeros((40, 80, 3), np.uint8)
    mine[:] = (0, 0, 255)
    s = datasets.make_scene([("내것", mine)], spots=[(200, 100, 2.0, 90)], background="white", size=(400, 300))
    d, = s.truth
    assert s.image.shape == (300, 400, 3) and d.label == "내것" and d.angle == 90
    assert d.center == pytest.approx((200, 100), abs=0.1) and d.box[2:] == pytest.approx((80, 160), abs=1.5)
    assert s.image[100, 200, 2] > 200 and s.image[100, 200, 0] < 40
    assert not mine[..., :2].any()


def test_make_scene_keeps_transparent_parts_clear():
    ring = np.zeros((101, 101, 4), np.uint8)
    cv2.circle(ring, (50, 50), 45, (0, 0, 255, 255), -1)
    cv2.circle(ring, (50, 50), 20, (0, 0, 0, 0), -1)
    s = datasets.make_scene([("ring", ring)], spots=[(100, 100, 1)], background=np.full((200, 200, 3), 200, np.uint8))
    assert s.image[100, 100].min() > 150 and s.image[100, 67, 2] > 200 and s.image[100, 67, 0] < 40
    assert s.truth[0].area == pytest.approx(np.pi * 45 ** 2, rel=0.05)


def test_make_scene_random_places_do_not_overlap():
    s = datasets.make_scene(["mug", "key", "book", "phone"], seed=5)
    assert [d.label for d in s.truth] == ["mug", "key", "book", "phone"]
    assert all(a.iou(b) == 0 for a, b in itertools.combinations(s.truth, 2))
    assert not np.array_equal(s.image, datasets.make_scene(["mug", "key", "book", "phone"], seed=6).image)


def test_make_scene_bad_input():
    with pytest.raises(ValueError, match="spots"):
        datasets.make_scene(["mug", "key"], spots=[(10, 10)])
    for spot in ((1,), (1, 2, 0), (1, float("nan"))):
        with pytest.raises(ValueError, match="배율"):
            datasets.make_scene(["mug"], spots=[spot])
    with pytest.raises(ValueError, match="투명"):
        datasets.make_scene([("x", np.zeros((9, 9, 4), np.uint8))])
    with pytest.raises(ValueError, match="자리"):
        datasets.make_scene(["book"] * 80)
    with pytest.raises(ImageError):
        datasets.make_scene([("x", None)])


def test_augment_moves_the_truth_with_the_picture():
    image = np.full((400, 500, 3), 90, np.uint8)
    image[150:250, 200:350] = (40, 220, 240)
    truth = [Detection.from_box("책", 1, (200, 150, 149, 99), angle=0, data={"start": [200, 150]})]
    kept = image.copy()
    for seed in range(8):
        out, moved = datasets.augment(image, truth, seed=seed)
        d, = moved
        mask = cv2.inRange(out, (0, 130, 130), (140, 255, 255)) > 0
        want = d.mask(out.shape)
        assert (mask & want).sum() / (mask | want).sum() > 0.93, seed
        e = d.polygon[1] - d.polygon[0]
        turn = (np.degrees(np.arctan2(-e[1], e[0])) - d.angle + 180) % 360 - 180
        assert abs(turn) < 6 and d.data["start"] == pytest.approx(d.polygon[0].tolist(), abs=0.02)
        assert np.array_equal(out, datasets.augment(image, truth, seed=seed)[0])
    assert np.array_equal(image, kept) and truth[0].data == {"start": [200, 150]} and truth[0].box[0] == 200


def test_augment_with_everything_off_changes_nothing(samples):
    image, truth = samples["shapes"].image, samples["shapes"].truth
    out, moved = datasets.augment(image, truth, rotation=0, scale=(1, 1), perspective=0, light=0, blur=0, noise=0, jpeg=None)
    assert np.array_equal(out, image) and [d.to_dict() for d in moved] == [d.to_dict() for d in truth]


def test_augment_drops_what_left_the_picture_and_checks_input():
    image = np.zeros((100, 100, 3), np.uint8)
    corner = [Detection.from_box("a", 1, (0, 0, 8, 8)), Detection.from_box("b", 1, (45, 45, 10, 10))]
    _, moved = datasets.augment(image, corner, scale=(2, 2), rotation=0, perspective=0)
    assert [d.label for d in moved] == ["b"]
    with pytest.raises(ValueError, match="jpeg"):
        datasets.augment(image, corner, jpeg=300)
    with pytest.raises(ValueError, match="scale"):
        datasets.augment(image, corner, scale=(0, 1))


# ------------------------------------------------------------------ enhance
CLEAN = ("desk", "shapes", "colors", "document", "shelf", "codes")


@pytest.mark.parametrize("name", CLEAN)
def test_enhance_leaves_good_pictures_alone(samples, name):
    image = samples[name].image
    before = image.copy()
    out = enhance.enhance(image)
    assert psnr(out, image) > 32, name
    assert np.array_equal(image, before) and out is not image


@pytest.mark.parametrize("name", ["desk", "shelf", "colors"])
def test_each_fix_brings_the_picture_closer_to_the_clean_one(samples, name):
    clean = cv2.resize(samples[name].image, (480, 360), interpolation=cv2.INTER_AREA)
    rng = np.random.default_rng(0)
    to8 = lambda f: np.clip(f, 0, 255).astype(np.uint8)
    f = clean.astype(np.float32)
    cases = [("white_balance", to8(f * np.float32([0.72, 1, 1.12])), 3), ("white_balance", to8(f * np.float32([1.1, 1, 0.75])), 3),
             ("auto_brightness", to8(f * 0.4), 6), ("auto_contrast", to8(f * 0.4 + 75), 3),
             ("denoise", to8(f + rng.normal(0, 15, f.shape)), 3.5), ("sharpen", cv2.GaussianBlur(clean, (0, 0), 2.0), 0.8),
             ("dehaze", to8(f * 0.5 + 215 * 0.5), 5)]
    for fix, bad, gain in cases:
        assert psnr(getattr(enhance, fix)(bad), clean) > psnr(bad, clean) + gain, (name, fix)


@pytest.mark.parametrize("name", ["desk", "shelf", "colors", "document"])
def test_each_fix_does_no_harm_to_a_clean_picture(samples, name):
    for fix in ("white_balance", "auto_brightness", "auto_contrast", "denoise", "sharpen", "dehaze"):
        assert psnr(getattr(enhance, fix)(samples[name].image), samples[name].image) > 28, (name, fix)


def test_dehaze_follows_depth(samples):
    clean = samples["desk"].image
    through = np.linspace(0.35, 0.9, 720)[:, None, None]        # 위쪽이 멀어서 더 뿌연 사진
    foggy = np.clip(clean * through + 215 * (1 - through), 0, 255).astype(np.uint8)
    assert psnr(enhance.dehaze(foggy), clean) > psnr(foggy, clean) + 5
    assert np.array_equal(enhance.dehaze(foggy, 0), foggy)


def test_options_of_fixes(samples):
    image = samples["colors"].image[:300, :300]
    assert np.array_equal(enhance.sharpen(image, 0), image) and np.array_equal(enhance.denoise(image, 0), image)
    assert not np.array_equal(enhance.sharpen(image, 1.0), image) and not np.array_equal(enhance.denoise(image, 8), image)
    for call in (lambda: enhance.sharpen(image, -1), lambda: enhance.denoise(image, float("nan")), lambda: enhance.dehaze(image, 2)):
        with pytest.raises(ValueError):
            call()


def test_enhance_repairs_a_dark_yellow_noisy_photo(samples):
    clean = samples["desk"].image[:360, :480]
    bad = np.clip(clean * np.float32([0.35, 0.5, 0.55]) + np.random.default_rng(1).normal(0, 5, clean.shape), 0, 255).astype(np.uint8)
    assert psnr(enhance.enhance(bad), clean) > psnr(bad, clean) + 6


@pytest.mark.parametrize("name", ["desk", "shelf"])
def test_brightening_does_not_bring_out_the_noise(samples, name):
    # 어두울 때는 안 보이던 약한 잡음을 그대로 두고 밝히면, 약한 잡음이 센 잡음보다 더 지저분해졌어요.
    clean = cv2.resize(samples[name].image, (480, 360), interpolation=cv2.INTER_AREA)
    dark = lambda noise: np.clip(np.rint(clean * 0.25 + np.random.default_rng(1).normal(0, noise, clean.shape)), 0, 255).astype(np.uint8)
    best = enhance.enhance(dark(0))
    after = [enhance.enhance(dark(noise)) for noise in (2, 3, 5)]
    assert all(enhance._noise(out) < 4 for out in after)
    close = [psnr(out, best) for out in after]
    assert close[0] > close[1] > close[2] and close[1] > 25


def test_heavy_noise_is_removed_too(samples):
    clean = cv2.resize(samples["desk"].image, (480, 360), interpolation=cv2.INTER_AREA)
    bad = np.clip(clean + np.random.default_rng(0).normal(0, 30, clean.shape), 0, 255).astype(np.uint8)
    out = enhance.denoise(bad)
    assert enhance._noise(out) < enhance._noise(bad) / 4 and psnr(out, clean) > psnr(bad, clean) + 7


def _page():
    page = np.full((500, 400, 3), 245, np.uint8)
    for y in range(60, 460, 32):
        cv2.putText(page, "even light on every line", (30, y), 0, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    return page


def test_remove_shadow_evens_the_paper():
    page = _page()
    yy, xx = np.mgrid[0:500, 0:400]
    light = cv2.GaussianBlur(np.where(xx + yy * 0.5 > 330, 0.5, 1.0).astype(np.float32), (0, 0), 12)
    bad = (page * light[..., None]).astype(np.uint8)
    out = enhance.remove_shadow(bad)
    assert psnr(out, page) > psnr(bad, page) + 10
    assert psnr(enhance.remove_shadow(page), page) > 35


@pytest.mark.parametrize("color", [(70, 170, 60), (40, 40, 215), (30, 210, 235), (180, 245, 250), (35, 35, 35)])
def test_remove_shadow_keeps_large_colored_areas(color):
    page = _page()
    page[180:330, 30:370] = color
    yy, xx = np.mgrid[0:500, 0:400]
    shade = cv2.GaussianBlur(np.where(xx + yy * 0.5 > 330, 0.55, 1.0).astype(np.float32), (0, 0), 8)[..., None] * np.ones(3)
    sky = 1 - (1 - shade) * (0.8, 1, 1.15)                      # 하늘빛을 받아 푸른 그늘
    slope = np.linspace(1, 0.4, 400)[None, :, None] * np.ones((500, 1, 3))
    pale = min(color) > 150                                     # 옅은 노랑에 푸른 그늘이 지면 회색이라, 흰 종이의 그늘과 구별되지 않아요.
    for light in (np.ones_like(shade), shade, slope) + (() if pale else (sky,)):
        out = enhance.remove_shadow((page * light).astype(np.uint8))
        blocks = cv2.resize(out[190:320, 50:350], (6, 3), interpolation=cv2.INTER_AREA).astype(int)
        assert np.median(np.abs(blocks - color).max(axis=2)) < 20               # 색칠한 면은 제 색으로 남고
        assert np.abs(cv2.medianBlur(out, 5)[[20, 480]].astype(int) - 245).max() < 25           # 종이는 고르게 하얘요.


def test_gamma_is_the_known_curve():
    ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
    out = enhance.gamma(ramp, 2.0)
    assert out[4, 0, 0] == round(255 * (64 / 255) ** 0.5) and out[0, 0, 0] == 0 and out[-1, -1, 0] == 255
    assert np.array_equal(enhance.gamma(ramp, 1)[..., 0], ramp)
    with pytest.raises(ValueError):
        enhance.gamma(ramp, 0)


def test_enhance_odd_and_bad_input():
    fixes = [getattr(enhance, n) for n in enhance.__all__ if n != "gamma"] + [lambda image: enhance.gamma(image, 1.5)]
    for fix in fixes:
        for image in (np.zeros((1, 1), np.uint8), np.full((3, 50, 3), 255, np.uint8), np.zeros((64, 64), np.float32), np.full((40, 40, 4), 77, np.uint8)):
            out = fix(image)
            assert out.shape == (*image.shape[:2], 3) and out.dtype == np.uint8
        with pytest.raises(ImageError):
            fix(None)
    flat = np.full((60, 80, 3), 128, np.uint8)
    assert np.abs(enhance.enhance(flat).astype(int) - 128).max() <= 3


# ------------------------------------------------------------------ lines
def _edge(angle, offset=0.0, size=(480, 640), blur=0.8):
    """한쪽은 어둡고 한쪽은 밝은 그림. 경계는 한가운데서 offset만큼 떨어진, angle도의 직선이에요."""
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.radians(angle)
    d = (xx - w / 2) * np.sin(a) + (yy - h / 2) * np.cos(a) - offset
    return np.clip(60 + 140 / (1 + np.exp(np.clip(-d / blur * 1.7, -50, 50))), 0, 255).astype(np.uint8)


def _off(d, angle, offset, size=(480, 640)):
    a, p = np.radians(angle), np.array([d.data["start"], d.data["end"]])
    return np.abs((p[:, 0] - size[1] / 2) * np.sin(a) + (p[:, 1] - size[0] / 2) * np.cos(a) - offset).max()


@pytest.mark.parametrize("angle", [0, 17, 45, 90, 133, 179])
def test_line_place_and_angle_are_exact(angle):
    d, = LineDetector().detect(_edge(angle, 20.3))
    assert _off(d, angle, 20.3) < 0.3
    assert abs((d.angle - angle + 90) % 180 - 90) < 0.1 and 0 <= d.angle < 180
    assert d.data["length"] == pytest.approx(np.hypot(*np.subtract(d.data["start"], d.data["end"])), abs=0.1)
    assert d.data["length"] > 380 and d.kind == "line" and len(d.polygon) == 4 and d.area > 0


@pytest.mark.parametrize("find", [LineDetector, lambda **k: _WithHough(**k)])
def test_box_has_four_sides(find):
    image = np.full((400, 500, 3), 60, np.uint8)
    box = np.float32([[120, 90], [390, 130], [360, 320], [95, 280]])
    big = np.zeros((1600, 2000, 3), np.uint8) + 60
    cv2.fillPoly(big, [np.int32(np.rint(box * 4 + 1.5))], (200, 190, 180))
    image = cv2.resize(big, (500, 400), interpolation=cv2.INTER_AREA)
    lines = find().detect(image)
    assert len(lines) == 4
    for i in range(4):
        a, b = box[i], box[(i + 1) % 4]
        ends = [np.float32([d.data["start"], d.data["end"]]) for d in lines]
        assert min(min(np.abs(e - [a, b]).max(), np.abs(e - [b, a]).max()) for e in ends) < 3


class _WithHough(LineDetector):
    _segments = staticmethod(_hough_segments)


@pytest.mark.parametrize("width", [1, 2, 3, 5])
def test_a_drawn_line_is_one_line_not_two_edges(width):
    image = np.full((300, 400), 235, np.uint8)
    cv2.line(image, (50, 60), (340, 210), 30, width, cv2.LINE_AA)
    d, = LineDetector().detect(image)
    ends = sorted([d.data["start"], d.data["end"]])
    assert np.abs(np.subtract(ends, [[50, 60], [340, 210]])).max() < 1.5 + width / 2
    n = np.array([-150, 290]) / np.hypot(150, 290)
    assert max(abs(np.dot(np.subtract(e, (50, 60)), n)) for e in ends) < 0.5
    # cv2.line은 말한 것보다 굵게 그려서, 실제로 칠해진 만큼과 견줘요.
    drawn = (235 - image[:, 200].astype(float)).sum() / 205 * 290 / np.hypot(150, 290)
    assert d.data["thickness"] == pytest.approx(drawn, abs=0.6)
    assert len(LineDetector(max_thickness=0).detect(image)) == 2


def test_broken_line_is_joined_but_far_pieces_are_not():
    image = np.full((200, 640), 30, np.uint8)
    for x0, x1 in ((40, 150), (155, 290), (296, 400), (480, 600)):
        cv2.line(image, (x0, 100), (x1, 100), 220, 3)
    spans = sorted(sorted([d.data["start"][0], d.data["end"][0]]) for d in LineDetector(max_gap=12).detect(image))
    assert np.abs(np.subtract(spans, [[40, 400], [480, 600]])).max() < 4


def test_parallel_lines_stay_apart():
    image = np.full((300, 400), 230, np.uint8)
    for y in range(40, 260, 30):
        cv2.line(image, (30, y), (370, y), 40, 2)
    ys = sorted(d.center[1] for d in LineDetector().detect(image))
    assert np.allclose(ys, np.arange(40, 260, 30), atol=0.8)


def test_noise_and_smooth_pictures_have_no_lines():
    rng = np.random.default_rng(3)
    detect = LineDetector().detect
    white = np.clip(rng.normal(128, 30, (480, 640, 3)), 0, 255).astype(np.uint8)
    assert len(detect(white)) == 0
    assert len(detect(cv2.GaussianBlur(white, (0, 0), 1.5))) <= 2
    assert detect(np.full((200, 200), 128, np.uint8)) == []
    ramp = np.tile(np.linspace(0, 255, 640).astype(np.uint8), (300, 1))
    assert detect(ramp) == []
    disk = np.zeros((300, 300), np.uint8)
    cv2.circle(disk, (150, 150), 90, 255, -1, cv2.LINE_AA)
    assert len(detect(disk)) == 0


def test_line_survives_noise():
    noisy = np.clip(_edge(33, -15) + np.random.default_rng(0).normal(0, 25, (480, 640)), 0, 255).astype(np.uint8)
    d, = LineDetector().detect(noisy)
    assert _off(d, 33, -15) < 1 and abs(d.angle - 33) < 0.5 and d.data["length"] > 350


def test_min_length_and_registry_and_bad_input(samples):
    image = samples["chessboard"].image
    assert all(d.data["length"] >= 120 for d in spotcv.create("line", min_length=120).detect(image))
    assert len(LineDetector(min_length=25).detect(image)) > len(LineDetector(min_length=250).detect(image)) >= 4
    d = LineDetector().detect(image)[0]
    assert Detection.from_dict(d.to_dict()).data == d.data
    for bad in (dict(min_length=0), dict(max_gap=-1), dict(max_thickness=-1)):
        with pytest.raises(ValueError):
            LineDetector(**bad)
    with pytest.raises(ImageError):
        LineDetector().detect(None)
    assert LineDetector().detect(np.zeros((2, 2), np.uint8)) == []
