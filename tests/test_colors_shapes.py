"""색 인식기와 도형 인식기의 시험. 정답을 아는 그림을 그려서 확인해요."""
import json

import cv2
import numpy as np
import pytest

import scenes
from spotcv import create, datasets
from spotcv.detectors import colors
from spotcv.detectors.colors import ColorDetector
from spotcv.detectors.shapes import ShapeDetector

DARK, WHITE = (48, 44, 42), (228, 228, 228)
SAMPLES = {"red": (40, 35, 200), "orange": (20, 130, 245), "yellow": (30, 215, 240), "green": (60, 160, 50), "cyan": (210, 200, 30),
           "blue": (190, 80, 30), "purple": (160, 40, 120), "pink": (180, 110, 250), "brown": (25, 70, 135)}


def canvas(color=DARK, size=(640, 480)):
    return np.full((size[1], size[0], 3), color, np.uint8)


def camera(img, seed=1, **how):
    return scenes.camera(img, seed, **how)


def regular(n, center, r, turn=0.0):
    a = np.radians(turn) + np.arange(n) * 2 * np.pi / n
    return np.stack([center[0] + r * np.cos(a), center[1] - r * np.sin(a)], 1)


def turned_box(center, w, h, angle):
    """angle: 반시계 방향 도"""
    a = np.radians(angle)
    u, v = np.array([np.cos(a), -np.sin(a)]) * w / 2, np.array([np.sin(a), np.cos(a)]) * h / 2
    return np.array(center) + np.array([-u - v, u - v, u + v, -u + v])


def fill(img, points, color):
    """부분 픽셀 자리까지 맞게 칠해요."""
    k = 8
    lo = np.floor(np.min(points, 0)).astype(int) - 2
    hi = np.ceil(np.max(points, 0)).astype(int) + 3
    patch = np.zeros(((hi[1] - lo[1]) * k, (hi[0] - lo[0]) * k), np.uint8)
    cv2.fillPoly(patch, [np.rint((np.asarray(points) - lo + 0.5) * k - 0.5).astype(np.int32)], 255)
    small = cv2.resize(patch, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    y0, x0 = max(lo[1], 0), max(lo[0], 0)
    y1, x1 = min(hi[1], img.shape[0]), min(hi[0], img.shape[1])
    part, share = img[y0:y1, x0:x1], small[y0 - lo[1]:y1 - lo[1], x0 - lo[0]:x1 - lo[0], None]
    part[:] = np.rint(part * (1 - share) + np.float32(color) * share).astype(np.uint8)


def ring_points(center, a, b, angle=0.0):
    t, r = np.linspace(0, 2 * np.pi, 360, endpoint=False), np.radians(angle)
    x, y = a * np.cos(t), b * np.sin(t)
    return np.stack([center[0] + x * np.cos(r) + y * np.sin(r), center[1] - x * np.sin(r) + y * np.cos(r)], 1)


def corner_error(found, truth):
    return max(np.linalg.norm(found - p, axis=1).min() for p in truth)


# ---------------------------------------------------------------- 색
@pytest.mark.parametrize("back", [DARK, WHITE])
@pytest.mark.parametrize("light", [dict(), dict(gain=0.45), dict(noise=12, jpeg=40), dict(blur=2.0)])
def test_named_colors(back, light):
    img, truth = canvas(back, (960, 480)), {}
    for i, (name, bgr) in enumerate(SAMPLES.items()):
        truth[name] = (100 + 185 * (i % 5), 130 + 220 * (i // 5))
        cv2.circle(img, truth[name], 55, bgr, -1, cv2.LINE_AA)
    if light.get("gain") and back == DARK:      # 어두운 배경뿐이면 주황과 갈색은 구별할 근거가 없어요.
        cv2.rectangle(img, (860, 300), (940, 400), WHITE, -1)
    found = ColorDetector().detect(camera(img, **light))
    assert sorted(d.label for d in found) == sorted(SAMPLES)
    for d in found:
        assert np.hypot(*np.subtract(d.center, truth[d.label])) < 2
        assert abs(d.area / (np.pi * 55 ** 2) - 1) < 0.1
        assert d.kind == "color" and d.angle is None and 0.5 <= d.score <= 1
        json.dumps(d.to_dict())


def test_color_bright_light():
    img = canvas(DARK)
    for i, name in enumerate(("red", "green", "blue", "yellow")):
        cv2.circle(img, (80 + 160 * i, 240), 50, SAMPLES[name], -1)
    assert [d.label for d in sorted(ColorDetector().detect(camera(img, gain=1.5)), key=lambda d: d.center[0])] == ["red", "green", "blue", "yellow"]


def _balls(names, back=WHITE, gain=1.0, shade=0.3):
    """한쪽이 밝고 반대쪽이 어두운 공. 밝기는 255에서 잘려요."""
    y, x = np.mgrid[0:240, 0:160 * len(names)].astype(np.float32)
    img = np.full((240, 160 * len(names), 3), back, np.float32)
    for i, name in enumerate(names):
        dx, dy = x - 80 - 160 * i, y - 120
        light = 1 - shade * np.clip((dx + dy) / 140 + 0.5, 0, 1)
        img = np.where((np.hypot(dx, dy) < 55)[..., None], light[..., None] * np.float32(SAMPLES[name]), img)
    noise = np.random.default_rng(1).normal(0, 2, img.shape)
    return np.clip(img * gain + noise, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("back", [WHITE, (178, 178, 178)])
@pytest.mark.parametrize("gain", [0.35, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2])
def test_orange_and_brown_in_any_light(gain, back):
    names = ["orange", "brown", "yellow", "orange"] if gain <= 1 else ["orange", "yellow", "orange"]
    img = _balls(names, back, gain)
    if back != WHITE:       # 회색 바탕뿐이면 어두운 조명인지 알 수 없어서 흰 종이를 놓아요.
        img[:20, :200] = np.uint8(np.multiply(WHITE, min(gain, 1)))
    assert [d.label for d in sorted(ColorDetector().detect(img), key=lambda d: d.center[0])] == names


@pytest.mark.parametrize("shade", [0.0, 0.3])
@pytest.mark.parametrize("gain", [1.3, 1.5])
def test_orange_stays_orange_when_overexposed(gain, shade):
    names = ["orange", "yellow", "red", "orange"]
    found = ColorDetector().detect(_balls(names, gain=gain, shade=shade))
    assert [d.label for d in sorted(found, key=lambda d: d.center[0])] == names


def test_rainbow_keeps_its_bands():
    hue = np.tile(np.arange(180, dtype=np.uint8).repeat(5), (200, 1))
    full = np.full_like(hue, 255)
    found = ColorDetector().detect(cv2.cvtColor(np.dstack([hue, full, full]), cv2.COLOR_HSV2BGR))
    bands = [(d.label, round(d.box[0] / 5)) for d in sorted(found, key=lambda d: d.box[0])]
    assert [b[0] for b in bands] == ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "red"]
    assert abs(dict(bands)["yellow"] - 23) <= 2


def test_brown_box_on_dark_desk_is_not_orange():
    img = canvas((75, 72, 70))
    cv2.rectangle(img, (200, 150), (400, 330), SAMPLES["brown"], -1)
    assert ColorDetector().detect(img).labels == ["brown"]


def test_touching_orange_and_brown_stay_apart():
    img = canvas(WHITE)
    img[100:300, 100:300], img[100:300, 300:500] = SAMPLES["orange"], SAMPLES["brown"]
    assert sorted(ColorDetector().detect(camera(img)).labels) == ["brown", "orange"]


def test_color_on_tiny_pictures():
    for h, w in ((1, 1), (1, 40), (3, 3), (16, 16)):
        found = ColorDetector(["red", "gray"], min_area=1).detect(np.full((h, w, 3), (20, 30, 220), np.uint8))
        assert len(found) == (h == 16)


def test_color_selection_and_korean_names():
    img = canvas(WHITE)
    cv2.circle(img, (150, 240), 60, SAMPLES["red"], -1)
    cv2.circle(img, (450, 240), 60, SAMPLES["blue"], -1)
    for want, answer in (("red", ["red"]), ("빨강", ["red"]), ("파란색", ["blue"]), (["Red", "파랑"], ["blue", "red"]), ("green", [])):
        assert sorted(d.label for d in create("color", colors=want).detect(img)) == answer
    with pytest.raises(ValueError, match="쓸 수 있는"):
        ColorDetector("뷁")
    for bad in ([], {}, 3, {"내 색": (1, 2)}, {"내 색": (300, 0, 0)}):
        with pytest.raises(ValueError):
            ColorDetector(bad)


def test_neutral_colors_are_opt_in():
    img = canvas((128, 128, 128))
    cv2.circle(img, (120, 240), 60, (245, 245, 245), -1)
    cv2.circle(img, (450, 240), 60, (15, 15, 15), -1)
    img = camera(img)
    assert ColorDetector().detect(img) == []
    found = {d.label: d for d in ColorDetector(["white", "gray", "검정"]).detect(img)}
    assert set(found) == {"white", "gray", "black"}
    assert abs(found["white"].center[0] - 120) < 2 and abs(found["black"].center[0] - 450) < 2


def test_red_hue_wraps_and_highlight_is_filled():
    img = canvas(DARK)
    img[140:340, 200:320] = (20, 45, 200)       # 색상값이 0을 넘나드는 두 빨강
    img[140:340, 320:440] = (45, 20, 200)
    cv2.circle(img, (290, 220), 18, (250, 250, 250), -1)
    (d,) = ColorDetector().detect(camera(img))
    assert d.label == "red" and abs(d.area - 240 * 200) < 0.04 * 240 * 200
    assert 0.9 < d.data["fill"] < 0.99
    assert np.abs(np.subtract(d.data["bgr"], (32, 32, 200))).max() < 20


def test_color_angle_and_no_edge_ghosts():
    img = canvas((190, 80, 30))                 # 파랑 위의 노랑: 섞인 테두리가 초록으로 보이기 쉬워요.
    fill(img, turned_box((320, 240), 220, 60, 30), SAMPLES["yellow"])
    found = {d.label: d for d in ColorDetector().detect(camera(img, blur=1.0))}
    assert set(found) == {"blue", "yellow"}
    assert abs(found["yellow"].angle - 30) < 1.5
    assert found["yellow"].size == pytest.approx((220, 60), abs=4)


def test_color_from_sample_survives_dim_light():
    teal = (120, 130, 20)
    photo = canvas(WHITE)
    cv2.rectangle(photo, (200, 150), (320, 270), teal, -1)
    det = ColorDetector.from_sample(camera(photo), (195, 145, 130, 130), "우리 상자")
    scene = canvas(DARK)
    cv2.circle(scene, (150, 200), 50, teal, -1)
    cv2.circle(scene, (400, 200), 50, SAMPLES["green"], -1)
    for gain in (0.45, 0.7, 1.0, 1.4):
        (d,) = det.detect(camera(scene, gain=gain))
        assert d.label == "우리 상자" and abs(d.center[0] - 150) < 2
    assert [d.label for d in ColorDetector({"a": teal, "b": np.full((9, 9, 3), SAMPLES["green"], np.uint8)}).detect(scene)] in (["a", "b"], ["b", "a"])
    for box in ((900, 900, 20, 20), (10, 10, 0, 5), (10, 10, float("nan"), 5)):
        with pytest.raises(ValueError):
            ColorDetector.from_sample(photo, box, "x")


def test_color_min_area():
    img = canvas(DARK)
    cv2.rectangle(img, (100, 100), (119, 119), SAMPLES["red"], -1)
    assert len(ColorDetector(min_area=300).detect(img)) == 1
    assert ColorDetector(min_area=500).detect(img) == []
    for bad in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            ColorDetector(min_area=bad)


# ---------------------------------------------------------------- 도형
def draw_all(img, colors, r=52, turn=17.0):
    """여덟 도형을 두 줄로 그리고 {이름: (가운데, 둘레)}를 돌려줘요."""
    spots = [(100 + 160 * (i % 4) + 0.3, 130 + 220 * (i // 4) + 0.6) for i in range(8)]
    c = iter(spots)
    truth = {}
    star = [regular(5, (0, 0), r, turn)[i // 2] if i % 2 == 0 else regular(5, (0, 0), r * 0.42, turn + 36)[i // 2] for i in range(10)]
    make = {"triangle": lambda p: regular(3, p, r, turn), "square": lambda p: regular(4, p, r, turn), "rectangle": lambda p: turned_box(p, r * 2, r * 1.1, turn),
            "pentagon": lambda p: regular(5, p, r, turn), "hexagon": lambda p: regular(6, p, r, turn), "circle": lambda p: ring_points(p, r, r),
            "ellipse": lambda p: ring_points(p, r, r * 0.6, turn), "star": lambda p: np.array(star) + p}
    for i, (name, f) in enumerate(make.items()):
        p = next(c)
        truth[name] = p, f(p)
        fill(img, truth[name][1], colors[i % len(colors)])
    return truth


def check_all(found, truth, near=1.0):
    assert sorted(d.label for d in found) == sorted(truth)
    for d in found:
        center, points = truth[d.label]
        assert np.hypot(*np.subtract(d.center, points.mean(0))) < near, d.label
        assert d.kind == "shape"
        json.dumps(d.to_dict())
        if d.data["sides"]:
            assert len(d.polygon) == (10 if d.label == "star" else d.data["sides"])
            assert corner_error(d.polygon, points) < (3 if d.label == "star" else 2) * near, d.label


@pytest.mark.parametrize("back,colors", [(DARK, [(40, 200, 230), (190, 90, 30)]), (WHITE, [(45, 40, 195), (90, 90, 90)]), ((120, 120, 120), [(134, 134, 134)])])
@pytest.mark.parametrize("turn", [0.0, 17.0, 40.0])
def test_shapes_clean(back, colors, turn):
    img = canvas(back)
    truth = draw_all(img, colors, turn=turn)
    found = ShapeDetector().detect(cv2.GaussianBlur(img, (0, 0), 0.7))
    check_all(found, truth, near=0.5)
    by = {d.label: d for d in found}
    assert abs(by["circle"].data["radius"] - 52) < 0.5
    assert by["ellipse"].data["axes"] == pytest.approx([104, 62.4], abs=1)
    assert by["rectangle"].data["width"] == pytest.approx(104, abs=1) and by["rectangle"].data["height"] == pytest.approx(57.2, abs=1)
    for name in ("rectangle", "ellipse"):
        assert abs((by[name].angle - turn + 90) % 180 - 90) < 1


@pytest.mark.parametrize("how", [dict(noise=12), dict(noise=12, jpeg=40), dict(blur=2.0), dict(gain=0.45), dict(gain=1.5)])
def test_shapes_bad_camera(how):
    img = canvas(DARK)
    truth = draw_all(img, [(40, 200, 230), (190, 90, 30), (45, 40, 195)])
    check_all(ShapeDetector().detect(camera(img, 3, **how)), truth, near=1.0)


@pytest.mark.parametrize("r", [16, 30])
def test_shapes_small(r):
    img = canvas(WHITE)
    truth = draw_all(img, [(45, 40, 195)], r=r)
    if r == 16:                 # 이만한 별은 넓이가 min_area보다 작아요.
        truth.pop("star"), truth.pop("triangle"), truth.pop("ellipse")
    found = [d for d in ShapeDetector(min_area=150).detect(camera(img)) if d.label in truth]
    check_all(found, truth, near=0.7)


def test_shape_big_picture_keeps_accuracy():
    img = canvas(WHITE, (4000, 3000))
    c = (2103.4, 1200.7)
    fill(img, ring_points(c, 301.5, 301.5), (150, 60, 40))
    corners = turned_box((900, 2200), 700, 500, 12)
    fill(img, corners, (40, 160, 60))
    found = {d.label: d for d in ShapeDetector().detect(img)}
    assert set(found) == {"circle", "rectangle"}
    assert np.hypot(*np.subtract(found["circle"].center, c)) < 0.5 and abs(found["circle"].data["radius"] - 301.5) < 0.5
    assert corner_error(found["rectangle"].polygon, corners) < 1


def test_shape_inside_shape_and_outline_only():
    img = canvas(WHITE)
    fill(img, turned_box((200, 240), 260, 260, 10), (190, 90, 30))
    fill(img, ring_points((200, 240), 70, 70), (40, 200, 230))
    fill(img, regular(3, (200, 240), 40, 90), (45, 40, 195))
    fill(img, ring_points((480, 140), 72, 72), (20, 20, 20))                        # 선으로만 그린 도형
    fill(img, ring_points((480, 140), 69, 69), WHITE)
    cv2.polylines(img, [np.int32(turned_box((480, 350), 170, 110, 0))], True, (20, 20, 20), 8)
    found = ShapeDetector().detect(camera(img))
    assert sorted(d.label for d in found) == ["circle", "circle", "rectangle", "square", "triangle"]
    line = max((d for d in found if d.label == "circle"), key=lambda d: d.center[0])
    assert abs(line.data["radius"] - 72) < 0.7


def test_shape_with_picture_inside_and_split_background():
    img = canvas(WHITE)
    img[:, :320] = (60, 60, 60)
    card = turned_box((320, 240), 260, 180, 20)     # 배경이 반은 어둡고 반은 밝아요.
    fill(img, card, (120, 170, 60))
    for i in range(5):
        cv2.putText(img, "Milk 500", (250, 190 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (250, 250, 250), 2, cv2.LINE_AA)
    boxes = [d for d in ShapeDetector("rectangle").detect(camera(img))]
    assert len(boxes) == 1 and corner_error(boxes[0].polygon, card) < 2


def test_shape_negatives():
    rng = np.random.default_rng(3)
    noise = rng.integers(0, 256, (480, 640, 3), np.uint8)
    y, x = np.mgrid[0:480, 0:640]
    slope = np.repeat((x * 0.2 + y * 0.25).astype(np.uint8)[..., None], 3, 2)
    glow = np.repeat((40 + 200 * np.exp(-((x - 320) ** 2 + (y - 240) ** 2) / 2 / 90 ** 2)).astype(np.uint8)[..., None], 3, 2)
    text = canvas(WHITE)
    for i in range(12):
        cv2.putText(text, "The quick brOwn fox jumps 0123456789", (12, 35 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
    cut = canvas(WHITE)
    cv2.circle(cut, (10, 200), 60, (45, 40, 195), -1)
    cv2.rectangle(cut, (300, 400), (450, 520), (45, 40, 195), -1)
    odd = canvas(DARK)
    for i, name in enumerate(("mug", "heart", "wrench", "ell")):
        thing = next(t for t in scenes.plain_things() if name == _shape_name(t.label))
        odd = scenes.put(odd, thing, scenes.placement(thing, (110 + 200 * (i % 3), 120 + 230 * (i // 3)), 0.8, 20))
    pictures = dict(noise=noise, slope=slope, glow=glow, text=text, cut=cut, odd=odd, flat=canvas(), tiny=canvas(size=(1, 1)), thin=canvas(size=(640, 2)),
                    wood=scenes.empty_scene("wood", 1), blobs=scenes.empty_scene("blobs", 2))
    for name, img in pictures.items():
        assert ShapeDetector().detect(img) == [], name


def _shape_name(label):
    return {"파란 머그": "mug", "빨간 하트": "heart", "회색 렌치": "wrench", "초록 ㄴ자": "ell"}.get(label)


@pytest.mark.parametrize("font,scale", [(cv2.FONT_HERSHEY_SIMPLEX, 1.1), (cv2.FONT_HERSHEY_DUPLEX, 1.5), (cv2.FONT_HERSHEY_COMPLEX, 0.85)])
def test_round_letters_are_not_shapes(font, scale):
    img = canvas(WHITE)
    for i in range(4):
        cv2.putText(img, "QOoo 0801 Do codeO good 90 boot", (12, 60 + 110 * i), font, scale, (20, 20, 20), 2, cv2.LINE_AA)
    assert len(ShapeDetector(["circle", "ellipse"]).detect(camera(img))) == 0


def test_small_shapes_in_a_row_are_not_letters():
    img = canvas(WHITE)
    for i in range(8):
        cv2.circle(img, (60 + 70 * i, 100), 17, (45, 40, 195), -1, cv2.LINE_AA)
        fill(img, turned_box((60 + 45 * i, 200), 36, 36, 0), (120, 60, 30))
        cv2.circle(img, (60 + 70 * i, 300), 17, (30, 30, 30), 2, cv2.LINE_AA)
    found = [d.label for d in ShapeDetector().detect(camera(img))]
    assert found.count("circle") >= 8 and found.count("square") == 8 and len(found) <= 24


@pytest.mark.parametrize("r,gap", [(16, 4), (16, 12), (22, 4)])
def test_tightly_packed_dots_are_not_letters(r, gap):
    img, n = canvas(WHITE, (400, 300)), 0
    for y in range(r + 8, 292 - r, 2 * r + gap):
        for x in range(r + 8, 392 - r, 2 * r + gap):
            cv2.circle(img, (x, y), r, (40, 60, 200), -1, cv2.LINE_AA)
            n += 1
    assert ShapeDetector("circle").detect(camera(img, noise=2)).counts() == {"circle": n}


def test_other_polygons_are_not_forced():
    """사다리꼴, 평행사변형, 팔각형, 반원은 목록에 없는 도형이에요."""
    img = canvas(WHITE)
    fill(img, np.array([(100, 60), (180, 60), (230, 190), (50, 190)]), (190, 90, 30))
    fill(img, np.array([(330, 60), (450, 60), (400, 180), (280, 180)]), (45, 40, 195))
    fill(img, regular(8, (150, 340), 80, 5), (40, 120, 60))
    fill(img, ring_points((420, 340), 80, 80)[:181], (30, 30, 30))
    assert ShapeDetector().detect(camera(img)) == []


def test_shape_selection_and_errors():
    img = canvas(WHITE)
    draw_all(img, [(45, 40, 195)])
    assert [d.label for d in create("shape", shapes="원").detect(img)] == ["circle"]
    assert sorted(d.label for d in ShapeDetector(["사각형", "star"]).detect(img)) == ["rectangle", "square", "star"]
    for bad in ("팔각형", [], 5):
        with pytest.raises(ValueError):
            ShapeDetector(bad)


@pytest.mark.parametrize("make", [ColorDetector, ShapeDetector])
def test_input_untouched_and_repeatable(make):
    img = scenes.empty_scene("clutter", 4)
    keep = img.copy()
    first, again = ([d.to_dict() for d in make().detect(img)] for _ in range(2))
    assert first == again and first
    assert np.array_equal(img, keep)


def test_box_next_to_a_strip_of_another_colour():
    """변의 한쪽 끝에서 옆 띠의 가장자리가 더 또렷해도, 나머지 점들이 가리키는 변을 따라가요. 예전에는 이 그림의 상자 일곱 가운데 둘만 찾았어요."""
    sample = datasets.load("shelf")
    image = datasets.augment(sample.image, seed=3)[0]
    big = [d for d in ShapeDetector("square").detect(image) if d.size[0] > 110]
    assert len(big) >= 7


def test_counting_gives_the_same_answers_as_sorting():
    """세어서 구한 중앙값과 한꺼번에 묶어 만든 칸 번호가, 하나씩 계산한 것과 똑같아야 해요."""
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (41, 53, 3), np.uint8)
    for share in (0.02, 0.5, 1.0):
        mask = np.uint8(rng.random(img.shape[:2]) < share) * 255
        assert [colors._median(img, mask, i) for i in range(3)] == np.median(img[mask > 0], axis=0).tolist()
    b, g, r = (img[..., i].astype(int) >> 2 for i in range(3))
    assert np.array_equal(colors._bins(img), b * 4096 + g * 64 + r)
