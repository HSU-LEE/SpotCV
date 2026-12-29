"""두 그림 맞추기·정렬·달라진 곳·파노라마와 본 그림 찾기. 정답을 아는 그림으로 재요."""
import functools
import struct
import zlib

import cv2
import numpy as np
import pytest

from spotcv import Detection, ImageError, LearnError, Results, create
from spotcv.detectors.template import TemplateDetector, _Slide
from spotcv.features import Match, align, difference, match, stitch
from scenes import background, camera, placement, printed_things, put

W, H = 640, 480


@functools.lru_cache(maxsize=None)
def picture(seed=1, size=(W, H)):
    out = camera(background("clutter", seed, size), seed, noise=2)
    out.flags.writeable = False       # 여러 시험이 함께 써요. 읽기 전용이어도 돼야 해요.
    return out


def view(image, M, size=(W, H), seed=9, **cam):
    """image를 M으로 옮겨 다시 찍은 사진"""
    return camera(cv2.warpPerspective(image, M, size, flags=cv2.INTER_LINEAR, borderValue=(90, 90, 90)), seed, **cam)


def corners(w=W, h=H):
    return np.float64([(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)])


def move(angle=0.0, scale=1.0, shift=(0, 0), tilt=(0, 0), center=(W / 2, H / 2)):
    M = np.eye(3)
    M[:2] = cv2.getRotationMatrix2D(center, angle, scale)
    M[:2, 2] += shift
    P = np.eye(3)
    P[2, :2] = tilt
    return M @ P


def true_points(points, M):
    return cv2.perspectiveTransform(np.float64(points).reshape(-1, 1, 2), M).reshape(-1, 2)


# ---------------------------------------------------------------- match
@pytest.mark.parametrize("M, cam", [
    (move(0, 1, (37, -21)), {}),
    (move(33, 0.8, (10, 15)), {}),
    (move(-120, 1.25, (5, 0)), {"gain": 0.6}),
    (move(10, 0.9, (0, 0), (3e-4, -2e-4)), {"noise": 6, "blur": 0.6}),
])
def test_match_recovers_known_homography(M, cam):
    a = picture()
    m = match(a, view(a, M, **cam))
    assert isinstance(m, Match)
    grid = np.array([(x, y) for x in range(0, W, 40) for y in range(0, H, 40)], float)
    truth = true_points(grid, M)
    seen = ((truth >= 0) & (truth < (W, H))).all(axis=1)       # 두 사진에 함께 찍힌 곳
    error = np.linalg.norm(m.transform(grid) - truth, axis=1)[seen]
    assert error.max() < 1.0 and np.median(error) < 0.3
    assert 0.3 < m.score <= 1
    assert m.points_a.shape == m.points_b.shape and m.points_a.shape[1] == 2
    assert np.median(np.linalg.norm(m.transform(m.points_a) - m.points_b, axis=1)) < 1


def test_match_uses_original_pixels_when_shrunk():
    a = cv2.resize(picture(), (1600, 1200), interpolation=cv2.INTER_CUBIC)
    M = move(12, 0.9, (60, -40), center=(800, 600))
    m = match(a, view(a, M, (1600, 1200)), max_side=640)
    assert np.linalg.norm(m.transform(corners(1600, 1200)) - true_points(corners(1600, 1200), M), axis=1).max() < 3


def test_match_unrelated_or_empty_is_none():
    assert match(picture(4), picture(5)) is None
    flat = np.full((H, W, 3), 120, np.uint8)
    assert match(flat, picture()) is None
    assert match(np.zeros((1, 1), np.uint8), picture()) is None
    noise = [np.random.default_rng(s).integers(0, 255, (160, 200, 3), np.uint8) for s in (1, 2)]
    assert match(*noise) is None
    assert match(picture(), picture()[:, ::-1]) is None        # 거울에 비친 그림


def test_match_is_repeatable_and_pure():
    a, b = picture(), view(picture(), move(20))
    before = a.copy(), b.copy()
    cv2.setRNGSeed(5)
    first = match(a, b)
    cv2.setRNGSeed(77)
    assert np.array_equal(first.matrix, match(a, b).matrix)
    assert np.array_equal(a, before[0]) and np.array_equal(b, before[1])


def test_transform_shapes():
    m = Match(np.array([[1, 0, 5], [0, 1, 7], [0.01, 0, 1.0]]), np.zeros((4, 2)), np.zeros((4, 2)), 1.0)
    assert m.transform((0, 0)) == pytest.approx((5, 7))
    assert m.transform([(0, 0), (100, 0)]).shape == (2, 2)
    assert np.isnan(m.transform((-200, 0))).all()               # 지평선 너머


def test_match_bad_input():
    with pytest.raises(ImageError):
        match(None, picture())
    with pytest.raises(ValueError, match="max_side"):
        match(picture(), picture(), max_side=10)


# ---------------------------------------------------------------- align
def test_align_brings_photo_onto_reference():
    ref = picture(3)
    photo = view(ref, move(25, 1.1, (20, 10)), (800, 600))
    out, m = align(photo, ref)
    assert out.shape == ref.shape and out.dtype == np.uint8
    inside = np.s_[120:360, 160:480]
    assert np.abs(out[inside].astype(int) - ref[inside]).mean() < 6
    assert np.abs(photo[:H, :W][inside].astype(int) - ref[inside]).mean() > 25
    back = m.transform(true_points([(300, 200)], move(25, 1.1, (20, 10))))
    assert back[0] == pytest.approx((300, 200), abs=1)


def test_align_says_why_it_failed():
    with pytest.raises(ImageError, match="같은 장면"):
        align(picture(4), picture(5))


# ---------------------------------------------------------------- difference
def changed(ref):
    """세 곳을 바꾼 그림과 그 자리"""
    out = ref.copy()
    cv2.circle(out, (150, 120), 22, (20, 230, 240), -1, cv2.LINE_AA)
    cv2.rectangle(out, (420, 300), (470, 340), (200, 30, 160), -1)
    out[380:420, 100:150] = cv2.GaussianBlur(ref, (0, 0), 30)[380:420, 100:150] // 2 + 100
    return out, [(150, 120), (445, 320), (125, 400)]


@pytest.mark.parametrize("M, cam", [(np.eye(3), {}), (move(8, 1.05, (12, -9), (1e-4, 5e-5)), {"gain": 0.75, "cast": (1.1, 1, 0.92)})])
def test_difference_finds_changes_only(M, cam):
    ref = picture(6)
    new, spots = changed(ref)
    found = difference(view(new, M, **cam), ref)
    assert all(isinstance(d, Detection) and d.kind == "difference" for d in found)
    where = true_points(spots, M)
    for x, y in where:              # 좌표는 새로 찍은 그림 기준이에요.
        assert any(cv2.pointPolygonTest(d.polygon, (x, y), True) > -4 for d in found), (x, y, found)
    for d in found:
        assert min(np.hypot(*(np.array(d.center) - w)) for w in where) < 45, d


def test_difference_same_scene_is_empty():
    ref = picture(3)
    assert difference(view(ref, move(5, 1, (4, 6)), gain=0.9, noise=4), ref) == []


def test_difference_ignores_uneven_light():
    ref = picture(8)
    light = np.linspace(0.7, 1.1, W)[None, :, None]
    assert difference(np.clip(ref * light, 0, 255).astype(np.uint8), ref) == []


def test_difference_of_screenshots_already_aligned():
    screen = np.full((300, 400, 3), 245, np.uint8)
    cv2.putText(screen, "TOTAL 120", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (30, 30, 30), 2, cv2.LINE_AA)
    new = screen.copy()
    cv2.rectangle(new, (250, 200), (310, 230), (60, 60, 220), -1)
    (d,) = difference(new, screen, aligned=True)
    assert d.box == pytest.approx((250, 200, 60, 30), abs=3)
    assert isinstance(difference(new, screen, aligned=True), Results)       # 다른 인식기처럼 filter, draw, save를 쓸 수 있어요.
    same = difference(screen, screen, aligned=True)
    assert same == [] and isinstance(same, Results)
    assert isinstance(difference(screen[:3, :3], screen[:3, :3], aligned=True), Results)     # 견줄 곳이 없는 작은 그림
    with pytest.raises(ImageError, match="크기"):
        difference(new[:200], screen, aligned=True)
    with pytest.raises(ImageError, match="같은 장면"):
        difference(picture(4), picture(5))
    with pytest.raises(ValueError, match="threshold"):
        difference(new, screen, threshold=0)


# ---------------------------------------------------------------- stitch
def shots(scene, n=4, size=(360, 300), gains=(1, 0.8, 1.15, 0.9)):
    """한 장면을 옆으로 가며 찍은 사진들"""
    h, w = scene.shape[:2]
    out = []
    for i in range(n):
        x = i * (w - size[0]) / (n - 1)
        M = move(4 * (-1) ** i, 1, (0, 0), (1e-4 * (-1) ** i, 0), (size[0] / 2, size[1] / 2)) @ np.array([[1, 0, -x], [0, 1, -(h - size[1]) / 2], [0, 0, 1.0]])
        out.append(view(scene, M, size, seed=i, gain=gains[i], noise=2))
    return out


def test_stitch_restores_the_scene():
    scene = camera(background("clutter", 12, (800, 360)), 1, noise=1)
    photos = shots(scene)
    pano = stitch([photos[i] for i in (2, 0, 3, 1)])        # 순서가 섞여 있어도 돼요.
    assert pano.shape[1] > 740
    m = match(pano, scene)
    assert m is not None and m.score > 0.5
    back = cv2.warpPerspective(pano, m.matrix, (800, 360)).astype(float)
    area = np.s_[50:310, 50:750]
    gain = scene[area].mean() / back[area].mean()
    assert np.abs(back[area] * gain - scene[area]).mean() < 14


def test_stitch_adds_no_empty_border():
    scene = picture(12)
    pano = stitch([scene[:, :420], scene[:, 220:]])
    assert pano.shape == scene.shape and np.abs(pano.astype(int) - scene).mean() < 2
    assert stitch([scene, scene]).shape == scene.shape


def test_stitch_crop_has_no_empty_corner():
    scene = camera(background("clutter", 13, (800, 360)), 1, noise=1)
    full, cut = stitch(shots(scene)), stitch(shots(scene), crop=True)
    assert (full.max(axis=2) == 0).any()
    assert not (cut.max(axis=2) == 0).all(axis=0).any() and (cut.max(axis=2) == 0).mean() < 1e-3
    assert cut.shape[0] > 200 and cut.shape[1] > 560


def test_stitch_flat_light_has_no_seam():
    scene = cv2.GaussianBlur(picture(14, (800, 360)), (0, 0), 1) // 4 + 90
    pano = stitch(shots(scene, gains=(1, 0.8, 1, 0.8)), crop=True).astype(np.float32).mean(axis=2)
    columns = cv2.GaussianBlur(pano.mean(axis=0)[None], (0, 0), 2)[0]
    truth = cv2.GaussianBlur(scene.mean(axis=2).mean(axis=0)[None].astype(np.float32), (0, 0), 2)[0]
    assert np.abs(np.diff(columns)).max() < np.abs(np.diff(truth)).max() + 1.0


def test_stitch_bad_input():
    with pytest.raises(ValueError, match="2장"):
        stitch([picture()])
    with pytest.raises(ValueError, match="목록"):
        stitch(picture())
    with pytest.raises(ImageError, match="3번째"):
        scene = background("clutter", 12, (800, 360))
        stitch([scene[:, :500], scene[:, 250:], picture(50)])


# ---------------------------------------------------------------- template
def icon():
    """톱니바퀴 비슷한 80x64 그림"""
    t = np.full((64, 80, 3), (210, 120, 40), np.uint8)
    cv2.circle(t, (28, 32), 20, (250, 250, 250), -1, cv2.LINE_AA)
    cv2.circle(t, (28, 32), 8, (40, 40, 200), -1, cv2.LINE_AA)
    cv2.putText(t, "Go", (46, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(t, (50, 50), (72, 44), (20, 20, 20), 3, cv2.LINE_AA)
    return t


def paste(scene, template, center, scale=1.0, angle=0.0, alpha=None):
    """template의 한가운데를 center에 놓은 그림"""
    from scenes import Thing
    h, w = template.shape[:2]
    thing = Thing("t", template, np.full((h, w), 255, np.uint8) if alpha is None else alpha)
    return put(scene, thing, placement(thing, (center[0], center[1]), scale, angle), shadow=False)


def test_template_same_size_is_exact():
    scene = picture(40).copy()
    scene[100:164, 200:280] = icon()
    (d,) = TemplateDetector(icon(), label="설정", scales=(1, 1)).detect(scene)
    assert d.label == "설정" and d.kind == "template" and d.score > 0.95
    assert d.center == pytest.approx((239.5, 131.5), abs=0.15)
    assert d.box == pytest.approx((199.5, 99.5, 80, 64), abs=0.5)
    assert d.angle == 0 and d.data["scale"] == pytest.approx(1, abs=0.01)


@pytest.mark.parametrize("scale", [0.5, 0.87, 1.55, 2.0])
def test_template_scale(scale):
    scene = camera(paste(picture(41), icon(), (300.3, 220.7), scale), 1)
    (d,) = TemplateDetector(icon()).detect(scene)
    assert d.center == pytest.approx((300.3, 220.7), abs=0.6)
    assert d.data["scale"] == pytest.approx(scale, rel=0.015)


@pytest.mark.parametrize("angle", [0, 133])
def test_template_rotation(angle):
    scene = camera(paste(picture(42, (400, 300)), icon(), (200, 150), 0.9, angle), 1)
    (d,) = TemplateDetector(icon(), scales=(0.7, 1.3), angles=(0, 360)).detect(scene)
    assert abs((d.angle - angle + 180) % 360 - 180) < 1
    assert d.center == pytest.approx((200, 150), abs=0.5)
    assert d.data["scale"] == pytest.approx(0.9, rel=0.02)


def test_template_angle_range_is_kept():
    scene = paste(picture(42), icon(), (320, 240), 1, 60)
    assert TemplateDetector(icon(), scales=(0.9, 1.1), angles=(-20, 20)).detect(scene) == []
    (d,) = TemplateDetector(icon(), scales=(0.9, 1.1), angles=(-70, 70)).detect(scene)
    assert d.angle == pytest.approx(60, abs=1)


def test_template_many_instances():
    scene, spots = background("white", 1, (W, H)), [(100, 80), (190, 80), (400, 100), (120, 300), (330, 330), (540, 400)]
    for i, p in enumerate(spots):
        scene = paste(scene, icon(), p, [1, 1, 0.7, 1.3, 1, 0.8][i])
    found = TemplateDetector(icon()).detect(camera(scene, 2))
    assert len(found) == len(spots)
    for p in spots:
        assert min(np.hypot(*(np.array(d.center) - p)) for d in found) < 1


def test_template_absent_is_empty():
    t = TemplateDetector(icon(), angles=(-30, 30))
    assert t.detect(picture(60, (400, 300))) == []
    assert t.detect(np.full((H, W), 128, np.uint8)) == []
    assert t.detect(np.random.default_rng(0).integers(0, 255, (120, 160, 3), np.uint8)) == []


def test_template_plain_edge_does_not_match_every_edge():
    """진한 경계 하나가 닮았다고 찾은 것으로 치지 않아요."""
    t = icon()
    t[34:] = 15                     # 위는 무늬, 아래는 검은 천
    scene = np.full((300, 400, 3), 190, np.uint8)
    cv2.rectangle(scene, (0, 170), (400, 300), (15, 15, 15), -1)
    cv2.circle(scene, (90, 80), 40, (15, 15, 15), -1, cv2.LINE_AA)
    assert TemplateDetector(t, angles=(-30, 30)).detect(camera(scene, 1)) == []


def test_template_color_matters():
    other = icon()[..., ::-1].copy()        # 모양은 같고 색만 다른 그림
    assert TemplateDetector(icon(), scales=(0.9, 1.1), threshold=0.8).detect(paste(background("white", 1, (W, H)), other, (300, 200))) == []


def test_template_alpha():
    alpha = np.zeros((64, 80), np.uint8)
    cv2.circle(alpha, (28, 32), 24, 255, -1)
    rgba = np.dstack([icon(), alpha])
    for bg, t in (("dark", TemplateDetector(rgba)), ("clutter", TemplateDetector(icon(), mask=alpha > 0))):
        (d,) = t.detect(camera(paste(background(bg, 3, (W, H)), icon(), (350, 200), 1.2, alpha=alpha), 1))
        assert d.score > 0.9
        assert d.center == pytest.approx((350 + (28 - 39.5) * 1.2, 200 + .5 * 1.2), abs=0.8)
        assert d.size == pytest.approx((48 * 1.2, 48 * 1.2), abs=3)


def test_template_larger_than_picture():
    big = cv2.resize(icon(), (800, 640), interpolation=cv2.INTER_CUBIC)
    assert TemplateDetector(big, scales=(1, 2)).detect(picture(43)) == []
    scene = camera(paste(picture(43), big, (300, 230), 0.5), 1)
    (d,) = TemplateDetector(big, scales=(0.3, 2)).detect(scene)
    assert d.data["scale"] == pytest.approx(0.5, rel=0.01)
    assert TemplateDetector(icon()).detect(np.zeros((3, 3), np.uint8)) == []


def test_template_printed_box_in_camera_noise():
    thing = printed_things(n=1)[0]
    scene = camera(put(background("wood", 5), thing, placement(thing, (500, 350), 0.8, 20)), 3, gain=0.6, noise=6, jpeg=60)
    (d,) = create("template", template=thing.image, angles=(-45, 45)).detect(scene)
    assert d.angle == pytest.approx(20, abs=0.5) and d.center == pytest.approx((500, 350), abs=0.7)


def test_template_is_repeatable_and_pure():
    t, scene = icon(), paste(picture(41), icon(), (300, 220))
    before = t.copy(), scene.copy()
    d = TemplateDetector(t)
    assert [x.to_dict() for x in d.detect(scene)] == [x.to_dict() for x in d.detect(scene)]
    assert np.array_equal(t, before[0]) and np.array_equal(scene, before[1])


def test_template_memory_does_not_grow_with_video():
    d = TemplateDetector(icon(), scales=(0.3, 0.6))
    for _ in range(2):
        for s in np.linspace(0.3, 0.6, 60):         # 화면마다 크기가 조금씩 달라요.
            d._level(s + 1e-3)
            d._level(s * 3)
    assert len(d._levels) <= 100 and d._level(1.0)[0] is d._image


def test_template_bad_input(tmp_path):
    with pytest.raises(LearnError, match="무늬"):
        TemplateDetector(np.full((40, 40, 3), 90, np.uint8))
    stripe = np.zeros((40, 40), np.uint8)
    stripe[:, 20:] = 255
    with pytest.raises(LearnError, match="한 방향"):
        TemplateDetector(stripe)
    y, x = np.mgrid[0:60, 0:60] / 60.0
    with pytest.raises(LearnError, match="흐릿"):            # 그림자 같은 부드러운 명암
        TemplateDetector((90 + 60 * np.sin(2 * x) * np.cos(2 * y)).astype(np.uint8))
    with pytest.raises(LearnError, match="작"):
        TemplateDetector(icon()[:5, :5])
    with pytest.raises(LearnError, match="mask"):
        TemplateDetector(icon(), mask=np.zeros((64, 80), bool))
    with pytest.raises(ValueError, match="mask"):
        TemplateDetector(icon(), mask=np.ones((10, 10), bool))
    with pytest.raises(ImageError):
        TemplateDetector(None)
    for bad in (dict(scales=(2, 1)), dict(scales=(0, 1)), dict(angles=(10, 0)), dict(angles=(0, 400)), dict(threshold=0), dict(threshold=1.5), dict(scales=3)):
        with pytest.raises(ValueError, match=next(iter(bad))):
            TemplateDetector(icon(), **bad)


def test_template_reads_transparent_png(tmp_path):
    alpha = np.zeros((64, 80), np.uint8)
    cv2.circle(alpha, (28, 32), 24, 255, -1)
    path = tmp_path / "아이콘.png"
    png = cv2.imencode(".png", np.dstack([icon(), alpha]))[1].tobytes()
    exif = b"eXIf" + b"II*\0\x08\0\0\0\1\0\x12\1\3\0\1\0\0\0\6\0\0\0\0\0\0\0"      # 90도 돌려 보라는 표시
    turned = png[:33] + struct.pack(">I", len(exif) - 4) + exif + struct.pack(">I", zlib.crc32(exif)) + png[33:]
    scene = paste(background("dark", 3, (W, H)), icon(), (350, 200), alpha=alpha)
    for data in (png, turned):
        path.write_bytes(data)
        (d,) = TemplateDetector(path, scales=(0.9, 1.1)).detect(scene)
        assert d.score > 0.9 and d.size == pytest.approx((48, 48), abs=3)


@pytest.mark.parametrize("turned", [False, True])
def test_sliding_score_is_the_weighted_correlation(turned):
    rng = np.random.default_rng(4)
    image, h, w = rng.uniform(0, 255, (50, 61, 3)).astype(np.float32), 13, 18
    weight = np.ones((h, w), np.float32)
    if turned:
        weight[:4, :5] = weight[-3:, -6:] = 0
    template = image[20:20 + h, 30:30 + w] * 0.5 + rng.normal(0, 20, (h, w, 3)).astype(np.float32)
    mean = lambda v: (v * weight[..., None]).sum((0, 1)) / weight.sum()
    template = (template - mean(template)) * weight[..., None]
    slide = _Slide(image)
    score = slide.score(template, weight, slide.spread(weight))
    assert score.shape == (50 - h + 1, 61 - w + 1)
    for y, x in ((0, 0), (20, 30), (37, 43), (5, 40)):
        seen = image[y:y + h, x:x + w]
        seen = seen - mean(seen)
        expected = (seen * template).sum() / np.sqrt((seen ** 2 * weight[..., None]).sum() * (template ** 2).sum())
        assert score[y, x] == pytest.approx(expected, abs=1e-4)
