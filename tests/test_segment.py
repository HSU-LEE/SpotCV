"""사진 한 장에서 물건 오려 내기: 정답 마스크와 견줘요."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import scenes
from spotcv.errors import LearnError
from spotcv.recognize.base import View
from spotcv.recognize.segment import cut_out, cut_out_with_quality

PLAIN = {t.label: t for t in scenes.plain_things()}
PRINTED = {t.label: t for t in scenes.printed_things()}


def place(view, photo):
    """view가 사진의 어디인지. 줄지 않은 view만"""
    score = cv2.matchTemplate(photo, view.image, cv2.TM_SQDIFF)
    x, y = cv2.minMaxLoc(score)[2]
    h, w = view.mask.shape
    assert np.array_equal(photo[y:y + h, x:x + w], view.image)
    return x, y


def iou(view, photo, truth):
    x, y = place(view, photo)
    full = np.zeros(truth.shape, bool)
    h, w = view.mask.shape
    full[y:y + h, x:x + w] = view.mask
    return (full & truth).sum() / (full | truth).sum()


def tight(mask):
    m = mask.astype(np.uint8) * 255
    x, y, w, h = cv2.boundingRect(m)
    return m[y:y + h, x:x + w]


def table(seed=0, color=(205, 210, 214), shape=(480, 640)):
    rng = np.random.default_rng(seed)
    img = np.full((*shape, 3), color, float) * np.linspace(0.92, 1.05, shape[1])[None, :, None]
    return np.clip(cv2.GaussianBlur(img, (0, 0), 0.7) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def with_shape(photo, draw, color):
    """부드러운 둘레로 그린 그림과 정답 마스크"""
    cv2.setRNGSeed(1)
    a = np.zeros(photo.shape[:2], np.uint8)
    draw(a)
    k = cv2.GaussianBlur(a, (0, 0), 0.7).astype(np.float32)[..., None] / 255
    noise = cv2.randn(np.empty(photo.shape, np.float32), 0, 3)
    return np.clip(photo * (1 - k) + (np.float32(color) + noise) * k, 0, 255).astype(np.uint8), a > 127


def blob(photo, center=(320, 240), axes=(80, 50), color=(40, 60, 180)):
    return with_shape(photo, lambda a: cv2.ellipse(a, center, axes, 20, 0, 360, 255, -1), color)


# ---------------------------------------------------------------- 정확도
@pytest.mark.parametrize("label", ["노란 별", "빨간 머그", "황동 열쇠", "파란 쐐기"])
def test_box_on_a_plain_table(label):
    thing = PLAIN[label]
    photo, box, truth, _ = scenes.learning_photo(thing, 11, scenes.plain_kind_for(thing))
    before = photo.copy()
    view, quality, _ = cut_out_with_quality(photo, box=box)
    assert iou(view, photo, truth) > 0.96 and quality > 0.7
    assert np.array_equal(photo, before)


@pytest.mark.parametrize("label", ["상자1", "상자4"])
@pytest.mark.parametrize("kind", ["wood", "white"])
def test_box_around_printed_things_keeps_the_print(label, kind):
    photo, box, truth, _ = scenes.learning_photo(PRINTED[label], 12, kind)
    assert iou(cut_out(photo, box=box), photo, truth) > 0.96


@pytest.mark.parametrize("label", ["빨간 머그", "상자3"])
def test_empty_background_or_nothing_given(label):
    thing = {**PLAIN, **PRINTED}[label]
    photo, _, truth, empty = scenes.learning_photo(thing, 13, "wood")
    assert iou(cut_out(photo, background=empty), photo, truth) > 0.96
    assert iou(cut_out(photo), photo, truth) > 0.96


def test_shadow_is_not_part_of_a_gray_thing_on_white():
    photo, box, truth, empty = scenes.learning_photo(PLAIN["회색 렌치"], 5, "white")
    for how in (dict(box=box), dict(background=empty)):
        assert iou(cut_out(photo, **how), photo, truth) > 0.95


def test_hole_that_shows_the_table_stays_a_hole():
    ring = lambda a: (cv2.circle(a, (320, 240), 90, 255, -1), cv2.circle(a, (320, 240), 40, 0, -1))
    photo, truth = with_shape(table(), ring, (60, 140, 40))
    for how in (dict(box=(220, 140, 200, 200)), dict()):
        view = cut_out(photo, **how)
        assert iou(view, photo, truth) > 0.97
        x, y = place(view, photo)
        assert not view.mask[240 - y, 320 - x]


def test_print_like_the_table_is_not_eaten():
    """흰 책상 위의, 가장자리에 흰 무늬가 있는 책"""
    def draw(a):
        cv2.rectangle(a, (220, 120), (420, 360), 255, -1)
    photo, truth = with_shape(table(), draw, (150, 70, 40))
    photo[200:240, 222:330] = table()[200:240, 222:330]
    for box in [(208, 110, 226, 262), (219, 119, 203, 243)]:        # 넉넉한 상자와 딱 맞는 상자
        assert iou(cut_out(photo, box=box), photo, truth) > 0.97


def test_tight_box_filled_by_a_thing():
    photo, truth = with_shape(table(), lambda a: cv2.rectangle(a, (200, 150), (440, 330), 255, -1), (40, 170, 210))
    assert iou(cut_out(photo, box=(200, 150, 241, 181)), photo, truth) > 0.97


def test_background_picture_with_other_exposure_and_a_small_shift():
    thing = PLAIN["초록 ㄴ자"]
    photo, box, truth, empty = scenes.learning_photo(thing, 14, "wood")
    empty = np.clip(np.roll(empty, (2, -2), (0, 1)) * 0.85, 0, 255).astype(np.uint8)
    assert iou(cut_out(photo, background=empty), photo, truth) > 0.95
    assert iou(cut_out(photo, background=empty, box=box), photo, truth) > 0.95


def test_book_on_a_messy_desk():
    photo, box, truth, _ = scenes.learning_photo(PRINTED["상자8"], 0, "clutter")
    assert iou(cut_out(photo, box=box), photo, truth) > 0.95


# ---------------------------------------------------------------- 실제 사진에서 틀리던 것
def dim_room(photo, seed=0, noise=14):
    """어두운 실내에서 찍은 것 같은 굵은 색 잡음"""
    rng = np.random.default_rng(seed)
    return np.clip(photo + cv2.GaussianBlur(rng.normal(0, noise * 2, photo.shape), (0, 0), 0.8), 0, 255).astype(np.uint8)


def dark_desk(clutter=False):
    photo = table(color=(62, 58, 60))
    if clutter:         # 뒤의 노란 상자와 옆의 빨간 통
        cv2.rectangle(photo, (180, 60), (330, 210), (40, 190, 220), -1)
        cv2.rectangle(photo, (425, 170), (520, 400), (40, 40, 190), -1)
    return photo


def can(photo, center=(330, 240), r=70, tall=130):
    """뚜껑은 은색, 몸통의 한가운데는 책상과 같은 색이고 그 위아래로 파란 띠와 글자가 있는 통조림"""
    (cx, cy), out, truth = center, photo.copy(), np.zeros(photo.shape[:2], np.uint8)
    top, bottom = cy - tall // 2, cy + tall // 2
    for img, color in ((out, (150, 70, 30)), (truth, 255)):
        cv2.rectangle(img, (cx - r, top), (cx + r, bottom), color, -1)
        cv2.ellipse(img, (cx, bottom), (r, r // 3), 0, 0, 360, color, -1)
        cv2.ellipse(img, (cx, top), (r, r // 3), 0, 0, 360, color if img is truth else (185, 185, 180), -1)
    cv2.rectangle(out, (cx - r // 2, cy - 10), (cx + r // 2, cy + 45), (62, 58, 60), -1)
    cv2.putText(out, "CAN", (cx - 40, cy + 35), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (235, 235, 235), 3)
    return cv2.GaussianBlur(out, (0, 0), 0.8), truth > 0


def around(truth, loose=0.04):
    x, y, w, h = cv2.boundingRect(truth.astype(np.uint8))
    return x - loose * w, y - loose * h, (1 + 2 * loose) * w, (1 + 2 * loose) * h


@pytest.mark.parametrize("clutter", [False, True])
def test_inside_of_a_can_is_not_eaten_in_a_noisy_photo(clutter):
    photo, truth = can(dark_desk(clutter))
    photo = dim_room(photo)
    view = cut_out(photo, box=around(truth))
    x, y = place(view, photo)
    part = truth[y:y + view.mask.shape[0], x:x + view.mask.shape[1]]
    assert (view.mask & part).sum() > 0.94 * truth.sum()
    assert iou(view, photo, truth) > 0.88
    assert cv2.connectedComponents(1 - np.pad(view.mask, 1).astype(np.uint8), connectivity=4)[0] == 2          # 구멍이 없어요.


def slanted_pen(photo):
    """반은 희고 반은 검은, 비스듬히 놓인 펜"""
    out, truth = photo.copy(), np.zeros(photo.shape[:2], np.uint8)
    cv2.line(truth, (230, 330), (410, 168), 255, 30)
    cv2.line(out, (330, 240), (410, 168), (30, 26, 28), 30)
    cv2.line(out, (230, 330), (330, 240), (235, 235, 235), 30)
    return cv2.GaussianBlur(out, (0, 0), 0.8), truth > 0


@pytest.mark.parametrize("cell", [24, 30, 36])
def test_pen_across_a_checkered_floor_is_cut_as_a_bar(cell):
    """펜과 색이 비슷한 바둑무늬와 옆의 빨간 통. 색으로 고르면 바닥까지 담아서, 네 변에 닿는 곧은 막대로 찾아요."""
    photo = table(color=(150, 190, 215))
    y, x = np.mgrid[:480, :640]
    dark = (x // cell + y // cell) % 2 > 0
    photo[dark] = (photo[dark] * np.array([0.35, 0.4, 0.45])).astype(np.uint8)
    cv2.rectangle(photo, (340, 235), (460, 400), (40, 40, 190), -1)
    photo, truth = slanted_pen(photo)
    photo = dim_room(photo, noise=6)
    assert iou(cut_out(photo, box=around(truth)), photo, truth) > 0.8


def test_thing_on_a_rough_carpet_does_not_fall_back_to_the_box():
    """배경 어디에나 가장자리가 있어도, 둘레가 우연보다 훨씬 뚜렷하면 물건을 가려낸 거예요."""
    weave = cv2.GaussianBlur(np.random.default_rng(3).normal(0, 1, (480, 640, 3)).astype(np.float32), (0, 0), 2)
    carpet = np.clip(np.float32([90, 110, 120]) + weave / weave.std() * 17, 0, 255).astype(np.uint8)
    photo, truth = blob(carpet, axes=(90, 60), color=(190, 40, 10))
    view, quality, _ = cut_out_with_quality(photo, box=around(truth))
    assert quality >= 0.5 and iou(view, photo, truth) > 0.9


def test_long_thin_box_does_not_crash():
    assert cut_out(table(), box=(20, 200, 600, 4)).mask.any()


# ---------------------------------------------------------------- 준 둘레
def test_polygon_and_mask_are_taken_as_given():
    photo, truth = blob(table())
    view, quality, _ = cut_out_with_quality(photo, mask=truth)
    assert isinstance(view, View) and quality == 1 and iou(view, photo, truth) == 1
    assert iou(cut_out(photo, mask=truth.astype(np.uint8) * 255), photo, truth) == 1
    contour = max(cv2.findContours(truth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2], key=len)
    assert iou(cut_out(photo, polygon=contour[:, 0].tolist()), photo, truth) > 0.99
    # 물건 둘레에 10% 남짓의 배경이 남아요.
    ys, xs = np.nonzero(view.mask)
    margin = round(0.1 * (np.ptp(xs) + 1))
    assert abs(xs.min() - margin) <= 1 and abs(view.mask.shape[1] - 1 - xs.max() - margin) <= 1


@pytest.mark.parametrize("wrong", [
    dict(mask=np.zeros((480, 640), bool)), dict(mask=np.ones((100, 100), bool)), dict(mask=np.eye(480, 640) * 0),
    dict(polygon=[(1, 1), (50, 50)]), dict(polygon=[(900, 900), (990, 900), (990, 990)]), dict(polygon=[(1, 2, 3)] * 4), dict(polygon="abc"),
    dict(polygon=[(10, 10), (20, 10), (20, 20)]), dict(polygon=[(float("nan"), 0), (90, 0), (90, 90)]),
    dict(box=(100, 100, -50, 60)), dict(box=(100, 100, 60, 0)), dict(box=(700, 10, 90, 90)), dict(box=(-99, 10, 90, 90)),
    dict(box=(10, 10, 12, 12)), dict(box=(1, 2, 3)), dict(box=(0, 0, float("inf"), 5)), dict(box="abcd"),
    dict(box=(0, 0, 90, 90), polygon=[(0, 0), (90, 0), (90, 90)]), dict(background=np.zeros((50, 50, 3), np.uint8))])
def test_wrong_input_says_why(wrong):
    with pytest.raises(LearnError) as e:
        cut_out(table(), **wrong)
    assert len(str(e.value)) > 10


# ---------------------------------------------------------------- 가를 수 없을 때
def test_nothing_or_two_things_or_a_messy_picture_is_an_error():
    empty = table()
    with pytest.raises(LearnError, match="보이지 않아요"):
        cut_out(empty)
    with pytest.raises(LearnError, match="거의 같아요"):
        cut_out(table(1), background=empty)
    two, _ = blob(blob(empty, (160, 240))[0], (480, 240))
    for how in (dict(), dict(background=empty)):
        with pytest.raises(LearnError, match="둘 이상"):
            cut_out(two, **how)
    assert cut_out(two, background=empty, box=(60, 160, 200, 160)).mask.any()
    with pytest.raises(LearnError, match="배경 사진과 다른 것이 없어요"):
        cut_out(two, background=empty, box=(280, 160, 60, 160))
    for seed in range(3):
        with pytest.raises(LearnError, match="box="):
            cut_out(scenes.empty_scene("clutter", seed))


def test_cloth_and_a_thing_of_nearly_its_color():
    rng = np.random.default_rng(0)
    weave = cv2.GaussianBlur(rng.normal(0, 1, (480, 640)).astype(np.float32), (0, 0), 2)
    cloth = np.clip(np.float32([110, 130, 120]) + weave[..., None] / weave.std() * 12 + rng.normal(0, 3, (480, 640, 3)), 0, 255).astype(np.uint8)
    photo, truth = blob(cloth, color=(40, 50, 190))
    assert iou(cut_out(photo), photo, truth) > 0.96
    photo, truth = blob(cloth, color=(150, 150, 150))
    assert iou(cut_out(photo, box=(230, 175, 180, 130)), photo, truth) > 0.93


def test_hopeless_box_falls_back_to_the_box():
    photo = table()
    view, quality, note = cut_out_with_quality(photo, box=(200, 150, 160, 120))
    assert quality < 0.5 and "상자를 통째로" in note
    assert view.mask.sum() == 160 * 120
    noise = np.random.default_rng(0).integers(0, 256, (480, 640, 3), np.uint8)
    assert cut_out_with_quality(noise, box=(200, 150, 160, 120))[1] < 0.5
    flat = np.full((480, 640, 3), 90, np.uint8)
    assert cut_out_with_quality(flat, box=(200, 150, 160, 120))[1] < 0.5
    assert cut_out_with_quality(photo, box=(0, 0, 640, 480))[1] < 0.5


# ---------------------------------------------------------------- 자리와 크기
def test_box_partly_outside_and_thing_at_the_edge():
    photo, truth = blob(table(), (30, 240))
    assert iou(cut_out(photo, box=(-60, 160, 200, 160)), photo, truth) > 0.96


def test_big_photo_gives_a_small_exact_view():
    photo, truth = blob(cv2.resize(table(shape=(300, 400)), (4000, 3000)), (2000, 1500), (900, 500))
    for how in (dict(), dict(box=(1050, 850, 1900, 1300))):
        view = cut_out(photo, **how)
        assert max(view.mask.shape) == 640
        a, b = (cv2.resize(tight(m), (800, 500), interpolation=cv2.INTER_AREA) > 127 for m in (view.mask, truth))
        assert (a & b).sum() / (a | b).sum() > 0.98


def test_small_thing_and_other_picture_types():
    photo, truth = blob(table(), axes=(22, 14))
    box = (290, 215, 60, 50)
    assert iou(cut_out(photo, box=box), photo, truth) > 0.9
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    assert iou(cut_out(gray, box=box), cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), truth) > 0.9


@pytest.mark.parametrize("shape", [(1, 1), (3, 40), (24, 24), (30, 200)])
def test_tiny_photos_never_crash(shape):
    noise = np.random.default_rng(0).integers(0, 256, (*shape, 3), np.uint8)
    for photo in (noise, np.zeros_like(noise)):
        for how in (dict(), dict(box=(0, 0, *shape[::-1])), dict(background=noise)):
            try:
                assert cut_out(photo, **how).mask.any()
            except LearnError:
                pass


def test_same_input_same_result():
    photo, box, _, _ = scenes.learning_photo(PLAIN["파란 머그"], 3, "clutter")
    a, b = cut_out(photo, box=box), cut_out(photo, box=box)
    assert np.array_equal(a.mask, b.mask) and np.array_equal(a.image, b.image)


# ---------------------------------------------------------------- 가늘거나 흩어진 것
def test_thin_strips_do_not_crash():
    """가는 띠에서는 밀린 만큼도, 색 무리도, 둘레 밖의 가장자리도 잴 것이 없어요."""
    noise = np.random.default_rng(1).integers(0, 256, (9000, 4, 3), np.uint8)
    for photo in (noise, noise.transpose(1, 0, 2)):
        h, w = photo.shape[:2]
        for how in (dict(background=photo // 2 + 60), dict(box=(w * 0.1, h * 0.1, w * 0.8, h * 0.8)), dict(box=(1.2, h * 0.2, 1.8, h * 0.8))):
            try:
                assert cut_out(photo, **how).mask.any()
            except LearnError:
                pass


def test_scattered_dots_are_not_a_thing():
    """예전에는 줄이다가 마스크가 비어서, 나중에 엉뚱한 곳에서 멈췄어요."""
    mask = np.zeros((1200, 1600), bool)
    mask[100::300, 100::300] = True
    with pytest.raises(LearnError, match="흩어져"):
        cut_out(table(shape=(1200, 1600)), mask=mask)
