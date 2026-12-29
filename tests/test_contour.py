"""윤곽 엔진. 정답을 아는 그림을 그려서, 찾아야 할 것은 찾고 없는 것은 말하지 않는지 봐요."""
import cv2
import numpy as np
import pytest

from spotcv.recognize import contour
from spotcv.recognize.base import View
from spotcv.recognize.contour import ContourEngine
from spotcv.recognize.contour_fit import Loose, _light
from spotcv.recognize.contour_model import gain_and_cast
from spotcv.recognize.contour_shape import MODEL_PIECES, SCENE_PIECES, piece_poses, shapes, whole_poses

RED, BLUE, GREEN = (45, 40, 195), (190, 90, 30), (70, 160, 50)
ARROW = np.array([(-60, -14), (10, -14), (10, -42), (70, 0), (10, 42), (10, 14), (-60, 14)], float)
HOOK = np.array([(-50, -60), (-18, -60), (-18, 28), (50, 28), (50, 60), (-50, 60)], float)


def paint(image, points, color):
    cv2.fillPoly(image, [np.rint(np.asarray(points) * 16).astype(np.int32)], color, cv2.LINE_AA, 4)


def scene(background=(205, 208, 210), size=(480, 640)):
    return np.full((*size, 3), background, np.uint8)


def camera(image, seed=0, gain=1.0):
    noise = np.random.default_rng(seed).normal(0, 3, image.shape)
    return np.clip(cv2.GaussianBlur(image, (0, 0), 0.8) * gain + noise, 0, 255).astype(np.uint8)


def view(points, color):
    at = points + 100
    image, mask = scene(size=(200, 200)), np.zeros((200, 200), np.uint8)
    paint(image, at, color)
    paint(mask, at, 255)
    return View(camera(image, 9), mask > 127)


def move(points, x, y, angle=0.0, scale=1.0, squeeze=1.0):
    a = np.radians(angle)
    return scale * np.asarray(points) * [1, squeeze] @ [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]] + [x, y]


@pytest.fixture(scope="module")
def engine():
    e = ContourEngine()
    e.fit({"빨간 화살표": [view(ARROW, RED)], "파란 화살표": [view(ARROW, BLUE)], "빨간 갈고리": [view(HOOK, RED)]})
    return e


def sure(engine, image):
    """점수 0.5 이상인 것 중 자리마다 가장 좋은 하나"""
    kept = []
    for c in engine.find(image):
        at = cv2.perspectiveTransform(np.float64([[[100, 100]]]), c.matrix)[0, 0]
        if c.score >= 0.5 and all(np.hypot(*(at - q)) > 40 for _, q in kept):
            kept.append((c, at))
    return kept


def test_finds_moved_turned_and_scaled_thing_precisely(engine):
    image = scene()
    where = move(ARROW, 330, 250, 70, 1.5)
    paint(image, where, RED)
    (c, _), = sure(engine, camera(image))
    assert (c.label, c.view, c.source) == ("빨간 화살표", 0, "contour")
    got = cv2.perspectiveTransform((ARROW + 100)[None], c.matrix)[0]
    assert np.abs(got - where).max() < 3
    assert all(isinstance(v, float) for v in c.scores.values())


def test_same_shape_other_color_and_same_color_other_shape(engine):
    image = scene()
    paint(image, move(ARROW, 130, 130, 200), BLUE)
    paint(image, move(HOOK, 460, 150, 30), RED)
    paint(image, move(ARROW, 300, 360, -20), RED)
    found = {c.label: at for c, at in sure(engine, camera(image))}
    assert set(found) == {"파란 화살표", "빨간 갈고리", "빨간 화살표"}
    assert np.hypot(*(found["빨간 갈고리"] - (460, 150))) < 5


def test_two_of_the_same_thing(engine):
    image = scene()
    paint(image, move(HOOK, 150, 150, 10), RED)
    paint(image, move(HOOK, 450, 320, 190, 1.3), RED)
    assert [c.label for c, _ in sure(engine, camera(image))] == ["빨간 갈고리"] * 2


def test_many_of_the_same_thing(engine):
    """뚜렷한 하나의 비슷한 자세들이 다른 것의 몫까지 차지하면 안 돼요."""
    image = scene(size=(960, 1280))
    spots = [(160 + 320 * i, 160 + 320 * j) for i in range(4) for j in range(3)]
    for i, (x, y) in enumerate(spots):
        paint(image, move(ARROW, x, y, 37 * i, 1.7), RED)
    found = sorted((round(x / 320 - 0.5), round(y / 320 - 0.5)) for c, (x, y) in sure(engine, camera(image)) if c.label == "빨간 화살표")
    assert found == sorted((i, j) for i in range(4) for j in range(3))


@pytest.mark.parametrize("known, shown", [((70, 25, 20), (245, 245, 245)), ((25, 25, 25), (150, 150, 150))])
def test_light_does_not_turn_dark_things_white(known, shown):
    e = ContourEngine()
    e.fit({"갈고리": [view(HOOK, known)]})
    for color, count in ((known, 1), (shown, 0)):
        image = scene((110, 130, 120))
        paint(image, move(HOOK, 300, 240, 20, 1.6), color)
        assert len(sure(e, camera(image))) == count


def test_static_is_not_a_grey_thing():
    """잡음뿐인 그림에서는 어느 자리에나 가장자리 같은 것이 있고, 평균 색은 회색이에요."""
    e = ContourEngine()
    e.fit({"회색 갈고리": [view(HOOK, (128, 128, 128))]})
    for seed in range(3):
        noise = np.random.default_rng(seed).normal(128, 60, (480, 640, 3))
        assert sure(e, np.clip(noise, 0, 255).astype(np.uint8)) == []


def test_faint_photo_is_not_taken_for_a_blank_thing():
    """대비가 약해도 무늬가 있는 사진은 민무늬가 아니에요. 아니면 아무 회색 네모나 그 물건이 돼요."""
    rng = np.random.default_rng(1)
    picture = cv2.resize(rng.integers(0, 255, (9, 9, 3), np.uint8), (240, 240), interpolation=cv2.INTER_NEAREST)
    faint = np.clip((picture.astype(np.float32) - 128) * 0.25 + 128, 0, 255).astype(np.uint8)
    e = ContourEngine()
    e.fit({"그림": [View(faint, np.ones((240, 240), bool))]})
    image = scene((50, 50, 50))
    image[150:330, 230:410] = 140
    assert e._models[0].lined and sure(e, camera(image)) == []


@pytest.mark.parametrize("gain", [0.5, 1.4])
def test_light_changes(engine, gain):
    image = scene((120, 125, 130))
    paint(image, move(HOOK, 300, 240, 120, 1.2), RED)
    assert [c.label for c, _ in sure(engine, camera(image, gain=gain))] == ["빨간 갈고리"]


def test_seen_at_a_slant(engine):
    image = scene()
    paint(image, move(ARROW, 300, 240, 40, 1.5, squeeze=0.65), RED)
    assert [c.label for c, _ in sure(engine, camera(image))] == ["빨간 화살표"]


def test_partly_hidden(engine):
    image = scene()
    where = move(ARROW, 300, 240, 0, 1.6)
    paint(image, where, RED)
    image[100:400, 150:262] = (90, 120, 60)         # 화살표의 뒤쪽 1/3을 가려요.
    (c, _), = sure(engine, camera(image))
    assert c.label == "빨간 화살표"
    assert np.abs(cv2.perspectiveTransform((ARROW + 100)[None], c.matrix)[0] - where).max() < 12


def test_light_is_not_guessed_from_what_hides_the_thing(engine):
    """절반 넘게 가려지면 안쪽에 보이는 색은 대부분 가린 물건의 색이에요. 그것을 조명이라고 여기면 안 돼요."""
    image = scene()
    paint(image, move(ARROW, 300, 240, 0, 1.6), RED)
    image[100:400, 150:345] = (90, 120, 60)
    place = np.array([[1.6, 0, 140], [0, 1.6, 80], [0, 0, 1]]) @ np.linalg.inv(engine._models[0].norm)
    tint, share = _light(engine._bank, np.zeros(1, int), place[None], camera(image))
    assert np.abs(tint - 1).max() < 0.1 and 0.2 < share[0] < 0.4


def test_says_nothing_when_there_is_nothing(engine):
    rng = np.random.default_rng(3)
    for _ in range(4):
        image = scene(rng.integers(60, 200, 3).tolist())
        for _ in range(12):         # 빨강과 파랑이 섞인 원, 네모, 세모
            x, y, r = rng.integers(40, 600), rng.integers(40, 440), rng.integers(20, 60)
            color = [RED, BLUE, GREEN][rng.integers(3)]
            sides = int(rng.choice([3, 4, 40]))
            t = np.arange(sides) * 2 * np.pi / sides + rng.uniform(0, 6)
            paint(image, np.stack([x + r * np.cos(t), y + r * np.sin(t)], 1), color)
        assert sure(engine, camera(image)) == []


def test_plain_card_needs_almost_all_of_its_outline():
    """네모는 어디에나 있어서, 반만 보이거나 다른 비율이면 말하지 않아요."""
    card = np.array([(-60, -38), (60, -38), (60, 38), (-60, 38)], float)
    e = ContourEngine()
    e.fit({"초록 카드": [view(card, GREEN)]})
    image = scene()
    paint(image, move(card, 300, 240, 25, 1.4), GREEN)
    assert [c.label for c, _ in sure(e, camera(image))] == ["초록 카드"]
    image[:, 290:] = (60, 90, 200)
    assert sure(e, camera(image)) == []
    image = scene()
    paint(image, move(card, 300, 240, 25, 1.4, squeeze=0.4), GREEN)
    assert sure(e, camera(image)) == []


def test_many_colored_thing_by_its_outline_on_a_calm_background():
    rng = np.random.default_rng(5)
    dots = [(rng.uniform(-40, 40), rng.uniform(-45, 45), rng.integers(0, 255, 3).tolist()) for _ in range(25)]

    def draw(image, x, y, angle, scale):
        patch = np.zeros_like(image)
        patch[:] = BLUE
        for dx, dy, color in dots:
            at = move([(dx, dy)], x, y, angle, scale)[0]
            cv2.circle(patch, (round(at[0]), round(at[1])), round(9 * scale), color, -1, cv2.LINE_AA)
        inside = np.zeros(image.shape[:2], np.uint8)
        paint(inside, move(HOOK, x, y, angle, scale), 255)
        image[inside > 127] = patch[inside > 127]
        return inside > 127

    image = scene(size=(200, 200))
    mask = draw(image, 100, 100, 0, 1)
    e = ContourEngine()
    e.fit({"얼룩 갈고리": [View(camera(image), mask)]})
    image = scene()
    draw(image, 320, 230, 65, 1.5)
    (c, at), = sure(e, camera(image))
    assert np.hypot(*(at - (320, 230))) < 4


def shaded(image, x, y, angle, scale):
    """둥글게 그늘지고 검은 띠를 두른 갈고리. 색이 고른 조각으로는 나뉘지 않아요. 물건이 있는 자리(마스크)를 돌려줘요."""
    big = move([(-70, -70), (70, -70), (70, 70), (-70, 70)], x, y, angle, scale).astype(np.float32)
    light = np.repeat(np.linspace(0.35, 1.25, 140, dtype=np.float32)[None], 140, 0)
    light[80:90] = 0.1
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [139, 0], [139, 139], [0, 139]]), big)
    light = cv2.warpPerspective(light, M, image.shape[1::-1])
    inside = np.zeros(image.shape[:2], np.uint8)
    paint(inside, move(HOOK, x, y, angle, scale), 255)
    lit = np.clip(np.float32((60, 90, 200)) * light[..., None], 0, 255).astype(np.uint8)
    image[inside > 127] = lit[inside > 127]
    return inside > 127


def test_shaded_solid_is_found_but_not_its_look_alikes():
    """입체의 겉은 색이 고르지 않아요. 물건에 있는 색 전부로 찾아야 해요."""
    image = scene(size=(200, 200))
    mask = shaded(image, 100, 100, 0, 1)
    e = ContourEngine()
    e.fit({"그늘진 갈고리": [View(camera(image), mask)]})
    image = scene()
    shaded(image, 330, 240, 40, 1.6)
    (c, at), = sure(e, camera(image))
    assert np.hypot(*(at - (330, 240))) < 6
    image[:, 380:] = (90, 120, 60)          # 오른쪽 1/3을 가려요.
    (c, at), = sure(e, camera(image))
    assert np.hypot(*(at - (330, 240))) < 12
    image = scene()
    paint(image, move(ARROW, 200, 240, 40, 1.6), (50, 75, 170))
    cv2.circle(image, (460, 240), 80, (50, 75, 170), -1, cv2.LINE_AA)
    assert sure(e, camera(image)) == []


def test_many_photos_of_one_thing_still_give_one_answer_per_place():
    views = []
    for i, angle in enumerate((0, 8, 90, 200)):
        image, mask = scene(size=(200, 200)), np.zeros((200, 200), np.uint8)
        paint(image, move(HOOK, 100, 100, angle), RED)
        paint(mask, move(HOOK, 100, 100, angle), 255)
        views.append(View(camera(image, i), mask > 127))
    e = ContourEngine()
    e.fit({"빨간 갈고리": views})
    image = scene()
    paint(image, move(HOOK, 170, 160, 30), RED)
    paint(image, move(HOOK, 460, 300, 120, 1.4), RED)
    assert len([c for c in e.find(camera(image)) if c.score >= 0.5]) == 2


def test_work_does_not_grow_with_the_number_of_photos(monkeypatch):
    """자세 다듬기가 가장 비싼 일이라, 등록을 아무리 늘려도 그림 하나에서 다듬는 수는 정해져 있어요."""
    count = []
    refine = contour.refine
    monkeypatch.setattr(contour, "refine", lambda bank, who, H, *rest: count.append(len(H)) or refine(bank, who, H, *rest))
    image = scene()
    paint(image, move(HOOK, 170, 160, 30), RED)
    paint(image, move(ARROW, 460, 300, 120, 1.4), RED)
    paint(image, move(HOOK, 200, 370, 200, 1.1), RED)
    e = ContourEngine()
    e.fit({f"{name} {i}": [view(points, (45, 40, 160 + 5 * i))] for i in range(20) for name, points in (("화살표", ARROW), ("갈고리", HOOK))})
    e.find(camera(image))
    assert 0 < max(count) <= contour.STRICT_BUDGET


def test_odd_pictures_do_not_crash(engine):
    for shape in ((1, 1), (5, 400), (20, 20), (300, 40)):
        assert sure(engine, np.full((*shape, 3), 128, np.uint8)) == []
    assert ContourEngine().find(scene()) == []


def test_guesses_that_all_turn_out_impossible_are_dropped(engine):
    """다듬고 보니 물건이라기엔 너무 작은 자세만 남을 수 있어요."""
    image = camera(scene())
    tiny = np.zeros(1, int), np.array([[[4.0, 0, 300], [0, 4.0, 200], [0, 0, 1]]])
    assert engine._confirm(tiny, tiny, image, Loose(image)) == []


def test_same_answer_twice_and_input_untouched(engine):
    image = scene()
    paint(image, move(ARROW, 330, 250, 70), RED)
    image = camera(image)
    before = image.copy()
    a, b = engine.find(image), engine.find(image)
    assert np.array_equal(image, before)
    assert [(c.label, c.score) for c in a] == [(c.label, c.score) for c in b]


def test_large_picture_gives_original_pixels(engine):
    image = scene(size=(1500, 2000))
    where = move(ARROW, 1300, 700, 15, 4)
    paint(image, where, RED)
    (c, _), = sure(engine, camera(image))
    assert np.abs(cv2.perspectiveTransform((ARROW + 100)[None], c.matrix)[0] - where).max() < 8


def test_gain_tells_light_from_paint():
    red = np.array(RED, np.float32)
    gain, cast = gain_and_cast(red * 0.5, red)
    assert abs(gain - 0.5) < 0.08 and cast < 0.15
    assert gain_and_cast(np.array(BLUE, np.float32), red)[1] > 0.5


def test_outline_poses_recover_the_transform():
    dense = lambda p: np.concatenate([np.linspace(a, b, 30, endpoint=False) for a, b in zip(p, np.roll(p, -1, 0))])
    slanted = move(ARROW, 200, 150, 50, 1.4, 0.7)
    where = move(ARROW, 200, 150, 50, 1.4)
    half = np.array([where[1] * 0.6 + where[0] * 0.4, *where[1:6], where[5] * 0.6 + where[6] * 0.4])       # 머리만 남은 화살표
    known, _ = shapes([dense(HOOK / 40), dense(ARROW / 40)], *MODEL_PIECES)
    seen, kept = shapes([dense(slanted), np.zeros((30, 2)), dense(half)], *SCENE_PIECES)
    assert kept.tolist() == [0, 2]          # 넓이가 없는 둘레는 빠져요.
    miss = lambda H, truth: min(np.abs(cv2.perspectiveTransform(ARROW[None] / 40, h)[0] - truth).max() for h in H)
    pairs = np.array([[0, 0], [1, 0], [1, 1]])
    H, which = whole_poses(known, seen, pairs, 0.955)
    assert miss(H[which == 1], slanted) < 1.5
    H, which = piece_poses(known, seen, pairs)
    assert miss(H[which == 2], where) < 8
