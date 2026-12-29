import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "benchmarks")]
import scenes
from robustness import area_overlap
from spotcv.recognize.base import View
from spotcv.recognize.texture import TextureEngine, _score, _shares

THINGS = scenes.printed_things(seed=300, n=4)


def view_of(thing, seed=0):
    img, (x, y, w, h), mask, _ = scenes.learning_photo(thing, seed, scenes.plain_kind_for(thing))
    s = np.s_[int(y) - 20:int(y + h) + 20, int(x) - 20:int(x + w) + 20]
    return View(img[s].copy(), mask[s].copy())


VIEWS = {t.label: [view_of(t, i)] for i, t in enumerate(THINGS)}


@pytest.fixture(scope="module")
def engine():
    e = TextureEngine()
    e.fit(VIEWS)
    return e


def scene(*placed, bg="wood", seed=1, **cam):
    """placed: (물건, placement()에 줄 값) → (그림, [(이름, 둘레)])"""
    img, truth = scenes.background(bg, seed), []
    for thing, where in placed:
        M = scenes.placement(thing, **where)
        img = scenes.put(img, thing, M)
        truth.append((thing.label, scenes.outline(thing, M)))
    return scenes.camera(img, seed, **cam), truth


def check(found, truth, overlap=0.8, views=VIEWS):
    """정답마다 하나씩, 그 밖에는 0.5점을 넘는 것이 없어야 해요."""
    good = []
    for c in sorted((c for c in found if c.score >= 0.5), key=lambda c: -c.score):      # 같은 자리에서는 Recognizer처럼 가장 높은 것만 봐요.
        p = c.polygon(views[c.label][c.view])
        if all(area_overlap(p, g.polygon(views[g.label][g.view])) < 0.3 for g in good):
            good.append(c)
    left = list(truth)
    for c in good:
        p = c.polygon(views[c.label][c.view])
        i = next((i for i, (label, q) in enumerate(left) if label == c.label and area_overlap(p, q) > overlap), None)
        assert i is not None, f"정답에 없는 {c.label} {c.score:.2f} {c.scores}"
        left.pop(i)
    assert not left, f"놓침 {[l for l, _ in left]} / {[(c.label, c.score, c.scores) for c in found]}"


@pytest.mark.parametrize("where, cam", [
    (dict(center=(400, 350), angle=130), {}),
    (dict(center=(300, 300), scale=0.5, angle=250), {}),
    (dict(center=(480, 360), scale=2.0, angle=20), {}),
    (dict(center=(500, 350), tilt=50, tilt_dir=70, angle=80), {}),
    (dict(center=(500, 350), angle=300), dict(gain=0.45)),
    (dict(center=(500, 350), angle=45), dict(blur=2.0)),
    (dict(center=(500, 350), angle=200), dict(cast=(0.8, 1.0, 1.15), noise=10, jpeg=40)),
], ids=["회전", "절반 크기", "2배", "50도 기울임", "어두움", "흐림", "색조와 잡음"])
def test_finds_under_changes(engine, where, cam):
    img, truth = scene((THINGS[0], where), **cam)
    before = img.copy()
    check(engine.find(img), truth)
    assert np.array_equal(img, before)


@pytest.mark.parametrize("side", ["왼쪽", "아래"])
def test_finds_half_hidden(engine, side):
    img, truth = scene((THINGS[1], dict(center=(400, 350))))
    if side == "왼쪽":
        img[:, :400] = (90, 120, 60)
    else:
        img[350:] = (90, 120, 60)
    check(engine.find(img), truth, 0.7)


def test_finds_every_instance_and_neighbours(engine):
    a, b = THINGS[2], THINGS[3]
    img, truth = scene((a, dict(center=(150, 180), angle=20)), (a, dict(center=(420, 200), angle=200, scale=0.8)), (a, dict(center=(700, 520), angle=100)),
                       (b, dict(center=(760, 180))), (b, dict(center=(250, 540), angle=70)), bg="dark")
    check(engine.find(img), truth)


@pytest.mark.parametrize("bg", ["clutter", "blobs", "wood"])
def test_nothing_in_empty_scenes(engine, bg):
    check(engine.find(scenes.empty_scene(bg, 11)), [])


def test_unregistered_print_is_not_mistaken(engine):
    """scenes의 물건들은 서로 같은 낱말 줄을 나눠 써서, 여기서는 글자를 다른 말로 바꿔요."""
    others = scenes.printed_things(seed=900, n=3)
    for t, words in zip(others, (("QUARTZ", "walnut 52", "ginger x"), ("HAZEL", "copper 8", "violet yz"), ("FJORD", "sphinx 71", "waltz kq"))):
        t.image[10:195] = (200, 190, 180)
        for i, word in enumerate(words):
            cv2.putText(t.image, word, (8, 50 + 50 * i), cv2.FONT_HERSHEY_DUPLEX, 0.9 - 0.15 * i, (90, 30, 20), 2, cv2.LINE_AA)
    img, _ = scene(*((t, dict(center=(200 + 270 * i, 350), angle=40 * i)) for i, t in enumerate(others)))
    check(engine.find(img), [])


def test_mirrored_print_is_not_mistaken(engine):
    img, _ = scene((THINGS[0], dict(center=(400, 350))))
    check(engine.find(img[:, ::-1].copy()), [])


def test_plain_things_give_no_candidates():
    e = TextureEngine()
    things = scenes.plain_things()[:4]
    e.fit({t.label: [view_of(t)] for t in things})
    img, _ = scene(*((t, dict(center=(200 + 280 * i, 350), angle=30)) for i, t in enumerate(things[:3])))
    assert [c for c in e.find(img) if c.score >= 0.5] == []
    assert [c for c in e.find(scenes.empty_scene("clutter", 3)) if c.score >= 0.5] == []


def test_lookalikes_are_ranked_by_what_differs():
    """글자 한 덩이와 색 한 곳만 다른 두 제품. 맞는 쪽의 점수가 높아야 해요."""
    a = THINGS[0]
    other = a.image.copy()
    other[60:110] = (30, 60, 200)
    cv2.putText(other, "SALT", (20, 98), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    b = scenes.Thing("닮은것", other, a.alpha)
    e = TextureEngine()
    e.fit({a.label: [view_of(a)], b.label: [view_of(b)]})
    for t in (a, b):
        img, _ = scene((t, dict(center=(400, 350), angle=70)))
        best = max(e.find(img), key=lambda c: c.score)
        assert best.label == t.label and best.score >= 0.5


def test_repeated_pattern_is_found_in_place():
    tile = np.full((40, 40, 3), (200, 210, 60), np.uint8)
    cv2.putText(tile, "ab", (4, 28), cv2.FONT_HERSHEY_DUPLEX, 0.8, (30, 20, 90), 2, cv2.LINE_AA)
    image = np.tile(tile, (5, 4, 1))
    cv2.circle(image, (45, 60), 22, (20, 20, 220), -1, cv2.LINE_AA)
    t = scenes.Thing("벽지", image, np.full(image.shape[:2], 255, np.uint8))
    VIEWS[t.label] = [view_of(t)]
    e = TextureEngine()
    e.fit({t.label: VIEWS[t.label]})
    img, truth = scene((t, dict(center=(400, 350), angle=35)))
    check(e.find(img), truth, 0.7)


def test_several_views_of_one_thing_do_not_cancel_out():
    t = THINGS[0]
    e = TextureEngine()
    e.fit({t.label: [view_of(t, 1), view_of(t, 2), view_of(t, 3)]})
    img, truth = scene((t, dict(center=(400, 350), angle=70)))
    best = max(e.find(img), key=lambda c: c.score)
    assert best.score >= 0.5 and best.label == t.label and best.source == "texture"
    assert all(isinstance(v, float) for v in best.scores.values())


def test_big_picture_gives_original_coordinates(engine):
    img, truth = scene((THINGS[0], dict(center=(480, 360), scale=1.2, angle=30)))
    big = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    check(engine.find(big), [(l, (p + 0.5) * 3 - 0.5) for l, p in truth], 0.9)


def test_same_answer_every_time(engine):
    img, _ = scenes.test_scene(THINGS, "모두 조금씩", 4)
    a, b = engine.find(img), engine.find(img)
    assert [c.score for c in a] == [c.score for c in b] and all(np.array_equal(x.matrix, y.matrix) for x, y in zip(a, b))


@pytest.mark.parametrize("shape", [(1, 1), (3, 500), (40, 40), (720, 960)])
def test_odd_and_blank_pictures(engine, shape):
    assert engine.find(np.full((*shape, 3), 128, np.uint8)) == []


def test_odd_views_and_empty_engine():
    e = TextureEngine()
    assert e.find(scenes.empty_scene("clutter", 1)) == []
    e.fit({})
    assert e.find(scenes.empty_scene("clutter", 1)) == []
    e.fit({"점": [View(np.zeros((1, 1, 3), np.uint8), np.ones((1, 1), bool))], "빈 마스크": [View(np.zeros((50, 60, 3), np.uint8), np.zeros((50, 60), bool))],
           "실": [View(np.random.default_rng(0).integers(0, 255, (3, 200, 3), np.uint8), np.ones((3, 200), bool))]})
    assert e.find(scenes.empty_scene("clutter", 1)) == []


# ---------------------------------------------------------------- 실제 사진에서 흔한 어려움
def test_small_noisy_picture_with_many_views():
    """640px 웹캠 사진처럼 물건이 작고 잡음이 많고, 등록한 사진은 여러 장일 때"""
    e = TextureEngine()
    views = {t.label: [view_of(t, s) for s in range(3)] for t in THINGS}
    e.fit(views)
    img, truth = scene((THINGS[0], dict(center=(330, 350), angle=20, tilt=30, tilt_dir=40)), (THINGS[1], dict(center=(650, 330), angle=310)))
    small = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
    small = np.clip(small + np.random.default_rng(0).normal(0, 9, small.shape), 0, 255).astype(np.uint8)
    check(e.find(small), [(l, (p + 0.5) * 640 / img.shape[1] - 0.5) for l, p in truth], views=views)


def test_finds_print_on_a_can():
    """둥근 겉면. 가장자리로 갈수록 평면에서 벗어나요."""
    t = THINGS[0]
    h, w = t.image.shape[:2]
    x = (np.arange(w) + 0.5) / w * 2 - 1
    turn = np.radians(20)           # 등록할 때보다 20도 돌려 놓아요.
    around = (np.arcsin(x) + turn) / np.pi * w + w / 2 - 0.5
    grid = np.meshgrid(around.astype(np.float32), np.arange(h, dtype=np.float32))
    front = np.meshgrid((np.arcsin(x) / np.pi * w + w / 2 - 0.5).astype(np.float32), np.arange(h, dtype=np.float32))
    can, learned = (scenes.Thing(t.label, cv2.remap(t.image, *g, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), t.alpha) for g in (grid, front))
    e = TextureEngine()
    e.fit({t.label: [view_of(learned)]})
    img, truth = scene((can, dict(center=(400, 350), angle=15)))
    best = max(e.find(img), key=lambda c: c.score)
    assert best.score >= 0.5 and area_overlap(best.polygon(view_of(learned)), truth[0][1]) > 0.6


def test_many_points_carry_a_thing_that_looks_different():
    """점수의 약속: 넓게 퍼진 많은 점은 그림이 덜 닮아도 통과하고, 한 줄로 몰린 점이나 분명히 다른 그림은 통과하지 못해요."""
    good = dict(n=20, width=0.08, seen=0.2, ncc=0.75, other=0.5, tint=0.1)
    assert _score(**good) >= 0.5
    for worse in (dict(n=8), dict(width=0.02), dict(seen=0.02), dict(other=0.8), dict(tint=0.5)):
        assert _score(**{**good, **worse}) < 0.5
    # 또렷해서 점이 많이 맞는데도 그림이 덜 닮았으면, 같은 틀에 다른 글자를 적은 제품이에요.
    assert _score(n=34, width=0.07, seen=0.24, ncc=0.76, other=0.5, tint=0.1) < 0.5 <= _score(n=34, width=0.07, seen=0.42, ncc=0.85, other=0.35, tint=0.1)
    assert _score(5, 0.05, 0.9, 0.95, 0.0, 0.0) >= 0.5       # 점이 적어도 그림이 아주 닮았으면 통과해요.
    # 줄과 띠의 자리가 아무리 닮아도 뚜렷한 특징점이 제자리에 없으면 다른 글자예요. 또렷한 사진일수록 더 바라요.
    card = dict(n=50, width=0.1, seen=0.9, ncc=0.92, other=0.0, tint=0.0)
    assert _score(**card, detail=0.4) < 0.5 <= _score(**card, detail=0.6) and _score(**{**card, "ncc": 0.8}, detail=0.4) >= 0.5


def test_budget_goes_to_photos_that_can_use_it():
    assert _shares([100, 5000, 5000], 4100) == [100, 2000, 2000] and _shares([10, 20], 1000) == [10, 20] and _shares([0], 5) == [0]
