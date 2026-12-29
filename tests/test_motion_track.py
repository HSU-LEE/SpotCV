"""움직임 찾기와 추적. 정답을 아는 그림과 시뮬레이션으로 확인해요."""
import functools
import itertools
import math

import cv2
import numpy as np
import pytest

import spotcv as sc
from spotcv.detectors.motion import MotionDetector
from spotcv.track import Tracker, assign

W, H = 640, 480


# ---------------------------------------------------------------- 그림 만들기
def desk(seed=0, size=(W, H)):
    """나뭇결과 물건 몇 개가 있는 책상"""
    rng = np.random.default_rng(seed)
    w, h = size
    k = w / W
    grain = cv2.GaussianBlur(rng.normal(0, 60, (h, w)).astype(np.float32), (0, 0), sigmaX=40 * k, sigmaY=1.2 * k)
    img = np.clip(np.float32([120, 160, 190]) + 3 * grain[..., None], 0, 255).astype(np.uint8)
    for _ in range(6):
        p = rng.integers([0, 0], [w, h])
        cv2.circle(img, tuple(int(v) for v in p), int(rng.integers(15, 40) * k), tuple(int(v) for v in rng.integers(30, 220, 3)), -1, cv2.LINE_AA)
    return img


@functools.lru_cache(4)
def static(shape):
    return np.random.default_rng(0).normal(0, 1, shape).astype(np.float32)


def shot(img, seed, gain=1.0, noise=3.0, shift=(0, 0)):
    """카메라로 찍은 것처럼"""
    M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    f = cv2.warpAffine(cv2.GaussianBlur(img, (0, 0), 0.7), M, img.shape[1::-1], borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    # 잡음을 매번 만들면 느려서, 하나를 화면마다 다르게 밀어 써요.
    grain = np.roll(static(img.shape), tuple(np.random.default_rng(seed).integers(0, img.shape[:2])), (0, 1))
    return np.clip(f * gain + noise * grain, 0, 255).astype(np.uint8)


def box_on(img, x, y, s=70, color=(40, 40, 200), shadow=False):
    """(상자를 놓은 그림, 정답 Detection)"""
    out = img.astype(np.float32)
    if shadow:
        dark = np.zeros(img.shape[:2], np.float32)
        cv2.rectangle(dark, (int(x + s * .3), int(y + s * .3)), (int(x + s * 1.4), int(y + s * 1.4)), 1, -1)
        out *= (1 - 0.4 * cv2.GaussianBlur(dark, (0, 0), s / 8))[..., None]
    out = out.astype(np.uint8)
    cv2.rectangle(out, (int(x), int(y)), (int(x + s), int(y + s)), color, -1)
    return out, sc.Detection.from_box("motion", 1, (x, y, s, s))


def overlap(shape, found, truth):
    a, b = found.mask(shape), truth.mask(shape)
    return (a & b).sum() / (a | b).sum()


# ---------------------------------------------------------------- 움직임: 배경 사진이 있을 때
@pytest.mark.parametrize("color", [(40, 40, 200), (250, 250, 250), (30, 30, 30)])
def test_finds_what_was_put_down(color):
    bg = desk()
    before = shot(bg, 1)
    img, truth = box_on(bg, 300, 200, color=color, shadow=True)
    img = shot(img, 2, gain=0.8, shift=(1.4, -1.2))
    copy = img.copy()
    found = sc.create("motion", background=before).detect(img)
    assert len(found) == 1
    d = found[0]
    assert overlap(img.shape, d, truth) > 0.8
    assert d.label == d.kind == "motion" and d.score > 0.6
    assert d.data["share"] == pytest.approx(71 * 71 / (W * H), rel=0.25)
    assert (img == copy).all()


@pytest.mark.parametrize("how", [dict(), dict(gain=0.6), dict(gain=1.3), dict(shift=(2, 0)), dict(shift=(-1.5, 1.5)), dict(noise=12)])
def test_same_scene_is_not_motion(how):
    for seed in range(3):
        bg = desk(seed)
        assert MotionDetector(shot(bg, 1)).detect(shot(bg, 2, **how)) == []


def test_soft_shadow_and_light_patch_are_not_motion():
    bg = desk()
    yy, xx = np.mgrid[:H, :W]
    spot = np.exp(-((xx - 300) ** 2 + (yy - 250) ** 2) / (2 * 70 ** 2))[..., None]
    for k in (-0.45, 0.25):
        lit = np.clip(bg * (1 + k * spot), 0, 255).astype(np.uint8)
        assert MotionDetector(shot(bg, 1)).detect(shot(lit, 2)) == []


def test_white_table_washed_out():
    bg = np.full((H, W, 3), 225, np.uint8)
    img, truth = box_on(bg, 300, 200)
    found = MotionDetector(shot(bg, 1)).detect(shot(img, 2, gain=1.35))
    assert len(found) == 1 and overlap(img.shape, found[0], truth) > 0.8


def test_two_things_and_edge_of_picture():
    bg = desk()
    img, a = box_on(bg, 100, 100, 60)
    img, b = box_on(img, 590, 300, 80, (220, 60, 40))      # 오른쪽 끝에 잘린 것
    found = MotionDetector(shot(bg, 1)).detect(shot(img, 2))
    assert len(found) == 2
    for t in (a, b):
        assert max(overlap(img.shape, d, t) for d in found) > 0.8


def test_big_and_small_pictures():
    for w in (160, 1600):
        size = w, w * 3 // 4
        bg = desk(size=size)
        img, truth = box_on(bg, w * 0.4, w * 0.3, w // 8)
        found = MotionDetector(shot(bg, 1)).detect(shot(img, 2))
        assert len(found) == 1 and overlap(img.shape, found[0], truth) > 0.75


def test_background_that_does_not_fit():
    d = MotionDetector(desk(0))
    assert d.detect(desk(5)[::-1, ::-1]) == [] and d.note       # 카메라가 움직임: 이유를 말해요.
    assert d.detect(desk(0)) == [] and not d.note
    half = cv2.resize(desk(0), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    assert d.detect(half) == []                                 # 비율이 같으면 크기가 달라도 돼요.
    for _ in range(2):
        with pytest.raises(sc.ImageError, match="비율"):
            d.detect(np.zeros((300, 300, 3), np.uint8))
    assert d.detect(desk(0)) == []


@pytest.mark.parametrize("bad", [dict(min_area=0), dict(min_area=1), dict(fade=0)])
def test_motion_options_are_checked(bad):
    with pytest.raises(ValueError):
        MotionDetector(**bad)


def test_tiny_and_flat_pictures():
    for shape in ((1, 1, 3), (3, 40, 3), (20, 20, 3)):
        d = MotionDetector()
        for v in (0, 255, 0, 128):
            assert d.detect(np.full(shape, v, np.uint8)) == []


# ---------------------------------------------------------------- 움직임: 배경을 배울 때
def test_stream_follows_a_moving_thing():
    bg, d, good = desk(), MotionDetector(), 0
    assert d.detect(shot(box_on(bg, 40, 200)[0], 100)) == []
    for i in range(1, 22):
        img, truth = box_on(bg, 40 + 15 * i, 200)
        found = d.detect(shot(img, 100 + i, shift=np.random.default_rng(i).uniform(-1, 1, 2)))
        if i >= 6:      # 처음 자리(70px)를 벗어난 뒤. 물건이 떠난 처음 자리는 움직임이 아니에요.
            good += len(found) == 1 and overlap(img.shape, found[0], truth) > 0.7
    assert good >= 15


def test_stream_forgets_what_stopped():
    bg, d = desk(), MotionDetector(fade=8)
    for i in range(4):
        assert d.detect(shot(bg, i)) == []
    img, _ = box_on(bg, 300, 200)
    seen = [len(d.detect(shot(img, 10 + i))) for i in range(13)]
    assert seen[:6] == [1] * 6 and seen[-3:] == [0] * 3
    d.reset()
    assert d.detect(shot(bg, 1)) == []


def test_stream_light_and_camera_jump():
    bg, d = desk(), MotionDetector()
    for i in range(6):
        d.detect(shot(bg, i))
    M = cv2.getRotationMatrix2D((W / 2, H / 2), 4, 1.05)
    moved = cv2.warpAffine(bg, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    slid = np.roll(bg, (40, 60), (0, 1))
    for n, scene in enumerate([shot(bg, 50, gain=0.35), shot(bg, 51, gain=1.2), moved, slid]):
        for i in range(3):
            assert d.detect(shot(scene, 60 + 10 * n + i)) == []
    img, truth = box_on(slid, 300, 200)
    found = d.detect(shot(img, 99))
    assert len(found) == 1 and overlap(img.shape, found[0], truth) > 0.75


def test_stream_slow_light_change_and_new_size():
    bg, d = desk(), MotionDetector()
    for i in range(16):
        assert d.detect(shot(bg, i, gain=1 - 0.03 * i)) == []
    assert d.detect(desk(size=(320, 240))) == []
    assert d.detect(desk(size=(320, 240))) == []


def test_stream_uncovers_background_between_passing_things():
    """처음부터 있던 물건이 떠난 자리를 다음 물건이 지나가도 빈자리를 물건으로 보지 않아요. 예전에는 빈자리와 물건이 한 덩어리로 남았어요."""
    bg, d, good = desk(), MotionDetector(), []
    for i in range(40):
        img, truths = bg, []
        for k, color in enumerate([(40, 40, 200), (200, 90, 40), (40, 160, 60), (200, 200, 40)]):
            if 330 - 160 * k + 5 * i > -20:
                img, truth = box_on(img, 330 - 160 * k + 5 * i, 190 + 20 * (k % 2), color=color)
                truths.append(truth)
        found = d.detect(shot(img, 100 + i))
        if i >= 20:         # 처음 자리에서 완전히 벗어나고(14장) 조금 뒤
            good += [max((overlap(img.shape, f, t) for f in found), default=0) > 0.7 for t in truths]
    assert np.mean(good) > 0.95


def belt(i, k=0.6):
    """줄무늬가 흘러가는 컨베이어. 위아래의 틀은 그대로예요."""
    img = np.full((H, W, 3), 150, np.uint8)
    img[100:380] = 66
    stripes = (np.arange(W) - 6 * i) % 48 < 4
    img[100:380, stripes] = int(66 * k)
    img[88:100] = img[380:392] = (96, 170, 205)
    return img


def test_moving_belt_is_a_background():
    """예전에는 카메라가 움직인 것으로 보고 화면마다 배경을 새로 배워서 아무것도 못 찾았어요."""
    d, good = MotionDetector(shot(belt(0), 1)), 0
    for i in range(1, 25):
        img, a = box_on(belt(i), 20 + 6 * i, 150, 90, (60, 150, 90))
        img, b = box_on(img, 300 + 6 * i, 240, 90, (40, 120, 230))
        found = d.detect(shot(img, 10 + i))
        assert not d.note
        good += len(found) == 2 and all(max(overlap(img.shape, f, t) for f in found) > 0.8 for t in (a, b))
    assert good >= 22


def test_example_videos_keep_ids():
    """움직이는 8개에 번호가 8개. 사람들이 스치고 차에 가려져요. 예전에는 11개였어요."""
    detector, tracker, tracks, truths = MotionDetector(), Tracker(fps=30), [], []
    for image, truth in sc.datasets.video("crossing", 140):
        image = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        tracks.append(tracker.update(detector.detect(image), image))
        truths.append([sc.Detection("motion", 1, (t.polygon + 0.5) / 2 - 0.5, id=t.id) for t in truth])
    report = sc.metrics.tracking_report(tracks, truths)
    assert report.id_switches == 0 and report.mota > 0.75 and report.idf1 > 0.85
    assert len({t.id for frame in tracks for t in frame}) <= 9


# ---------------------------------------------------------------- 짝짓기
def test_assign_is_optimal():
    rng = np.random.default_rng(0)
    for n, m in itertools.product(range(1, 6), range(1, 6)):
        for _ in range(8):
            c = rng.integers(0, 12, (n, m)).astype(float)
            rows, cols = assign(c)
            assert len(set(rows)) == len(set(cols)) == len(rows) == min(n, m)
            t = c if n <= m else c.T
            best = min(sum(t[i, j] for i, j in enumerate(p)) for p in itertools.permutations(range(t.shape[1]), t.shape[0]))
            assert c[rows, cols].sum() == best


def test_assign_limit_and_empty():
    c = np.array([[1.0, 9], [np.inf, 2], [3, np.inf]])
    rows, cols = assign(c, limit=5)
    assert list(zip(rows, cols)) == [(0, 0), (1, 1)]
    # 하나를 비워도 전체가 싸지면 비워요.
    assert list(zip(*assign(np.array([[1.0, 4.9], [4.9, 100]]), limit=5))) == [(0, 0)]
    for shape in ((0, 3), (3, 0), (0, 0)):
        assert len(assign(np.zeros(shape))[0]) == 0
    assert len(assign(np.full((3, 3), np.inf), limit=5)[0]) == 0


# ---------------------------------------------------------------- 추적
def at(x, y, s=40, label="a", score=0.9, **more):
    return sc.Detection.from_box(label, score, (x - s / 2, y - s / 2, s, s), **more)


def who(tracks, p):
    """그 자리에서 지금 보인 것의 번호"""
    return min((t for t in tracks if t.visible), key=lambda t: np.hypot(*np.subtract(t.detection.center, p))).id


def test_one_thing():
    tr, d = Tracker(), at(100, 100)
    assert tr.update([d], now=0) == []          # 한 번 본 것은 아직 말하지 않아요.
    for i in range(1, 30):
        d = at(100 + 6 * i, 100 - 3 * i)
        (t,) = tr.update([d], now=i / 30)
    assert t.id == 1 and t.label == "a" and t.hits == 30 and t.missed == 0 and t.visible
    assert t.detection.id == 1 and d.id is None and t.detection is not d
    assert t.velocity == pytest.approx((180, -90), abs=5)
    assert t.center == pytest.approx(d.center, abs=2)
    assert t.age == pytest.approx(29 / 30) and len(t.history) == 30
    assert not t.steady


def test_saved_tracks_do_not_change():
    tr = Tracker(min_hits=1)
    saved = [tr.update([at(100 + 6 * i, 100)] if i < 5 else [], now=i / 30) for i in range(8)]
    assert [t.detection.center[0] for (t,) in saved] == [100, 106, 112, 118, 124, 124, 124, 124]
    assert [len(t.history) for (t,) in saved] == [1, 2, 3, 4, 5, 5, 5, 5]
    assert [t.visible for (t,) in saved] == [True] * 5 + [False] * 3 and len({t.center for (t,) in saved}) == 8
    assert {t.id for (t,) in saved} == {1}
    saved[-1][0].history.clear()        # 받은 것을 고쳐도 추적기는 그대로예요.
    assert len(tr.update([], now=8 / 30)[0].history) == 5


def test_blips_are_not_reported_and_ids_are_never_reused():
    tr = Tracker()
    rng = np.random.default_rng(0)
    for i in range(50):
        assert tr.update([at(*rng.uniform(0, 4000, 2))] if i % 2 else [], now=i / 30) == []
    ids = set()
    for k in range(4):
        for i in range(3):
            tracks = tr.update([at(100, 100)], now=10 + k * 5 + i / 30)
        ids.add(tracks[0].id)
        assert len(tracks) == 1
        assert tr.update([], now=13 + k * 5) == []
    assert ids == {1, 2, 3, 4}
    tr.reset()
    tr.update([at(1, 1)], now=0)
    assert tr.update([at(1, 1)], now=0.03)[0].id == 5
    assert Tracker(min_hits=1).update([at(1, 1)], now=0)[0].id == 1


@pytest.mark.parametrize("scale", [0.4, 1, 6])
@pytest.mark.parametrize("merged", [False, True])
def test_crossing(scale, merged):
    """똑같이 생긴 둘이 엇갈림. merged면 겹친 동안 하나만 보여요."""
    rng, tr, ids = np.random.default_rng(1), Tracker(), []
    for i in range(80):
        a, b = np.array([50 + 6.0 * i, 200 + 1.5 * i]), np.array([530 - 6.0 * i, 320 - 1.5 * i])
        seen = [p + rng.normal(0, 1, 2) for p in (a, b)]
        if merged and np.hypot(*(a - b)) < 40:
            seen = [(a + b) / 2]
        tracks = tr.update([at(*(p * scale), 50 * scale) for p in seen], now=i / 30)
        if len(seen) == 2 and i > 0 and np.hypot(*(a - b)) > 5:
            ids.append([who(tracks, p * scale) for p in seen])
    assert sorted(ids[0]) == [1, 2] and all(x == ids[0] for x in ids)


def test_occlusion():
    tr, ids = Tracker(), set()
    for i in range(60):
        hidden = 20 <= i < 38                   # 0.6초
        tracks = tr.update([] if hidden else [at(50 + 8 * i, 100)], now=i / 30)
        if i:
            (t,) = tracks
            ids.add(t.id)
            assert t.visible is not hidden and (t.missed > 0) is hidden
            assert t.center[0] == pytest.approx(50 + 8 * i, abs=12)     # 가려진 동안에도 자리를 짐작해요.
    assert ids == {1}
    for i in range(60, 100):
        tracks = tr.update([], now=i / 30)
    assert tracks == []


def blob(*boxes):
    """붙은 것들을 하나로 찾은 결과"""
    p = np.concatenate([b.polygon for b in boxes])
    lo, hi = p.min(axis=0), p.max(axis=0)
    return sc.Detection.from_box(boxes[0].label, 0.9, (*lo, *(hi - lo)))


@pytest.mark.parametrize("scale", [0.5, 4])
def test_touching_things_are_told_apart(scale):
    """스치는 동안 한 덩어리로 찾아져도 둘 다 제자리에서 보이고, 갈라진 뒤에도 번호가 같아요."""
    rng, tr, merged = np.random.default_rng(3), Tracker(), 0
    for i in range(90):
        # 서로 다가와서 1초쯤 붙어 있다가 지나가요.
        y = 100 + 4 * i, 400 - 4 * i
        a, b = (at(*(np.add(p, rng.normal(0, 0.5, 2)) * scale), 40 * scale) for p in ((200, y[0]), (238, y[1])))
        touching = abs(y[0] - y[1]) < 42
        tracks = tr.update([blob(a, b)] if touching else [a, b], now=i / 30)
        merged += touching
        if i:
            assert [t.id for t in tracks] == [1, 2] and all(t.visible for t in tracks)
            for t, d in zip(tracks, (a, b)):
                assert math.dist(t.detection.center, d.center) < 12 * scale and t.detection.data.get("merged", False) == touching
    assert merged >= 10


def test_growing_or_lone_things_are_not_divided():
    tr = Tracker()
    for i in range(40):
        tracks = tr.update([at(200 + i, 200, 40 * 1.04 ** i)], now=i / 30)
        assert len(tracks) == (i > 0)
    tr = Tracker()                  # 하나가 사라진 뒤에 다른 하나는 그대로면 덩어리가 아니에요.
    for i in range(60):
        near = [at(100, 100), at(145, 100)][:2 if i < 20 else 1]
        tracks = tr.update(near, now=i / 30)
    assert [t.id for t in tracks] == [1]


def test_hidden_behind_a_big_thing_for_long():
    """lost_sec(1초)보다 오래 차에 가려져도 번호를 지켜요. 가린 것이 없으면 예전처럼 지워요."""
    for covered in (True, False):
        tr = Tracker()
        for i in range(120):
            car, person = sc.Detection.from_box("car", 1, (200, 0, 260, 300)), at(20 + 6 * i, 150, 30)
            inside = 200 < 20 + 6 * i < 460
            tracks = tr.update([*([car] if covered else []), *([] if inside else [person])], now=i / 30)
        person = next(t for t in tracks if t.label == "a")
        assert (person.hits, person.age > 3.9) == ((77, True) if covered else (46, False))
    tr = Tracker()                  # 그래도 영영 기억하지는 않아요.
    for i in range(130):
        tracks = tr.update([sc.Detection.from_box("car", 1, (0, 0, 300, 300)), *([at(150, 150, 30)] if i < 5 else [])], now=i / 30)
    assert [t.label for t in tracks] == ["car"]


def test_color_tells_apart_after_meeting():
    """만나서 가려졌다가 온 길로 되돌아감. 움직임만으로는 엇갈린 것과 구분할 수 없어요."""
    def run(use_image):
        tr = Tracker()
        for i in range(61):
            gap = abs(i - 30) * 6 + 10
            img = np.full((200, 640, 3), 128, np.uint8)
            left, right = (320 - gap, 100), (320 + gap, 100)
            cv2.rectangle(img, (right[0] - 20, 80), (right[0] + 20, 120), (200, 60, 30), -1)
            cv2.rectangle(img, (left[0] - 20, 80), (left[0] + 20, 120), (30, 60, 200), -1)
            seen = [] if 26 <= i <= 34 else [at(*left), at(*right)]
            tracks = tr.update(seen, img if use_image else None, now=i / 30)
            if i == 20:
                before = who(tracks, left), who(tracks, right)
        return before == (who(tracks, left), who(tracks, right))
    assert run(True)
    assert not run(False)       # 그림이 없으면 곧장 간 것으로 봐요.


def simulate(seed, n=30, frames=150, fps=30, size=(1920, 1080), noise=0.05, miss=0.1, false=1.0, blocked=0.0):
    """(번호가 바뀐 횟수, 맞게 보인 비율, 가짜 번호 수). 물건은 벽에서 튕기고 조금씩 방향을 바꿔요."""
    rng, tr = np.random.default_rng(seed), Tracker()
    area = np.array(size, float)
    s = rng.uniform(40, 90, n)
    p, v = rng.uniform(0.05, 0.95, (n, 2)) * area, rng.normal(0, 150, (n, 2))
    last, switches, right, total, stray = {}, 0, 0, 0, set()
    until = np.zeros(n)
    for i in range(frames):
        v += rng.normal(0, 60, (n, 2)) / np.sqrt(fps)
        v = np.where((p < 0) | (p > area), np.abs(v) * np.sign(area / 2 - p), v)
        p = p + v / fps
        until = np.where(rng.random(n) < blocked / fps, i + 0.4 * fps, until)
        found, owner = [], []
        for k in range(n):
            if rng.random() >= miss and i >= until[k]:
                found.append(at(*(p[k] + rng.normal(0, noise * s[k], 2)), s[k] * rng.normal(1, noise)))
                owner.append(k)
        for _ in range(rng.poisson(false)):
            found.append(at(*(rng.random(2) * area), rng.uniform(40, 90), score=0.6))
            owner.append(None)
        order = rng.permutation(len(found))
        tracks = tr.update([found[j] for j in order], now=i / fps)
        spot = {d.box: who for d, who in zip(found, owner)}
        named = {spot[t.detection.box]: t.id for t in tracks if t.visible}
        for k, name in named.items():
            if k is None:
                stray.add(name)
                continue
            switches += last.get(k, name) != name
            last[k] = name
        total += sum(o is not None for o in owner)
        right += len(named) - (None in named)
    return switches, right / total, len(stray)


def test_thirty_things():
    # 정확할 때, 흔들리고 놓치고 가짜가 섞일 때, 0.4초씩 가려지기까지 할 때
    for how, limit in ((dict(noise=0, miss=0, false=0), 0), (dict(), 2), (dict(blocked=0.3), 15)):
        switches, right, stray = simulate(4, frames=60, **how)
        assert switches <= limit and right > 0.97 and stray <= 8


def test_a_thing_that_moves_suddenly():
    tr, x, v = Tracker(), 100, 60       # 화면마다 크기의 1.5배를 가고, 벽에서 튕겨요.
    for i in range(40):
        tracks = tr.update([at(x, 100)], now=i / 30)
        assert [t.id for t in tracks] == ([1] if i else [])
        v = -v if not 100 <= x + v <= 900 else v
        x += v


def test_weak_detections_continue_but_do_not_start():
    tr = Tracker()
    for i in range(20):
        assert tr.update([at(300, 300, score=0.3)], now=i / 30) == []
    for i in range(20, 40):
        tracks = tr.update([at(100 + i, 100, score=0.9 if i < 25 else 0.2), at(300, 300, score=0.3)], now=i / 30)
    assert [t.id for t in tracks] == [1] and tracks[0].visible and tracks[0].hits == 20


def test_labels():
    tr = Tracker()
    for i in range(30):         # 이름이 다르면 가까이 있어도 따로예요.
        tracks = tr.update([at(100, 100, label="a"), at(110, 100, label="b")], now=i / 30)
    assert sorted((t.id, t.label) for t in tracks) == [(1, "a"), (2, "b")]
    tr = Tracker()
    names = "aaaaaaaa" + "b" + "aaaa" + "bbbbbbbbbbbbbbbbbbbb"
    said = [[(t.id, t.label) for t in tr.update([at(100, 100, label=c)], now=i / 30)] for i, c in enumerate(names)]
    assert said[1:16] == [[(1, "a")]] * 15       # 한두 번 다르게 불러도 그대로
    assert said[-1] == [(1, "b")]               # 계속 다르면 바꿔요.
    tr = Tracker()                               # 멀리 있는 다른 이름은 이어 붙이지 않아요.
    for i in range(20):
        tracks = tr.update([at(100, 100)] if i < 10 else [at(200, 100, label="b")], now=i / 30)
    assert {(t.id, t.label) for t in tracks} == {(1, "a"), (2, "b")}


def test_steady():
    for s in (15, 60, 600):         # 물건 크기에 맞춰 판단해요.
        tr, states = Tracker(), []
        for i in range(120):
            x = 5 * s + s * 3 * min(i / 30, 2)          # 2초 동안 움직이다가 멈춤
            jitter = 0.02 * s * np.sin(2.4 * i)
            states.append([t.steady for t in tr.update([at(x + jitter, 5 * s, s)], now=i / 30)] == [True])
        assert not any(states[:60]) and all(states[95:])
    tr = Tracker()
    for i in range(60):             # 천천히 기어가는 것은 멈춘 것이 아니에요.
        tracks = tr.update([at(100 + 0.5 * i, 100)], now=i / 30)
        assert not any(t.steady for t in tracks)


def test_time():
    tr = Tracker()                  # 시계가 멈추거나 거꾸로 가도 죽지 않아요.
    for i, now in enumerate([5, 5, 5, 4, 3, 3, 3.03, 3.06, 0, 0.03, 0.03]):
        tracks = tr.update([at(100 + 3 * i, 100)], now=now)
    assert [t.id for t in tracks] == [1] and np.isfinite(tracks[0].velocity).all()
    for _ in range(100):
        tracks = tr.update([], now=0.03)
    assert tracks == []             # 시계가 멈춰 있어도 사라진 것은 지워요.
    slow = Tracker()                # 2초에 한 장
    for i in range(6):
        tracks = slow.update([at(100 + 10 * i, 100), at(400, 300)], now=2.0 * i)
    assert [t.id for t in tracks] == [1, 2]
    fixed = Tracker(fps=10)
    for i in range(20):
        tracks = fixed.update([at(100 + 5 * i, 100)])
    assert tracks[0].velocity[0] == pytest.approx(50, abs=3) and tracks[0].age == pytest.approx(1.9)
    live = Tracker()
    live.update([at(1, 1)])
    assert len(live.update([at(1, 1)])) == 1
    with pytest.raises(ValueError):
        tr.update([], now=float("nan"))


def test_empty_and_degenerate():
    tr = Tracker(min_hits=1)
    assert tr.update([]) == []
    line = sc.Detection("선", 1, [(0, 0), (1, 1), (2, 2)])
    outside = at(-500, -500)
    img = np.zeros((50, 50), np.uint8)
    for i in range(3):
        tracks = tr.update([line, outside], img, now=i / 30)
    assert len(tracks) == 2


@pytest.mark.parametrize("bad", [dict(min_hits=0), dict(lost_sec=-1), dict(fps=0), dict(still_px=-1), dict(window_sec=0), dict(need=1)])
def test_tracker_options_are_checked(bad):
    with pytest.raises(ValueError):
        Tracker(**bad)


def test_many_things_are_quick():
    import time
    rng, tr = np.random.default_rng(0), Tracker()
    p = rng.uniform(0, 1500, (100, 2))
    v, spent = rng.normal(0, 3, (100, 2)), []
    for i in range(20):
        found = [at(*(q + v[k] * i)) for k, q in enumerate(p)]
        t0 = time.perf_counter()
        tracks = tr.update(found, now=i / 30)
        spent.append(time.perf_counter() - t0)
    assert len(tracks) == 100 and np.median(spent) < 0.1       # 보통 20ms쯤. 느린 컴퓨터를 위해 넉넉히
    t0 = time.perf_counter()
    c = rng.random((100, 100))
    rows, cols = assign(c)
    assert len(rows) == 100 and time.perf_counter() - t0 < 0.5
