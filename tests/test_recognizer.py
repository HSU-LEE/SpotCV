"""등록해서 찾기: 등록, 찾기, 보류, 저장"""
import copy
import json
import warnings
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

import scenes
import spotcv as sc
from spotcv.recognize import store, texture_view
from spotcv.recognize.base import Candidate, View
from spotcv.recognize.contour import ContourEngine
from spotcv.recognize.fusion import gather

PRINTED, PLAIN = scenes.printed_things(), scenes.plain_things()


def photo(thing, seed=1):
    image, box, mask, empty = scenes.learning_photo(thing, seed, scenes.plain_kind_for(thing))
    return image, box, mask, empty


def desk(*items, bg="clutter", seed=5, **cam):
    """items: (물건, (x, y), 배율, 각도)"""
    image, truth = scenes.background(bg, seed), []
    for thing, center, scale, angle in items:
        M = scenes.placement(thing, center, scale, angle)
        image = scenes.put(image, thing, M)
        truth.append((thing.label, scenes.outline(thing, M)))
    return scenes.camera(image, seed, **cam), truth


@pytest.fixture(scope="module")
def rec():
    r = sc.Recognizer()
    for t in (PRINTED[0], PRINTED[1], PLAIN[0], PLAIN[1]):
        image, box, _, _ = photo(t)
        assert r.learn(t.label, image, box=box) == 1
    return r


def right(found, truth):
    assert sorted(found.labels) == sorted(label for label, _ in truth), found
    for label, p in truth:
        true = sc.Detection(label, 1, p)
        assert max(d.iou(true) for d in found if d.label == label) > 0.7


def test_finds_on_another_background(rec):
    image, truth = desk((PRINTED[0], (250, 360), 0.8, 130), (PLAIN[0], (700, 360), 1.0, 40))
    found = rec.detect(image)
    right(found, truth)
    assert isinstance(found, sc.Results) and all(d.kind == "object" and 0.5 <= d.score <= 1 for d in found)
    json.dumps(found.to_dicts())


def test_same_thing_twice(rec):
    image, truth = desk((PRINTED[1], (250, 360), 0.9, 10), (PRINTED[1], (700, 360), 0.7, -100), bg="wood")
    right(rec.detect(image), truth)


def test_nothing_there(rec):
    for kind in ("clutter", "blobs", "wood"):
        assert rec.detect(scenes.empty_scene(kind, 3)) == []


def test_sibling_product_in_other_colors_is_not_it():
    """판형은 같고 색과 이름만 다른 상자들 사이에서 등록한 것만"""
    r = sc.Recognizer()
    r.learn("tea", sc.datasets.load("product").image)
    shelf = sc.datasets.load("shelf")
    right(r.detect(shelf.image), [(d.label, d.polygon) for d in shelf.truth])
    sibling = scenes.sibling(PRINTED[0])
    r.learn(PRINTED[0].label, photo(PRINTED[0])[0], box=photo(PRINTED[0])[1])
    assert r.detect(desk((sibling, (480, 360), 1.0, 25), bg="wood")[0]) == []


def test_recolored_product_is_not_another_registered_product():
    """상자 하나의 색을 돌리면 바탕색이 다른 상자와 비슷해져요. 판형과 글꼴까지 같아도 그 상자는 아니에요."""
    r = sc.Recognizer()
    for i, t in enumerate(PRINTED):
        image, box, _, _ = photo(t, 21000 + i * 10)
        r.learn(t.label, image, box=box)
    for seed in (2100000, 2100005, 2100017, 2100022):
        assert r.detect(scenes.sibling_scene(PRINTED, seed)) == [], seed


def recolor(image, turn):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = (hsv[..., 0].astype(int) + turn) % 180
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def test_recolored_products_under_their_own_names_are_told_apart():
    green, r = sc.datasets.load("product").image, sc.Recognizer()
    blue = recolor(green, 60)
    r.learn("초록", green), r.learn("파랑", blue)
    assert r.detect(green).labels == ["초록"] and r.detect(blue).labels == ["파랑"]
    shelf = sc.datasets.load("shelf")
    right(r.detect(shelf.image), [("초록", d.polygon) for d in shelf.truth])


# ---------------------------------------------------------------- 닮았지만 다른 것
def flat(image, angle=10, scale=1.0):
    """납작한 것을 어두운 책상에 놓은 사진"""
    thing = scenes.Thing("", image, np.full(image.shape[:2], 255, np.uint8))
    return scenes.camera(scenes.put(scenes.background("dark", 1), thing, scenes.placement(thing, (480, 360), scale, angle)), 3)


def learned(**things):
    r = sc.Recognizer()
    for label, image in things.items():
        r.learn(label, image, mask=np.ones(image.shape[:2], bool))
    return r


def card(brand, name, *lines):
    """판형과 색이 같고 적힌 말만 다른 제품"""
    image = np.full((560, 420, 3), (225, 240, 245), np.uint8)
    image[:168] = image[476:] = (170, 90, 30)
    cv2.putText(image, brand, (28, 110), 0, 2.0, (255, 255, 255), 6, cv2.LINE_AA)
    cv2.putText(image, name, (28, 235), 0, 1.1, (40, 40, 40), 3, cv2.LINE_AA)
    for i, line in enumerate(lines):
        cv2.putText(image, line, (28, 290 + i * 32), 0, 0.65, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(image, f"NET {len(name) * 37} g", (28, 530), 0, 1, (255, 255, 255), 2, cv2.LINE_AA)
    return image


CARDS = {"귀리": card("NORDIK", "Oat Crisps", "whole grain oats", "rolled and baked", "with sea salt", "keep it cool"),
         "무화과": card("VERTEX", "Fig Biscuit", "soft fruit paste", "inside a shell", "eight per pack", "no nuts used"),
         "분유": card("MIRABEL", "Milk Powder", "mix one spoon", "into warm water", "stir it slowly", "serves twenty")}


def test_same_layout_with_other_words_is_another_product():
    """하나만 등록하면 드물게는 속지만(열에 하나쯤), 모두 등록하면 서로 가려내야 해요."""
    alone, together, fooled = learned(귀리=CARDS["귀리"]), learned(**CARDS), 0
    for label, image in CARDS.items():
        for angle, scale in ((15, 0.9), (-30, 1.1)):
            shot = flat(image, angle, scale)
            assert together.detect(shot).labels == [label]
            if label == "귀리":
                assert alone.detect(shot).labels == [label]
            else:
                fooled += len(alone.detect(shot))
    assert fooled <= 1


def test_mirrored_product_is_not_it():
    r = sc.Recognizer()
    r.learn("tea", sc.datasets.load("product").image)
    assert r.detect(sc.datasets.load("product").image[:, ::-1]) == []


def spine(title, base):
    image = np.full((110, 640, 3), base, np.uint8)
    cv2.putText(image, title, (30, 75), 0, 1.7, (30, 30, 30), 4, cv2.LINE_AA)
    return image


def test_book_with_another_title_is_another_book():
    """둘레와 색이 같고 글자가 적어서 윤곽 엔진도 보는 물건"""
    r = learned(책=spine("Morning Garden", (235, 200, 150)))
    assert r.detect(flat(spine("Morning Garden", (235, 200, 150)))).labels == ["책"]
    for title in ("Seven Rivers", "Quiet Harbour", "Old Machines"):
        assert r.detect(flat(spine(title, (235, 200, 150)))) == [], title


@pytest.mark.parametrize("known, shown", [((245, 245, 245), (60, 210, 235)), ((170, 170, 170), (80, 180, 90)), ((60, 210, 235), (245, 245, 245))], ids=["흰색→노랑", "회색→초록", "노랑→흰색"])
def test_colorless_and_colorful_are_different_colors(known, shown):
    r = learned(책=spine("Write Give Time", known))
    assert r.detect(flat(spine("Write Give Time", known))).labels == ["책"] and r.detect(flat(spine("Write Give Time", shown))) == []


def test_angle_is_counterclockwise_from_the_photo():
    r, t = sc.Recognizer(), PRINTED[2]
    straight, _ = desk((t, (480, 360), 1.2, 0), bg="dark")
    r.learn("a", straight)
    d = r.detect(desk((t, (400, 300), 1.0, 70), bg="wood")[0])[0]
    assert abs((d.angle - 70 + 180) % 360 - 180) < 3


def test_two_names_for_one_thing_are_held_back():
    r = sc.Recognizer()
    image, box, _, _ = photo(PRINTED[3])
    r.learn("가", image, box=box), r.learn("나", image, box=box)
    scene, _ = desk((PRINTED[3], (480, 360), 1.0, 20), bg="wood")
    assert r.detect(scene) == []
    held = r.detect(scene, unsure=True)
    assert held.labels == ["?"] and sorted(held[0].data["maybe"]) == ["가", "나"]


def test_every_way_to_say_where_the_thing_is():
    t = PRINTED[4]
    image, box, mask, empty = photo(t)
    outline = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2][0].reshape(-1, 2)
    scene, truth = desk((t, (480, 360), 0.8, 200))
    for hint in (dict(box=box), dict(mask=mask), dict(polygon=outline), dict(background=empty), {}):
        r = sc.Recognizer()
        r.learn(t.label, image, **hint)
        right(r.detect(scene), truth)


def test_several_photos_and_forget():
    t, r = PRINTED[5], sc.Recognizer()
    shots = [photo(t, s) for s in (1, 2)]
    assert r.learn("책", [s[0] for s in shots], box=[s[1] for s in shots]) == 2
    assert r.learn("책", shots[0][0], box=shots[0][1]) == 3 and r.labels == ["책"] and len(r) == 1
    assert [v.dtype for v in r.views("책")] == [np.uint8] * 3
    with pytest.raises(sc.LearnError, match="하나씩"):
        r.learn("책", [s[0] for s in shots], box=[shots[0][1]])
    r.forget("책")
    assert r.labels == [] and r.detect(shots[0][0]) == []
    with pytest.raises(KeyError):
        r.forget("책")


def test_names_mean_the_same_everywhere(rec):
    r, (image, box, _, _) = sc.Recognizer(), photo(PRINTED[0])
    r.learn(3, image, box=box), r.learn(" 상자 ", image, box=box)
    assert r.labels == ["3", "상자"] and len(r.views(3)) == len(r.views(" 상자 ")) == 1
    r.forget(3), r.forget(" 상자 ")
    assert r.labels == []


def test_learning_survives_a_forget_right_after(monkeypatch):
    """다른 스레드가 방금 등록한 이름을 곧바로 지워도 learn()은 등록한 수를 돌려줘요."""
    r, (image, box, _, _) = sc.Recognizer(), photo(PRINTED[0])

    class Lock:
        def __enter__(self):
            pass

        def __exit__(self, *_):
            r._things = {}

    r._lock = Lock()
    assert r.learn("a", image, box=box) == 1


# ---------------------------------------------------------------- 여러 후보를 답 하나로
SQUARE = {k: [View(np.zeros((100, 100, 3), np.uint8), np.ones((100, 100), bool))] * 2 for k in "ab"}


def seen(label, score, x, y, w, h, view=0, source="texture"):
    """100x100으로 등록한 것이 상자 (x, y, w, h)에 보인다는 후보"""
    return Candidate(label, view, score, np.array([[w / 100, 0, x], [0, h / 100, y], [0, 0, 1.0]]), source)


def boxes(places):
    return [(p.label, *np.rint(cv2.boundingRect(p.polygon)[:2]).astype(int)) for p in places]


def test_outline_comes_from_the_view_seen_from_the_same_side():
    """점수가 조금 낮아도 덜 눌린 사진의 둘레를 써요."""
    place, = gather([seen("a", 0.80, 0, 0, 50, 100), seen("a", 0.75, 0, 0, 95, 100, view=1)], SQUARE)
    assert place.candidate.view == 1 and place.score == pytest.approx(0.80)


def test_two_engines_agreeing_are_trusted_more():
    place, = gather([seen("a", 0.6, 0, 0, 100, 100), seen("a", 0.6, 5, 0, 100, 100, source="contour")], SQUARE)
    assert place.score == pytest.approx(0.84)


def test_side_by_side_copies_stay_two_and_their_parts_vanish():
    copies = [seen("a", 0.9, 0, 0, 100, 100), seen("a", 0.8, 105, 0, 100, 100), seen("a", 0.7, 3, 0, 100, 100, view=1)]
    wrong = [seen("a", 0.6, 10, 10, 30, 30), seen("b", 0.7, 120, 20, 30, 30), seen("a", 0.6, 85, 30, 40, 40)]     # 안에 든 것과 둘에 걸친 것
    assert boxes(gather(copies + wrong, SQUARE)) == [("a", 0, 0), ("a", 105, 0)]


def test_close_names_are_unsure_and_a_better_recolored_name_wins_the_place():
    a, b = seen("a", 0.70, 0, 0, 100, 100), seen("b", 0.66, 0, 0, 100, 100)
    assert gather([a, b], SQUARE)[0].maybe == ["a", "b"]
    assert gather([a], SQUARE, recolored=[seen("b", 0.9, 0, 0, 100, 100)]) == []
    assert boxes(gather([a], SQUARE, recolored=[seen("b", 0.75, 0, 0, 100, 100)])) == [("a", 0, 0)]         # 비슷하게 맞으면 색까지 맞는 쪽
    assert boxes(gather([a], SQUARE, recolored=[seen("b", 0.9, 300, 0, 100, 100), seen("a", 0.9, 0, 0, 100, 100, view=1)])) == [("a", 0, 0)]


# ---------------------------------------------------------------- 시간
def test_printed_things_do_not_need_the_contour_engine(monkeypatch):
    """글자가 많은 물건만 있으면 오래 걸리는 윤곽 엔진은 쓰지 않아요."""
    def never(*_):
        raise AssertionError("윤곽 엔진을 썼어요")
    monkeypatch.setattr(ContourEngine, "fit", never), monkeypatch.setattr(ContourEngine, "find", never)
    r, (image, box, _, _) = sc.Recognizer(), photo(PRINTED[0])
    r.learn("a", image, box=box)
    assert r.detect(image).labels == ["a"]


@pytest.fixture
def looked(monkeypatch):
    """등록 사진에서 특징점을 새로 구한 횟수"""
    count, real = [], texture_view.Learned._features
    monkeypatch.setattr(texture_view.Learned, "_features", lambda *a: count.append(1) or real(*a))
    return count


def test_each_photo_is_studied_only_once(looked, tmp_path):
    r = sc.Recognizer()
    for i, t in enumerate(PRINTED[:3]):
        image, box, _, _ = photo(t)
        r.learn(t.label, image, box=box)
        r.detect(image)
        assert len(looked) == i + 1
    r.save(tmp_path)
    again = sc.Recognizer(tmp_path)
    assert again.detect(image).to_dicts() == r.detect(image).to_dicts() and len(looked) == 3


@pytest.mark.parametrize("harm", ["없음", "깨짐", "다른 압축", "암호", "다른 파일", "다른 버전", "바뀐 사진"])
def test_missing_or_stale_notes_are_made_again(looked, tmp_path, monkeypatch, harm):
    r, (image, box, _, _) = sc.Recognizer(), photo(PRINTED[0])
    r.learn("a", image, box=box)
    r.save(tmp_path)
    notes = tmp_path / texture_view.FILE
    if harm == "없음":
        notes.unlink()
    elif harm == "깨짐":
        notes.write_bytes(notes.read_bytes()[:-3000])
    elif harm in ("다른 압축", "암호"):         # zip 목록의 비트 하나
        data = bytearray(notes.read_bytes())
        data[data.rfind(b"PK\x01\x02") + (10 if harm == "다른 압축" else 8)] ^= 0x41
        notes.write_bytes(data)
    elif harm == "다른 파일":
        with open(notes, "wb") as f:
            np.save(f, np.zeros(3))
    elif harm == "다른 버전":
        monkeypatch.setattr(texture_view, "RULE", "다른 방법")
    else:
        file = next(p for p in tmp_path.glob("*.png") if "mask" not in p.name)
        sc.write(file, 255 - sc.read(file)), sc.write(tmp_path / "x.png", image)
        image = 255 - image
    again = sc.Recognizer(tmp_path)
    assert again.detect(image).labels == ["a"] and len(looked) == 2


def test_many_threads_get_the_same_answer(rec):
    fresh = copy.deepcopy(rec)
    image, truth = desk((PRINTED[0], (250, 360), 0.8, 130), (PLAIN[0], (700, 360), 1.0, 40))
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda _: fresh.detect(image).to_dicts(), range(4)))
    assert all(f == found[0] for f in found) and len(found[0]) == len(truth)


@pytest.mark.parametrize("image, hint, why", [
    (np.full((300, 300, 3), 128, np.uint8), dict(box=(50, 50, 200, 200)), ""),
    (scenes.background("clutter", 1), {}, ""),
    (scenes.background("wood", 1), dict(box=(2000, 50, 100, 100)), ""),
    (scenes.background("wood", 1), dict(box=(10, 10, -5, 100)), ""),
])
def test_bad_registration_says_why_and_changes_nothing(rec, image, hint, why):
    before = rec.labels
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(sc.LearnError) as e:
            rec.learn("새것", image, **hint)
    assert rec.labels == before and any("가" <= c <= "힣" for c in str(e.value))


@pytest.mark.parametrize("label", ["", "  ", "?"])
def test_bad_names(rec, label):
    with pytest.raises(sc.LearnError):
        rec.learn(label, photo(PRINTED[0])[0])


def test_odd_pictures(rec):
    for shape in ((1, 1), (3, 700), (40, 40)):
        assert rec.detect(np.zeros(shape, np.uint8)) == []
    with pytest.raises(sc.ImageError):
        rec.detect(None)


def test_big_picture_gives_the_same_place(rec):
    image, truth = desk((PRINTED[0], (480, 360), 1.2, 30))
    big = cv2.resize(image, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    d = rec.detect(big)[0]
    assert np.hypot(*np.subtract(d.center, (truth[0][1].mean(0) + .5) * 4 - .5)) < 12


def test_save_load(rec, tmp_path):
    folder = tmp_path / "내 물건"
    rec.save(folder)
    again = sc.Recognizer.load(folder)
    image, _ = desk((PRINTED[0], (250, 360), 0.8, 130), (PLAIN[0], (700, 360), 1.0, 40))
    assert again.labels == rec.labels and again.detect(image).to_dicts() == rec.detect(image).to_dicts()
    # 다시 저장하면 예전 그림은 지우고, 남의 파일은 두어요.
    (folder / "memo.txt").write_text("x")
    count = len(list(folder.iterdir()))
    again.forget(again.labels[0])
    again.save(folder)
    assert len(list(folder.iterdir())) == count - 2 and (folder / "memo.txt").exists()
    assert sc.Recognizer.load(folder).labels == again.labels


def test_failed_save_keeps_the_old_one(rec, tmp_path, monkeypatch):
    rec.save(tmp_path)
    before = sorted(p.name for p in tmp_path.iterdir())

    def broken(*_):
        raise OSError("디스크가 가득 참")
    monkeypatch.setattr(store.os, "replace", broken)
    with pytest.raises(sc.StoreError):
        rec.save(tmp_path)
    monkeypatch.undo()
    assert before == sorted(p.name for p in tmp_path.iterdir()) and sc.Recognizer.load(tmp_path).labels == rec.labels


def test_damaged_store_says_so(rec, tmp_path):
    with pytest.raises(sc.StoreError, match="없습니다"):
        sc.Recognizer.load(tmp_path)
    rec.save(tmp_path)
    file = tmp_path / store.FILE
    good = file.read_text(encoding="utf-8")
    for bad in ("{", "[]", '{"format": 99, "things": []}', '{"format": 1, "things": [{"label": "a", "views": []}]}'):
        file.write_text(bad, encoding="utf-8")
        with pytest.raises(sc.StoreError):
            sc.Recognizer.load(tmp_path)
    file.write_text(good, encoding="utf-8")
    next(tmp_path.glob("*_mask.png")).unlink()
    with pytest.raises(sc.StoreError, match="깨졌"):
        sc.Recognizer.load(tmp_path)


def test_registered_as_a_detector(rec):
    assert "object" in sc.available()
    image, _ = desk((PRINTED[0], (480, 360), 1.0, 30))
    found = sc.detect(image, rec, "color")
    assert PRINTED[0].label in found.labels and "color" in {d.kind for d in found}


def test_reads_old_robotarm_folder(tmp_path):
    t = PRINTED[0]
    image, _, mask, _ = photo(t)
    sub = tmp_path / "20260101_000000"
    sc.write(sub / "view00.png", image), sc.write(sub / "view00_mask.png", mask)
    (sub / "calibration.json").write_text(json.dumps({"rule": 1, "views": [{"image": "view00.png", "mask": "view00_mask.png"}]}))
    (sub / "name.txt").write_text("1", encoding="utf-8")
    r = sc.Recognizer.from_robotarm(tmp_path)
    assert r.labels == ["1"] and r.detect(desk((t, (480, 360), 0.8, 60))[0]).labels == ["1"]
    assert sc.Recognizer.from_robotarm(sub).labels == ["bottle"]
    with pytest.raises(sc.StoreError):
        sc.Recognizer.from_robotarm(tmp_path / "없음")


def test_repr_says_what_is_registered():
    rec = sc.Recognizer()
    assert repr(rec) == "Recognizer(비어 있음)"
    rec.learn("홍차", sc.datasets.load("product").image)
    assert repr(rec) == "Recognizer(홍차 1장)"
