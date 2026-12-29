"""비슷한 그림 찾기(search)와 사진 상태 재기(quality)."""
from __future__ import annotations

import functools
import json

import cv2
import numpy as np
import pytest

from spotcv import datasets
from spotcv.errors import ImageError, StoreError
from spotcv.quality import Quality, best, measure
from spotcv.search import Hit, ImageIndex, phash, similarity
from benchmarks import scenes

PLAIN = scenes.plain_things()
KINDS = ("dark", "white", "wood", "clutter")


@functools.lru_cache(maxsize=None)
def box(seed):
    """제멋대로 쓴 글자와 도형이 찍힌 상자"""
    rng = np.random.default_rng([seed, 5])
    img = np.full((200, 160, 3), rng.integers(40, 230, 3), np.uint8)
    for _ in range(6):
        c, (x, y) = tuple(int(v) for v in rng.integers(0, 256, 3)), rng.integers(0, 160, 2)
        cv2.fillPoly(img, [np.int32([(x + rng.integers(-50, 50), y + rng.integers(-50, 50)) for _ in range(4)])], c, cv2.LINE_AA)
    ink = (255, 255, 255) if img.mean() < 127 else (20, 20, 20)
    for r in range(5):
        word = "".join(chr(int(v)) for v in rng.integers(65, 91, 7))
        cv2.putText(img, word, (8, 35 + 35 * r), int(rng.integers(0, 5)), rng.uniform(0.6, 1), ink, 2, cv2.LINE_AA)
    return scenes.Thing(f"상자{seed}", img, np.full(img.shape[:2], 255, np.uint8))


@functools.lru_cache(maxsize=None)
def photo(seed, blur=0.0, noise=3.0, gain=1.0):
    """물건 셋이 놓인 책상. 같은 seed면 자리도 물건도 같고, 다르면 글자 상자 두 개도 달라요."""
    rng = np.random.default_rng(seed)
    things = [box(2 * seed), box(2 * seed + 1), PLAIN[seed % len(PLAIN)]]
    img = scenes.background(KINDS[seed % 4], seed, (480, 360))
    for i, t in enumerate(rng.permutation(3)):
        M = scenes.placement(things[t], (90 + 150 * i, rng.uniform(110, 250)), rng.uniform(0.6, 0.85), rng.uniform(0, 360))
        img = scenes.put(img, things[t], M)
    out = scenes.camera(img, seed, gain=gain, noise=noise, blur=blur)
    out.flags.writeable = False       # 여러 시험이 함께 써요.
    return out


def jpeg(img, q):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


@pytest.fixture(scope="module")
def index():
    out = ImageIndex()
    for s in (0, 1, 2, 3, 6, 8, 9, 12):
        out.add(f"사진{s}", photo(s))
    return out


def bits(a, b):
    return bin(a ^ b).count("1")


# ---------------------------------------------------------------- 함수
def test_phash_survives_copies_and_separates_others():
    codes = [phash(photo(s)) for s in range(8)]
    assert all(isinstance(c, int) and 0 <= c < 1 << 64 for c in codes)
    for s in range(8):
        img = photo(s)
        for copy in (cv2.resize(img, (200, 150), interpolation=cv2.INTER_AREA), jpeg(img, 30), cv2.convertScaleAbs(img, alpha=0.7)):
            assert bits(codes[s], phash(copy)) <= 8
    assert min(bits(a, b) for i, a in enumerate(codes) for b in codes[:i]) >= 16


def test_phash_of_a_flat_picture_is_zero():
    assert phash(np.full((50, 80, 3), 130, np.uint8)) == 0


def test_similarity_orders_pictures():
    a, b = photo(1), photo(2)
    assert similarity(a, a) == pytest.approx(1.0)
    light, heavy = similarity(a, jpeg(a, 80)), similarity(a, cv2.GaussianBlur(a, (0, 0), 4))
    assert 1 > light > heavy > similarity(a, b) >= 0
    assert light > 0.85 and similarity(a, b) < 0.5
    assert similarity(a, b) == pytest.approx(similarity(b, a))
    assert similarity(a, cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)) > 0.9
    assert similarity(np.zeros((1, 1), np.uint8), np.full((1, 1), 255, np.uint8)) < 0.1


# ---------------------------------------------------------------- 찾기
@pytest.mark.parametrize("change", [
    lambda a: a,
    lambda a: cv2.resize(a, (240, 180), interpolation=cv2.INTER_AREA),
    lambda a: cv2.resize(a, (1200, 900)),
    lambda a: jpeg(a, 25),
    lambda a: cv2.convertScaleAbs(a, alpha=0.6),
    lambda a: cv2.convertScaleAbs(a, alpha=1.1, beta=20),
    lambda a: a[14:-14, 18:-18],
    lambda a: np.rot90(a, 1),
    lambda a: np.rot90(a, 2),
    lambda a: np.rot90(a, 3),
], ids=["그대로", "절반", "크게", "압축", "어둡게", "밝게", "4%씩 자름", "90도", "180도", "270도"])
def test_finds_the_copy(index, change):
    hits = index.query(change(photo(9)), top=3)
    assert hits[0].key == "사진9" and hits[0].same and hits[0].how == "copy", hits
    assert not any(h.same for h in hits[1:]), hits
    assert all(0 <= h.score <= 1 for h in hits)


def test_identical_picture_scores_one(index):
    assert index.query(photo(3), 1)[0].score > 0.98


def test_reshot_scene_is_not_a_duplicate():
    pair = ImageIndex()
    a = photo(4)
    M = cv2.getPerspectiveTransform(np.float32([(0, 0), (480, 0), (480, 360), (0, 360)]), np.float32([(0, 0), (480, 40), (480, 330), (0, 360)]))
    pair.add("정면", a)
    pair.add("옆", cv2.warpPerspective(a, M, (480, 360)))
    assert pair.query(a, 2)[1].same and pair.query(a, 2)[1].how == "scene"
    assert pair.duplicates() == []


def test_mirror_is_an_option(index):
    flipped = photo(6)[:, ::-1]
    assert not index.query(flipped, 1)[0].same
    hit = index.query(flipped, 1, mirror=True)[0]
    assert hit.key == "사진6" and hit.same


def test_finds_a_part_and_another_view(index):
    for s in (1, 12):
        img = photo(s)
        hit, other = index.query(img[60:300, 30:270], 2)
        assert hit.key == f"사진{s}" and hit.same and hit.how == "scene" and not other.same
        M = cv2.getPerspectiveTransform(np.float32([(0, 0), (480, 0), (480, 360), (0, 360)]), np.float32([(70, 30), (400, 80), (470, 350), (10, 300)]))
        hit, other = index.query(cv2.warpPerspective(img, M, (480, 360), borderValue=(90, 90, 90)), 2)
        assert hit.key == f"사진{s}" and hit.same and not other.same


def test_finds_the_same_object_on_another_desk(index):
    for s in (0, 12):
        desk = scenes.background("wood", 500 + s, (480, 360))
        desk = scenes.camera(scenes.put(desk, box(2 * s), scenes.placement(box(2 * s), (300, 170), 1.1, 40, 25)), s)
        hit = index.query(desk, 1)[0]
        assert hit.key == f"사진{s}" and hit.same and hit.how == "scene"


def crate(numbers, seed):
    """상자 여덟 개를 두 줄로 놓은 그림"""
    rng, img = np.random.default_rng(seed), scenes.background("wood", seed, (720, 480))
    for i, n in enumerate(rng.permutation(numbers)):
        spot = 100 + 170 * (i % 4), 125 + 230 * (i // 4)
        img = scenes.put(img, box(int(n)), scenes.placement(box(int(n)), spot, rng.uniform(0.85, 0.95), rng.uniform(0, 360)))
    return scenes.camera(img, seed)


@pytest.mark.parametrize("copies", [1, 2, 4, 6])
def test_the_same_thing_many_times_in_one_picture(copies):
    """똑같은 물건이 여럿이면 둘째로 가까운 점도 맞는 점이라, 예전에는 모두 버렸어요."""
    others = list(range(200, 208))
    alone = scenes.camera(scenes.put(scenes.background("white", 1, (480, 360)), box(77), scenes.placement(box(77), (240, 180), 1.3, 20)), 1)
    for seed in range(2):
        full, without = crate([77] * copies + others[copies:], seed), crate(others, seed)
        for query, stored in ((alone, full), (full, alone)):
            index = ImageIndex()
            index.add("있음", stored)
            assert index.query(query)[0].same and index.query(query)[0].how == "scene"
        index = ImageIndex()
        index.add("없음", without)
        assert not index.query(alone)[0].same


def test_boxes_on_a_shelf_and_a_desk():
    index = ImageIndex()
    for name in datasets.names():
        index.add(name, datasets.load(name).image)
    for name in ("desk", "shelf", "product"):       # 셋에만 같은 차 상자가 있어요.
        assert {h.key for h in index.query(datasets.load(name).image, 9) if h.same} == {"desk", "shelf", "product"}


def test_real_photos_are_not_confused():
    data = pytest.importorskip("skimage.data")
    index, photos = ImageIndex(), {n: getattr(data, n)() for n in ("astronaut", "brick", "camera", "chelsea", "coffee", "coins", "grass", "gravel", "page", "rocket", "text")}
    for name, photo_ in photos.items():
        index.add(name, photo_)
    for name, photo_ in photos.items():
        h, w = photo_.shape[:2]
        part = cv2.warpAffine(photo_[h // 8:, w // 8:], cv2.getRotationMatrix2D((w * 0.44, h * 0.44), 25, 0.8), (w, h))
        assert [hit.key for hit in index.query(part, 11) if hit.same] == [name]


def test_unknown_pictures_are_not_called_same(index):
    wrong = [h for s in range(100, 103) for h in index.query(photo(s), 1) if h.same]
    assert not wrong


def test_text_pages_with_the_same_layout_are_different():
    def page(seed):
        rng = np.random.default_rng([seed, 8])
        img = np.full((560, 410, 3), 245, np.uint8)
        for y in range(40, 540, 22):
            line = " ".join("".join(chr(int(v)) for v in rng.integers(97, 123, int(rng.integers(2, 8)))) for _ in range(7))
            cv2.putText(img, line, (20, y), 0, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
        return scenes.camera(img, seed)
    book = ImageIndex()
    for s in range(5):
        book.add(str(s), page(s))
    hit, other = book.query(jpeg(page(3), 40), 2)
    assert hit.key == "3" and hit.same and not other.same
    assert not book.query(page(50), 1)[0].same and book.duplicates() == []


def test_same_layout_other_color_is_not_the_same():
    shop = ImageIndex()
    blank = scenes.background("white", 0, (400, 400))
    M = scenes.placement(PLAIN[1], (200, 200), 1.2)
    shop.add("파랑", scenes.camera(scenes.put(blank, PLAIN[1], M), 1))
    red = scenes.camera(scenes.put(blank, PLAIN[2], M), 2)
    assert not shop.query(red)[0].same
    assert shop.query(scenes.camera(scenes.put(blank, PLAIN[1], M), 3))[0].same


def test_flat_pictures_match_only_by_color():
    walls = ImageIndex()
    walls.add("흰 벽", np.full((100, 100, 3), 220, np.uint8))
    walls.add("책상", photo(1))
    noisy = np.clip(220 + np.random.default_rng(0).normal(0, 4, (100, 100, 3)), 0, 255).astype(np.uint8)
    assert walls.query(noisy)[0].key == "흰 벽" and walls.query(noisy)[0].same
    assert not walls.query(np.full((100, 100, 3), (60, 60, 200), np.uint8))[0].same


def test_duplicates_groups():
    many = ImageIndex()
    for s in (2, 4, 5, 7, 9):
        many.add(f"{s}", photo(s))
    many.add("2 작게", cv2.resize(photo(2), (200, 150), interpolation=cv2.INTER_AREA))
    many.add("2 압축", jpeg(photo(2), 30))
    many.add("9 자름", photo(9)[12:-12, 16:-16])
    many.add("4 돌림", np.rot90(photo(4)))
    many.add("7 뒤집음", photo(7)[:, ::-1])
    many.add("5 조각", photo(5)[60:260, 40:280])
    assert many.duplicates() == [["2", "2 작게", "2 압축"], ["4", "4 돌림"], ["9", "9 자름"]]
    assert ["7", "7 뒤집음"] in many.duplicates(mirror=True)


# ---------------------------------------------------------------- 목록과 보관
def test_acts_like_a_collection():
    index = ImageIndex()
    assert len(index) == 0 and index.query(photo(0)) == [] and index.duplicates() == []
    index.add("a", photo(0))
    index.add("b", photo(1))
    index.add("a", photo(2))        # 같은 이름은 새 그림으로 바꿔요.
    assert len(index) == 2 and "a" in index and list(index) == ["b", "a"]
    assert index.query(photo(2), 1)[0].key == "a" and not index.query(photo(0), 1)[0].same
    index.remove("a")
    assert list(index) == ["b"] and [h.key for h in index.query(photo(2))] == ["b"]
    with pytest.raises(ValueError, match="'a'"):
        index.remove("a")


def test_save_and_load(tmp_path):
    index = ImageIndex()
    for s in range(4):
        index.add(f"사진/{s}", photo(s))
    index.add("빈 그림", np.full((40, 40), 200, np.uint8))
    index.save(tmp_path / "보관")
    again = ImageIndex.load(tmp_path / "보관")
    assert list(again) == list(index)
    for s in (0, 3, 20):
        assert again.query(photo(s)) == index.query(photo(s))
    again.remove("사진/0")
    again.save(tmp_path / "보관")
    assert len(ImageIndex.load(tmp_path / "보관")) == 4
    assert len(list((tmp_path / "보관").iterdir())) == 2      # 옛 자료나 임시 파일이 남지 않아요.
    # 우리가 만들지 않은 파일은 이름이 비슷해도 지우지 않고, UTF-8이 아닌 옛 파일 이름도 보관해요.
    (tmp_path / "보관" / "index-2024.npz").write_bytes(b"mine")
    again.add("\udcb0\udca1.jpg", photo(0))
    again.save(tmp_path / "보관")
    assert (tmp_path / "보관" / "index-2024.npz").exists() and list(ImageIndex.load(tmp_path / "보관"))[-1] == "\udcb0\udca1.jpg"
    ImageIndex().save(tmp_path / "없음")
    assert len(ImageIndex.load(tmp_path / "없음")) == 0


def test_broken_store_is_reported(tmp_path):
    with pytest.raises(StoreError):
        ImageIndex.load(tmp_path / "어디에도 없음")
    index = ImageIndex()
    index.add("a", photo(0))
    index.save(tmp_path)
    data = next(tmp_path.glob("*.npz"))
    whole = data.read_bytes()
    data.write_bytes(whole[:len(whole) // 2])
    with pytest.raises(StoreError):
        ImageIndex.load(tmp_path)
    for at in (68, 109, 200, whole.rindex(b"PK\1\2") + 6, whole.rindex(b"PK\1\2") + 8, whole.rindex(b"PK\1\2") + 10):     # 한 바이트만 깨져도
        data.write_bytes(whole[:at] + bytes([whole[at] ^ 0x55]) + whole[at + 1:])
        with pytest.raises(StoreError):
            ImageIndex.load(tmp_path)
    data.write_bytes(whole)
    info = json.loads((tmp_path / "index.json").read_text("utf-8"))
    for wrong in ({**info, "keys": ["a", "b"]}, {**info, "keys": [0]}, {**info, "version": 99}, {**info, "version": 1}, {**info, "data": "../x.npz"}, []):
        (tmp_path / "index.json").write_text(json.dumps(wrong), "utf-8")
        with pytest.raises(StoreError):
            ImageIndex.load(tmp_path)
    (tmp_path / "파일").write_text("x")
    with pytest.raises(StoreError):
        index.save(tmp_path / "파일")


def test_add_folder(tmp_path):
    (tmp_path / "여행").mkdir()
    cv2.imencode(".png", photo(0))[1].tofile(str(tmp_path / "가.png"))
    cv2.imencode(".jpg", photo(1))[1].tofile(str(tmp_path / "여행" / "나.JPG"))
    (tmp_path / "메모.txt").write_text("그림 아님")
    (tmp_path / "깨짐.jpg").write_bytes(b"xx")
    index = ImageIndex()
    with pytest.warns(RuntimeWarning, match="깨짐"):
        assert index.add_folder(tmp_path) == ["가.png", "여행/나.JPG"]
    assert index.query(photo(1), 1)[0].key == "여행/나.JPG"
    with pytest.raises(ValueError):
        index.add_folder(tmp_path / "없는 폴더")


def test_search_bad_input(index):
    with pytest.raises(ImageError):
        index.query(None)
    with pytest.raises(ImageError):
        ImageIndex().add("a", np.zeros((0, 3)))
    for key in ("", 3, None):
        with pytest.raises(ValueError):
            ImageIndex().add(key, photo(0))
    for top in (0, -1, 1.5):
        with pytest.raises(ValueError):
            index.query(photo(0), top)
    for t in (0, 1.2, float("nan")):
        with pytest.raises(ValueError):
            index.duplicates(t)
    for odd in (np.zeros((1, 1), np.uint8), np.zeros((1, 700), np.uint8), np.zeros((3, 9, 4), np.float32)):
        assert not index.query(odd, 1)[0].same


def test_inputs_stay_untouched_and_results_repeat(index):
    img = photo(8)
    before = img.copy()
    first = index.query(img)
    assert index.query(img) == first and isinstance(first[0], Hit)
    phash(img), similarity(img, photo(1)), measure(img)
    assert (img == before).all()


# ---------------------------------------------------------------- 사진 상태
@pytest.mark.parametrize("seed", range(4))
def test_good_shots_are_ok(seed):
    q = measure(photo(seed))
    assert isinstance(q, Quality) and q.ok and q.problems == [], q
    assert q.sharpness > 0.5


@pytest.mark.parametrize("seed", range(2))
def test_blur_is_noticed(seed):
    values = [measure(photo(seed, blur=b)).sharpness for b in (0, 1, 2, 4)]
    assert values == sorted(values, reverse=True) and values[0] - values[2] > 0.2
    q = measure(photo(seed, blur=4))
    assert q.sharpness < 0.5 and any("흐려요" in p for p in q.problems) and not q.ok


def test_motion_blur_is_noticed():
    for s in range(2):
        moved = cv2.filter2D(photo(s, noise=0), -1, np.full((1, 21), 1 / 21))
        assert any("흐려요" in p for p in measure(moved).problems)


def test_blur_is_judged_without_exposure_or_noise():
    for s in range(2):
        assert abs(measure(photo(s)).sharpness - measure(photo(s, gain=0.6)).sharpness) < 0.12
        assert abs(measure(photo(s, noise=0)).sharpness - measure(photo(s, noise=8)).sharpness) < 0.12


@pytest.mark.parametrize("kind", ["white", "dark"])
def test_a_plain_wall_is_not_blurry(kind):
    q = measure(scenes.empty_scene(kind, 1))
    assert q.sharpness is None and q.ok, q
    assert measure(np.full((300, 300, 3), 150, np.uint8)).ok


def test_noise_level_is_measured():
    for s in range(2):
        for true in (0, 5, 15):
            gray = true * np.linalg.norm([0.114, 0.587, 0.299])      # 채널마다 따로 낀 잡음을 회색조로 바꾸면
            assert measure(photo(s, noise=true)).noise == pytest.approx(gray, abs=0.4 + gray * 0.1)
    assert any("잡음" in p for p in measure(photo(0, noise=25)).problems)


def test_exposure():
    dark, bright = measure(photo(2, gain=0.12)), measure(photo(1, gain=2.2))
    assert any("어두워요" in p for p in dark.problems)
    assert any("밝아요" in p for p in bright.problems) and bright.over > 0.3
    assert dark.brightness < measure(photo(2)).brightness < 1
    half = np.zeros((100, 100, 3), np.uint8)
    half[:, 50:] = 255
    q = measure(half)
    assert q.over == pytest.approx(0.5) and q.under == pytest.approx(0.5) and q.brightness == pytest.approx(0.5, abs=0.01)
    faded = cv2.convertScaleAbs(photo(3, noise=1), alpha=0.12, beta=120)
    assert any("뿌옇" in p for p in measure(faded).problems)


def test_black_and_white_drawing_is_not_overexposed():
    board = np.kron(np.indices((8, 8)).sum(axis=0) % 2, np.ones((40, 40))).astype(np.uint8) * 255
    assert measure(board).ok


def test_best_shot():
    assert best([photo(1, blur=2), photo(1, gain=0.15), photo(1), photo(1, noise=30), photo(1, blur=30)]) == 2
    assert best([photo(0)]) == 0
    assert best(iter([np.full((50, 50), 120, np.uint8), photo(1)])) == 1
    with pytest.raises(ValueError):
        best([])
    for single in (photo(0), photo(0)[..., 0], "a.jpg", None):       # 사진 하나를 줄마다 나눠 보지 않아요.
        with pytest.raises(ValueError, match="목록"):
            best(single)


def test_quality_bad_input():
    with pytest.raises(ImageError):
        measure(None)
    for odd in (np.zeros((1, 1), np.uint8), np.zeros((1, 500), np.uint8), np.full((4, 4, 3), 128, np.uint8)):
        assert np.isfinite(measure(odd).noise) and measure(odd).sharpness is None


def test_quality_to_dict_is_json():
    d = json.loads(json.dumps(measure(photo(0, blur=4)).to_dict(), ensure_ascii=False))
    assert d["ok"] is False and d["problems"] and set(d) == {"sharpness", "brightness", "contrast", "noise", "over", "under", "problems", "ok"}
