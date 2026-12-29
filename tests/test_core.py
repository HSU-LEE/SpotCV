"""공통 뼈대: 결과, 그림, 등록부"""
import copy
import json
import pickle
import struct
import time
import zlib

import cv2
import numpy as np
import pytest

import spotcv as sc
from spotcv.image import fit_within, to_original


def square(x=10, y=20, s=40, label="a", score=0.9, **more):
    return sc.Detection.from_box(label, score, (x, y, s, s), **more)


def test_geometry():
    d = square()
    assert d.center == pytest.approx((30, 40))
    assert d.box == (10, 20, 40, 40)
    assert d.area == 1600 and d.size == pytest.approx((40, 40))
    # ㄱ자 모양의 한가운데는 상자의 한가운데가 아니에요.
    corner = sc.Detection("ㄱ", 1, [(0, 0), (30, 0), (30, 30), (20, 30), (20, 10), (0, 10)])
    assert corner.center == pytest.approx((19, 11), abs=0.01)
    assert sc.Detection("선", 1, [(0, 0), (1, 1), (2, 2)]).center == pytest.approx((1, 1))


def test_iou_and_suppress():
    a, b, far = square(), square(x=15, score=0.8), square(x=300, score=0.85)
    assert a.iou(a) == 1 and a.iou(far) == 0
    assert a.iou(b) == pytest.approx(35 / 45)
    assert sc.suppress([b, far, a]) == [a, far]
    other = square(x=15, label="b", score=0.8)
    assert len(sc.suppress([a, other])) == 2 and sc.suppress([a, other], same_label=False) == [a]


def test_mask_and_crop_at_the_border():
    image = np.zeros((50, 60, 3), np.uint8)
    d = square(x=-10, y=-10)
    assert d.mask(image.shape).sum() == 31 * 31
    assert d.crop(image).shape == (31, 31, 3)
    assert square(x=500).crop(image).size == 0


def test_json_round_trip():
    d = square(label="컵", kind="object", angle=12.345, data={"n": 1}, id=3)
    back = sc.Detection.from_dict(json.loads(json.dumps(d.to_dict(), ensure_ascii=False)))
    assert back.to_dict() == d.to_dict() and "컵" in repr(back)


@pytest.mark.parametrize("bad", [[(0, 0), (1, 1)], [(0, 0), (1, float("nan")), (2, 2)]])
def test_bad_polygon(bad):
    with pytest.raises(ValueError):
        sc.Detection("x", 1, bad)


def test_as_bgr_takes_every_common_kind():
    bgr = np.full((4, 5, 3), (10, 20, 30), np.uint8)
    assert sc.as_bgr(bgr) is bgr
    gray = np.full((4, 5), 100, np.uint8)
    for a in (gray, gray[..., None], gray.astype(float), gray / 255, gray.astype(np.uint16) * 257, gray.astype(int)):
        out = sc.as_bgr(a)
        assert out.shape == (4, 5, 3) and out.dtype == np.uint8 and (out == 100).all()
    assert (sc.as_bgr(gray > 0) == 255).all()
    clear = np.dstack([bgr, np.zeros((4, 5), np.uint8)])
    assert (sc.as_bgr(clear) == 255).all()
    assert sc.as_bgr(bgr[:, ::-1]).flags["C_CONTIGUOUS"]


def test_as_bgr_pil():
    Image = pytest.importorskip("PIL.Image")
    assert tuple(sc.as_bgr(Image.new("RGB", (5, 4), (30, 20, 10)))[0, 0]) == (10, 20, 30)
    assert tuple(sc.as_bgr(Image.new("RGBA", (5, 4), (30, 20, 10, 255)))[0, 0]) == (10, 20, 30)


@pytest.mark.parametrize("bad", [None, np.zeros((0, 5, 3), np.uint8), np.zeros(5), np.zeros((4, 5, 2)), np.zeros((4, 4), complex), "없는파일.png"])
def test_bad_images_say_why(bad):
    with pytest.raises(sc.ImageError):
        sc.as_bgr(bad)


def test_write_quality(tmp_path):
    image = np.random.default_rng(0).integers(0, 255, (60, 60, 3), np.uint8)
    small, big = (sc.write(tmp_path / f"{q}.jpg", image, quality=q).stat().st_size for q in (30, 95))
    assert small < big / 2


def test_read_write_korean_path(tmp_path):
    image = np.random.default_rng(0).integers(0, 255, (20, 30, 3), np.uint8)
    path = sc.write(tmp_path / "사진들" / "내 컵", image)
    assert path.suffix == ".png" and (sc.read(path) == image).all()
    (tmp_path / "x.png").write_bytes(b"not a picture")
    (tmp_path / "empty.png").write_bytes(b"")
    for name in ("x.png", "empty.png"):
        with pytest.raises(sc.ImageError):
            sc.read(tmp_path / name)
    with pytest.raises(sc.ImageError):
        sc.write(tmp_path / "a.nope", image)


def test_small_picture_coordinates_go_back():
    full = np.zeros((1000, 2000, 3), np.uint8)
    cv2.rectangle(full, (1000, 400), (1099, 499), (255, 255, 255), -1)
    small, k = fit_within(full, 500)
    assert small.shape == (250, 500, 3) and k == 0.25
    ys, xs = np.nonzero(small[..., 0] > 127)
    assert to_original([(xs.mean(), ys.mean())], small.shape, full.shape)[0] == pytest.approx((1049.5, 449.5), abs=0.01)
    assert fit_within(small, 500)[0] is small


def test_registry():
    @sc.register("test-dots")
    class Dots(sc.Detector):
        def __init__(self, n=1):
            self.n = n

        def _detect(self, bgr):
            assert bgr.ndim == 3
            return [square(score=0.1 * (i + 1)) for i in range(self.n)]

    assert "test-dots" in sc.available()
    found = sc.create("test-dots", n=3).detect(np.zeros((5, 5), np.uint8))
    assert [d.score for d in found] == pytest.approx([0.3, 0.2, 0.1]) and found[0].kind == "test-dots"
    with pytest.raises(ValueError, match="이미"):
        sc.register("test-dots")(type("Other", (sc.Detector,), {}))
    with pytest.raises(ValueError, match="쓸 수 있는 것"):
        sc.create("없는것")


def test_wrong_options_say_which_are_right(monkeypatch):
    monkeypatch.setattr("spotcv.registry._known", {})

    @sc.register("t")
    class T(sc.Detector):
        def __init__(self, need, least=1): self.least = least + 1

    @sc.register("any")
    class Any(sc.Detector):
        def __init__(self, **more): self.more = more
    for more, why in ((dict(need=1, nope=2), "없는 옵션.*nope.*need, least"), (dict(), "꼭 필요한.*need"), (dict(need=1, least="a"), "종류.*need, least")):
        with pytest.raises(TypeError, match=why):
            sc.create("t", **more)
    assert sc.create("t", need=1).least == 2 and sc.create("any", a=1).more == {"a": 1}


def test_mistakes_of_a_new_detector_are_explained():
    class Mine(sc.Detector):
        found = None
        def _detect(self, bgr): return self.found
    image, mine = np.zeros((5, 5), np.uint8), Mine()
    for mine.found, got in ((None, "NoneType"), ([(1, 2)], "tuple"), ("ab", "str")):
        with pytest.raises(TypeError, match=rf"Mine\._detect.*목록.*{got}"):
            mine.detect(image)
    mine.found = (square() for _ in range(2))
    assert len(mine.detect(image)) == 2
    with pytest.raises(NotImplementedError, match="Empty.*_detect"):
        type("Empty", (sc.Detector,), {})().detect(image)


# ---------------------------------------------------------------- 이상한 값
def test_detection_refuses_what_breaks_later():
    """nan 점수는 정렬을, nan 각도는 JSON을 망가뜨려요. (4, 3) 점은 예전에 말없이 여섯 점으로 읽혔어요."""
    p = [(0, 0), (9, 0), (9, 9)]
    for bad in (dict(score=float("nan")), dict(score=87), dict(score=-3), dict(angle=float("inf")), dict(angle=float("nan")), dict(polygon=np.zeros((4, 3))), dict(polygon=np.zeros((2, 3)))):
        with pytest.raises(ValueError):
            sc.Detection(**{"label": "a", "score": 1, "polygon": p, **bad})
    assert [sc.Detection("a", s, p).score for s in (1 + 1e-6, -1e-6)] == [1, 0]             # 계산하다 살짝 넘친 것
    assert sc.Detection("a", 1, np.array(p).reshape(3, 1, 2)).polygon.shape == (3, 2)       # cv2.findContours가 주는 모양


def test_detection_keeps_its_own_points_and_is_compared_by_identity():
    p = np.float32([(0, 0), (9, 0), (9, 9)])
    d = sc.Detection("a", 1, p)
    p += 100
    assert d.box == (0, 0, 9, 9)
    twins = [copy.copy(d), copy.deepcopy(d), pickle.loads(pickle.dumps(d))]
    assert all(t.to_dict() == d.to_dict() and t != d for t in twins) and len({d, d, *twins}) == 4


def test_suppress_thousands_quickly():
    """예전에는 3000개에 13초가 걸렸어요."""
    rng = np.random.default_rng(0)
    many = [sc.Detection.from_box("a", rng.random(), (*rng.uniform(0, 1900, 2), 20, 20)) for _ in range(3000)]
    start = time.perf_counter()
    kept = sc.suppress(many, 0.3)
    assert time.perf_counter() - start < 4 and 1500 < len(kept) < 3000
    few = many[:150]
    slow = []
    for d in sorted(few, key=lambda d: -d.score):
        if not any(d.iou(k) > 0.01 for k in slow):
            slow.append(d)
    assert sc.suppress(few, 0.01) == slow and sc.suppress([]) == []


@pytest.mark.parametrize("dtype", ["<u2", ">u2"])
def test_16_bit_is_the_same_in_any_byte_order(dtype, tmp_path):
    deep = (np.arange(20).reshape(4, 5) * 3000).astype(dtype)
    expect = (np.arange(20).reshape(4, 5) * 3000) >> 8
    assert (sc.as_bgr(deep)[..., 0] == expect).all()
    path = tmp_path / "deep.png"
    path.write_bytes(cv2.imencode(".png", deep.astype(np.uint16))[1].tobytes())
    assert (sc.read(path)[..., 0] == expect).all()


@pytest.mark.parametrize("empty", [np.nan, np.inf, -np.inf])
def test_empty_px_of_a_depth_camera_do_not_change_the_scale(empty):
    """예전에는 0~1 그림에 inf가 하나만 있어도 0~255로 봐서 새까맣게 나왔어요."""
    a = np.full((4, 5), 100 / 255, np.float16)
    a[0, 0] = empty
    assert (sc.as_bgr(a)[1:] == 100).all() and sc.as_bgr(a)[0, 0, 0] == (255 if empty == np.inf else 0)


@pytest.mark.parametrize("bad, why", [(np.zeros((3, 40, 50)), "transpose"), (np.zeros((1, 40, 50)), "transpose"), (np.zeros((2, 40, 50, 3)), "한 장씩"),
                                      ([[1, 2], [3]], "길이"), ("a\0b.png", "읽을 수 없"), ("", "읽을 수 없")])
def test_common_mistakes_get_a_hint(bad, why):
    with pytest.raises(sc.ImageError, match=why):
        sc.as_bgr(bad)


def test_clear_parts_are_white_in_files_too(tmp_path):
    """예전에는 배열과 PIL만 흰색이고, 같은 그림을 파일로 주면 투명한 곳에 숨은 색(대개 검정)이 나왔어요."""
    a = np.zeros((20, 30, 4), np.uint8)
    a[5:15, 5:20] = (10, 200, 30, 255)
    for ext, options in ((".png", []), (".webp", [cv2.IMWRITE_WEBP_QUALITY, 101])):
        path = tmp_path / ("a" + ext)
        path.write_bytes(cv2.imencode(ext, a, options)[1].tobytes())
        assert (sc.read(path) == sc.as_bgr(a)).all() and tuple(sc.read(path)[0, 0]) == (255, 255, 255)


def _exif(orientation):
    return b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0" + struct.pack("<HH", orientation, 0) + b"\0\0\0\0"


def test_rotated_phone_photo_is_the_same_from_file_and_pil(tmp_path):
    a = np.zeros((40, 80, 3), np.uint8)
    a[:20, :20] = 255
    jpg, exif = cv2.imencode(".jpg", a)[1].tobytes(), b"Exif\0\0" + _exif(6)
    path = tmp_path / "phone.jpg"
    path.write_bytes(jpg[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + jpg[2:])
    got = sc.read(path)
    assert got.shape == (80, 40, 3) and got[5, 35, 0] > 200 and got[5, 5, 0] < 50
    Image = pytest.importorskip("PIL.Image")
    same = sc.as_bgr(Image.open(path))
    assert same.shape == got.shape and np.abs(same.astype(int) - got).max() < 30
    noise = cv2.imencode(".jpg", np.random.default_rng(0).integers(0, 255, (300, 300, 3), np.uint8))[1].tobytes()
    (tmp_path / "cut.jpg").write_bytes(noise[:len(noise) // 2])
    with Image.open(tmp_path / "cut.jpg") as cut, pytest.raises(sc.ImageError, match="깨진"):
        sc.as_bgr(cut)


def test_pil_16_bit_is_not_cut_at_255():
    Image = pytest.importorskip("PIL.Image")
    assert (sc.as_bgr(Image.fromarray(np.full((4, 5), 0x4000, np.uint16))) == 0x40).all()


def test_huge_pictures_are_refused(tmp_path):
    """1MB도 안 되는 파일이 풀면 1.2GB. OpenCV의 한도(2^30 px)를 넘어서 풀기 전에 멈춰요."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    (tmp_path / "bomb.png").write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 60000, 20000, 8, 0, 0, 0, 0))
                                        + chunk(b"IDAT", zlib.compress(bytes(10 ** 6))) + chunk(b"IEND", b""))
    (tmp_path / "long.png").write_bytes(cv2.imencode(".png", np.zeros((40000, 2), np.uint8))[1].tobytes())
    for name in ("bomb.png", "long.png"):
        with pytest.raises(sc.ImageError, match="너무 [크큽]"):
            sc.read(tmp_path / name)


def test_write_without_a_name():
    with pytest.raises(sc.ImageError, match="이름"):
        sc.write("", np.zeros((3, 3), np.uint8))


def test_almost_a_full_turn_is_zero():
    d = square(angle=359.997)
    assert "angle=0" in repr(d) and d.to_dict()["angle"] == 0 and square(angle=359.4).to_dict()["angle"] == 359.4
    assert "angle=0" in repr(square(angle=359.6)) and "angle=-30" in repr(square(angle=-30))


def test_repr_does_not_print_the_picture():
    sample = sc.datasets.load("shapes")
    frame = next(sc.Pipeline("color").run([np.zeros((50, 50, 3), np.uint8)]))
    assert "array" not in repr(sample) + repr(frame) and "960x720" in repr(sample)
