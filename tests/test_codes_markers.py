"""QR, 바코드, 마커: 정답을 아는 그림으로 읽기, 자리, 자세를 확인하고, 없는 것을 말하지 않는지 봐요."""
import json

import cv2
import numpy as np
import pytest

import spotcv as sc
import scenes
from spotcv.detectors import codes, markers
from spotcv.detectors.codes import CodeDetector, make_qr
from spotcv.detectors.markers import MarkerDetector, make_marker

LEFT = "0001101 0011001 0010011 0111101 0100011 0110001 0101111 0111011 0110111 0001011".split()
PARITY = "LLLLLL LLGLGG LLGGLG LLGGGL LGLLGG LGGLLG LGGGLL LGLGLG LGLGGL LGGLGL".split()


def make_ean(digits, module=6, height=400):
    """검산 숫자를 뺀 12자리나 7자리로 바코드를 그려요. (전체 글, 그림, 막대 부분의 네 꼭짓점)"""
    check = -sum(int(c) * (3 if i % 2 == 0 else 1) for i, c in enumerate(reversed(digits))) % 10
    text = digits + str(check)
    flip = lambda bits: bits.translate(str.maketrans("01", "10"))
    half = 6 if len(text) == 13 else 4
    body, parity = (text[1:], PARITY[int(text[0])]) if half == 6 else (text, "LLLL")
    left = "".join(LEFT[int(c)] if p == "L" else flip(LEFT[int(c)])[::-1] for c, p in zip(body, parity))
    bits = "101" + left + "01010" + "".join(flip(LEFT[int(c)]) for c in body[half:]) + "101"
    row = np.array([255 - 255 * int(b) for b in "0" * 11 + bits + "0" * 9], np.uint8)
    image = cv2.copyMakeBorder(np.kron(row, np.ones((height, module), np.uint8)), 20, 20, 0, 0, cv2.BORDER_CONSTANT, value=255)
    x0, x1 = 11 * module - 0.5, (11 + len(bits)) * module - 0.5
    return text, image, np.array([(x0, 19.5), (x1, 19.5), (x1, height + 19.5), (x0, height + 19.5)])


def scene(items, kind="wood", size=(960, 720), seed=3, **cam):
    """items: [(회색조 그림, 놓는 변환을 만들 값)]"""
    image, maps = scenes.background(kind, seed, size), []
    for picture, place in items:
        thing = scenes.Thing("", cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR), np.full(picture.shape, 255, np.uint8))
        M = scenes.placement(thing, **place)
        image = scenes.put(image, thing, M, shadow=size[0] < 2000)      # 큰 그림의 그림자는 그리는 데 오래 걸려요.
        maps.append(M)
    return scenes.camera(image, seed, **cam), maps


def corner_error(polygon, M, corners):
    truth = cv2.perspectiveTransform(np.asarray(corners, float)[None], M)[0]
    return np.linalg.norm(polygon - truth, axis=1).max()


def qr_corners(picture):
    """make_qr 그림에서 여백을 뺀 네 꼭짓점"""
    ys, xs = np.nonzero(picture == 0)
    x0, y0, x1, y1 = xs.min() - .5, ys.min() - .5, xs.max() + .5, ys.max() + .5
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


# ---------------------------------------------------------------- QR
CONDITIONS = {
    "정면": (dict(scale=0.5), {}),
    "회전": (dict(scale=0.4, angle=130), {}),
    "작음": (dict(scale=0.21, angle=20), {}),               # 한 칸이 2.1px
    "큼": (dict(scale=1.4, angle=-60), {}),
    "기울어짐": (dict(scale=0.5, angle=75, tilt=50, tilt_dir=40), {}),
    "어두움": (dict(scale=0.4, angle=10), dict(gain=0.25)),
    "흐림": (dict(scale=0.5, angle=200), dict(blur=2.0)),
    "잡음과 압축": (dict(scale=0.4, angle=45), dict(noise=12, jpeg=40)),
}


@pytest.mark.parametrize("name", CONDITIONS)
def test_qr_conditions(name):
    text = "https://example.com/물건?id=42"
    picture = make_qr(text, 400)
    place, cam = CONDITIONS[name]
    image, (M,) = scene([(picture, dict(center=(470, 350), **place))], **cam)
    before = image.copy()
    found = CodeDetector().detect(image)
    assert [(d.label, d.data["text"], d.kind) for d in found] == [("qr", text, "code")]
    assert corner_error(found[0].polygon, M, qr_corners(picture)) < 2.5
    if not place.get("tilt"):
        assert abs((found[0].angle - place.get("angle", 0) + 180) % 360 - 180) < 1
    assert (image == before).all()


@pytest.mark.parametrize("change", ["inverted", "mirrored"])
def test_qr_inverted_and_mirrored(change):
    picture = make_qr("뒤집힌 코드", 300)
    picture = 255 - picture if change == "inverted" else cv2.flip(picture, 1)
    image, _ = scene([(picture, dict(center=(400, 300), scale=0.6, angle=15))], "white")
    assert [d.data["text"] for d in CodeDetector().detect(image)] == ["뒤집힌 코드"]


def test_several_codes_in_a_large_photo():
    texts = ["하나", "둘 https://example.com/2"]
    items = [(make_qr(t, 480), dict(center=(700 + 1200 * i, 900 + 500 * i), scale=0.4 + 0.9 * i, angle=50 * i)) for i, t in enumerate(texts)]
    items.append((make_ean("880123456789")[1], dict(center=(3200, 700), scale=0.8, angle=-30)))
    image, _ = scene(items, "clutter", (4000, 3000))
    found = {(d.label, d.data["text"]) for d in CodeDetector().detect(image)}
    assert found == {("qr", t) for t in texts} | {("ean13", "8801234567893")}
    # 같은 글이 두 장이면 둘 다 돌려줘요.
    image, _ = scene([(make_qr("같음", 200), dict(center=(x, 300))) for x in (250, 650)])
    assert len(CodeDetector().detect(image)) == 2


@pytest.mark.parametrize("version", [1, 2, 7, 15])
@pytest.mark.parametrize("level", range(4))
def test_grid_decoder_against_opencv_encoder(version, level):
    """규격 표와 오류 복구: OpenCV가 만든 칸을 읽고, 복구 한도 안에서 망가뜨려도 읽어요."""
    options = cv2.QRCodeEncoder_Params()
    options.version, options.correction_level = version, level
    for text in ("0123456789", "HELLO $1.50", "한글과 abc"):
        try:
            dark = cv2.QRCodeEncoder.create(options).encode(text)[2:-2, 2:-2] == 0
        except cv2.error:
            continue        # 이 버전에 들어가지 않는 글
        assert codes._decode_grid(dark) == (text, 0)
        ys, xs = codes._layout(version)[1]
        broken = dark.copy()
        broken[ys[30:38], xs[30:38]] ^= True
        fixed = codes._decode_grid(broken)
        assert fixed[0] == text and fixed[1] > 0
        noise = np.random.default_rng(version).random(dark.shape) < 0.5
        assert codes._decode_grid(dark ^ noise) is None


def test_text_encodings():
    def stream(*parts):
        bits = "".join(f"{value:0{n}b}" for value, n in parts) + "0000"
        bits += "0" * (-len(bits) % 8)
        return [int(bits[i:i + 8], 2) for i in range(0, len(bits), 8)]
    as_bytes = lambda raw: [(4, 4), (len(raw), 8), *((b, 8) for b in raw)]
    for text, charset in (("한글", "utf-8"), ("한글 상자", "cp949"), ("café", "latin-1")):
        assert codes._read_text(stream(*as_bytes(text.encode(charset))), 2) == text
    assert codes._read_text(stream((7, 4), (20, 8), *as_bytes("日本".encode("shift_jis"))), 2) == "日本"
    assert codes._read_text(stream((8, 4), (1, 8), (0xD9F, 13)), 1) == "点"      # 규격 문서의 예
    assert codes._read_text(stream((1, 4), (3, 10), (1023, 10)), 1) is None     # 세 자리 숫자가 아님
    assert codes._read_text([0x4F, 0xF0], 1) is None                            # 길이보다 짧은 자료


def test_undecoded_is_optional():
    picture = make_qr("읽을 수 없는 코드 " * 4, 400)
    side = len(picture)
    picture[side // 3:side * 2 // 3, side // 3:side * 2 // 3] = np.random.default_rng(0).integers(0, 2, (side * 2 // 3 - side // 3,) * 2) * 255
    image, _ = scene([(picture, dict(center=(450, 350), scale=0.9))])
    assert CodeDetector().detect(image) == []
    (d,) = sc.create("code", undecoded=True).detect(image)
    assert d.data["text"] is None and d.score <= 0.5


# ---------------------------------------------------------------- 바코드
@pytest.mark.parametrize("digits, label", [("880123456789", "ean13"), ("978020137962", "ean13"), ("1234567", "ean8"), ("012345678901", "upca")])
def test_barcodes(digits, label):
    text, picture, corners = make_ean(digits)
    text = text[1:] if label == "upca" else text
    for angle, cam in ((0, {}), (57, dict(gain=0.4)), (180, dict(noise=8, jpeg=50))):
        image, (M,) = scene([(picture, dict(center=(480, 360), scale=0.5, angle=angle))], **cam)
        (d,) = CodeDetector().detect(image)
        assert (d.label, d.data["text"]) == (label, text)
        assert abs((d.angle - angle + 180) % 360 - 180) < 3
        assert corner_error(d.polygon, M, corners) < 15


def test_ean13_is_not_read_as_the_ean8_inside_it():
    # 0123456789012의 한가운데 34567890은 검산까지 맞는 EAN-8이에요. 오른쪽이 가려지면 아무 말도 안 해야 해요.
    picture = make_ean("012345678901")[1]
    picture[:, (11 + 80) * 6:] = 255
    image, _ = scene([(picture, dict(center=(480, 360), scale=0.5))])
    assert CodeDetector().detect(image) == []


def test_barcode_with_wrong_check_digit_is_ignored():
    wrong = make_ean("880123456789")[1]
    n = 6                                       # 마지막 숫자 3(1000010)을 5(1001110)로 바꿔요.
    x = (11 + 95 - 3 - 7) * n
    wrong[20:-20, x:x + 7 * n] = np.kron([0, 255, 255, 0, 0, 0, 255], np.ones(n))
    image, _ = scene([(wrong, dict(center=(480, 360), scale=0.5))])
    assert CodeDetector().detect(image) == []


# ---------------------------------------------------------------- 마커
@pytest.mark.parametrize("dictionary", ["4x4_50", "6x6_250", "apriltag_36h11", "aruco_original"])
def test_marker_id_place_and_angle(dictionary):
    for i, (name, (place, cam)) in enumerate(CONDITIONS.items()):
        if name in ("정면", "회전", "작음", "흐림"):
            continue
        picture = make_marker(5 + i, dictionary, 400)
        image, (M,) = scene([(picture, dict(center=(470, 350), **place))], seed=i, **cam)
        for detector in (MarkerDetector(dictionary), MarkerDetector("auto")):
            (d,) = detector.detect(image)
            assert (d.label, d.data["id"], d.kind) == (str(5 + i), 5 + i, "marker")
            assert d.data["dictionary"] == dictionary
            assert corner_error(d.polygon, M, qr_corners(picture)) < 1
            if not place.get("tilt"):
                assert abs((d.angle - place.get("angle", 0) + 180) % 360 - 180) < 0.5


def card(number, dictionary, margin, cell=12):
    """(여백이 margin칸인 마커 카드, 마커의 네 꼭짓점)"""
    cells = markers._cells(markers._dictionary(dictionary)[1], number)
    lo, hi = margin * cell - 0.5, (margin + len(cells)) * cell - 0.5
    picture = np.kron(cv2.copyMakeBorder(cells, *[margin] * 4, cv2.BORDER_CONSTANT, value=255), np.ones((cell, cell), np.uint8))
    return picture, [(lo, lo), (hi, lo), (hi, hi), (lo, hi)]


@pytest.mark.parametrize("dictionary", ["4x4_50", "6x6_250", "7x7_250", "aruco_original", "apriltag_36h11"])
def test_no_marker_is_skipped_whatever_the_margin(dictionary):
    # OpenCV는 카드의 테두리와 마커를 한 묶음으로 보거나, 겹친 후보를 세다가 멀쩡한 마커를 건너뛰곤 했어요. 버전마다 다른 마커를 놓쳤어요.
    for seed in range(2):
        rng = np.random.default_rng([seed, 5])
        numbers, cards, items = rng.permutation(50)[:12], [], []
        for k, number in enumerate(numbers):
            picture, corners = card(int(number), dictionary, 1 + k % 4)
            cards.append(corners)
            items.append((picture, dict(center=(180 + 305 * (k % 4), 160 + 310 * (k // 4)), scale=rng.uniform(0.7, 1) * 220 / len(picture), angle=rng.uniform(0, 360),
                                        tilt=rng.uniform(0, 45), tilt_dir=rng.uniform(0, 360))))
        image, maps = scene(items, ("dark", "clutter")[seed], (1280, 960), seed)
        found = {d.data["id"]: d for d in MarkerDetector(dictionary).detect(image)}
        assert sorted(found) == sorted(numbers)
        assert max(corner_error(found[n].polygon, M, c) for n, M, c in zip(numbers, maps, cards)) < 2


@pytest.mark.parametrize("dictionary", ["4x4_50", "apriltag_36h11"])
def test_close_and_large_markers(dictionary):
    cells = [markers._cells(markers._dictionary(dictionary)[1], i) for i in range(20)]
    padded = [cv2.copyMakeBorder(c, 0, 1, 0, 1, cv2.BORDER_CONSTANT, value=255) for c in cells]        # 사이가 한 칸뿐인 마커 20개
    board = np.vstack([np.hstack(padded[i:i + 5]) for i in range(0, 20, 5)])
    board = np.kron(cv2.copyMakeBorder(board, 1, 0, 1, 0, cv2.BORDER_CONSTANT, value=255), np.ones((12, 12), np.uint8))
    image, _ = scene([(board, dict(center=(480, 360), scale=640 / max(board.shape), angle=8, tilt=30))])
    assert sorted(int(d.label) for d in MarkerDetector(dictionary).detect(image)) == list(range(20))
    for margin in (1, 2):
        picture, corners = card(11, dictionary, margin, 64)
        image, (M,) = scene([(picture, dict(center=(480, 360), scale=690 / len(picture), angle=3))])        # 화면을 꽉 채운 마커
        (d,) = MarkerDetector(dictionary).detect(image)
        assert d.label == "11" and corner_error(d.polygon, M, corners) < 0.3


def test_small_and_blurred_markers():
    for place, cam in ((dict(scale=0.09, angle=30), {}), (dict(scale=0.25, angle=70), dict(blur=1.5))):
        image, _ = scene([(make_marker(17, side=400), dict(center=(470, 350), **place))], "dark", **cam)
        assert [d.label for d in MarkerDetector().detect(image)] == ["17"]


@pytest.mark.parametrize("turn", [(0.1, 0.05, 0.3), (0.7, 0.0, -1.0), (-0.3, 0.8, 2.0), (0.5, -0.5, 0.0)])
def test_pose_against_projected_truth(turn):
    K = np.array([[900.0, 0, 640], [0, 905.0, 360], [0, 0, 1]])
    size, place = 0.06, np.array([0.05, -0.03, 0.5])
    # 마커의 y는 위, z는 앞면 바깥(카메라 쪽)이라, 정면으로 볼 때 x축으로 반 바퀴 돈 것과 같아요.
    R = cv2.Rodrigues(np.array([np.pi, 0, 0]))[0] @ cv2.Rodrigues(np.float64(turn))[0]
    picture = make_marker(23, "5x5_100", 540)
    (x0, y0), _, (x1, y1), _ = qr_corners(picture)
    to_plane = np.array([[size / (x1 - x0), 0, -size * (x0 + x1) / 2 / (x1 - x0)], [0, -size / (y1 - y0), size * (y0 + y1) / 2 / (y1 - y0)], [0, 0, 1]])
    M = K @ np.column_stack([R[:, 0], R[:, 1], place]) @ to_plane
    thing = scenes.Thing("", cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR), np.full(picture.shape, 255, np.uint8))
    image = scenes.camera(scenes.put(scenes.background("wood", 1, (1280, 720)), thing, M / M[2, 2], shadow=False), 1)

    class Camera:
        matrix, distortion = K, np.zeros((1, 5))

    for camera in (K, (900, 905, 640, 360), Camera()):
        (d,) = MarkerDetector("5x5_100", size=size, camera=camera).detect(image)
        assert np.linalg.norm(np.subtract(d.data["position"], place)) < 0.003            # 50cm에서 3mm
        assert d.data["distance"] == pytest.approx(np.linalg.norm(place), abs=0.003)
        off = cv2.Rodrigues(np.array(d.data["rotation"]))[0].T @ R
        assert np.degrees(np.linalg.norm(cv2.Rodrigues(off)[0])) < 2
    sc.Detection.from_dict(json.loads(json.dumps(d.to_dict())))


def test_marker_options_are_checked():
    for bad in (dict(dictionary="9x9_10"), dict(size=0.05), dict(camera=np.eye(3)), dict(size=0, camera=(900, 900, 1, 1)), dict(size=1, camera=(1, 2, 3))):
        with pytest.raises(ValueError):
            MarkerDetector(**bad)
    assert MarkerDetector("DICT_4X4_50").detect(np.full((40, 40), 255, np.uint8)) == []
    for bad in (dict(id=50), dict(id=-1), dict(id=1, side=10), dict(id=1, dictionary="auto")):
        with pytest.raises(ValueError):
            make_marker(**bad)
    for bad in (("",), ("x" * 5000,), ("글", 20)):
        with pytest.raises(ValueError):
            make_qr(*bad)


@pytest.mark.parametrize("side", [120, 333, 400])
def test_printables_have_the_asked_size_and_read_back(side):
    qr, marker = make_qr("크기", side), make_marker(3, "apriltag_36h11", side)
    assert qr.shape == marker.shape == (side, side) and qr.dtype == marker.dtype == np.uint8
    assert CodeDetector().detect(qr)[0].data["text"] == "크기"
    assert MarkerDetector("36h11").detect(marker)[0].label == "3"


# ---------------------------------------------------------------- 없을 때
def test_nothing_is_reported_in_empty_scenes():
    detectors = CodeDetector(), MarkerDetector("auto")
    for kind in ("clutter", "blobs", "wood", "white"):
        for seed in range(2):
            image = scenes.empty_scene(kind, seed)
            assert [d for detector in detectors for d in detector.detect(image)] == []


@pytest.mark.parametrize("shape", [(1, 1), (1, 500), (500, 2), (20, 20), (64, 64, 4), (200, 300)])
def test_odd_images_do_not_crash(shape):
    image = np.random.default_rng(0).integers(0, 256, shape, np.uint8)
    for detector in (CodeDetector(undecoded=True), MarkerDetector("auto")):
        assert detector.detect(image) == [] and detector.detect(np.zeros(shape, np.uint8)) == []


def test_marker_and_qr_do_not_confuse_each_other():
    image, _ = scene([(make_qr("큐알", 300), dict(center=(250, 350))), (make_marker(7, side=300), dict(center=(700, 350)))])
    assert [d.data["text"] for d in CodeDetector().detect(image)] == ["큐알"]
    assert [d.label for d in MarkerDetector("auto").detect(image)] == ["7"]
    assert markers.LEAST_MATCH < MarkerDetector().detect(image)[0].score
