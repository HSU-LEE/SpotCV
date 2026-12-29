"""입력(sources), 그리기(draw), 명령(cli)."""
import importlib
import io
import json
import os
import subprocess
import sys
import time
import types
import unicodedata
import warnings
from pathlib import Path

import cv2
import numpy as np
import pytest

import spotcv
from spotcv import SpotCVError, Detection, Detector, ImageError, StoreError, registry
from spotcv.cli import main
from spotcv.drawing import color_of, draw
from spotcv.sources import Source, SourceError, open_source

cli, draw_module, sources = (importlib.import_module("spotcv." + n) for n in ("cli", "drawing", "sources"))
ROOT = Path(__file__).resolve().parents[1]


def flat(value, h=48, w=64):
    return np.full((h, w, 3), value, np.uint8)


def video(path, values=(0, 60, 120, 180, 240), fps=10):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    assert out.isOpened()
    for v in values:
        out.write(flat(v))
    out.release()
    return path


class FakeCapture:
    """cv2.VideoCapture 대신. frames에서 하나씩 줘요(None은 읽기 실패)."""
    def __init__(self, frames, opened=True):
        self.frames, self.opened, self.released, self.settings = list(frames), opened, False, {}

    def __call__(self, *args):
        self.args = args
        return self

    def isOpened(self): return self.opened
    def set(self, key, value): self.settings[key] = value
    def get(self, key): return 0.0
    def release(self): self.released = True
    def getBackendName(self): return "FAKE"

    def read(self):
        frame = self.frames.pop(0) if self.frames else None
        return frame is not None, frame


# ---------------------------------------------------------------- sources: 사진
def test_folder_is_read_in_natural_order_and_skips_other_files(tmp_path):
    for name, v in (("shot10.png", 100), ("shot2.png", 20), ("Shot1.PNG", 10), (".hidden.png", 1)):
        spotcv.write(tmp_path / name, flat(v))
    (tmp_path / "memo.txt").write_text("x")
    with open_source(tmp_path) as source:
        assert not source.live
        got = [(Path(source.name).name, round(source.time, 3), int(f[0, 0, 0])) for f in source]
        assert got == [("Shot1.PNG", 0, 10), ("shot2.png", 0.1, 20), ("shot10.png", 0.2, 100)]
        assert source.read() is None


def test_one_picture_and_glob_and_list_of_paths(tmp_path):
    a, b = (spotcv.write(tmp_path / "한글" / n, flat(v)) for n, v in (("a.png", 5), ("b.bmp", 9)))
    source = open_source(str(a))
    assert source.read()[0, 0, 0] == 5 and source.name == str(a) and source.read() is None
    assert [int(f[0, 0, 0]) for f in open_source(str(tmp_path / "한글" / "*.bmp"))] == [9]
    assert [int(f[0, 0, 0]) for f in open_source(str(tmp_path / "**" / "*.*"))] == [5, 9]
    assert [int(f[0, 0, 0]) for f in open_source([b, str(a)])] == [9, 5]       # 준 차례 그대로


def test_name_with_brackets_is_a_file_not_a_pattern(tmp_path):
    path = spotcv.write(tmp_path / "cup[1].png", flat(7))
    assert open_source(path).read()[0, 0, 0] == 7


def test_corrupt_picture_in_a_folder_is_skipped_with_a_warning(tmp_path):
    spotcv.write(tmp_path / "1.png", flat(1))
    (tmp_path / "2.png").write_bytes(b"not a picture")
    (tmp_path / "3.jpg").write_bytes(b"")
    spotcv.write(tmp_path / "4.png", flat(4))
    with pytest.warns(RuntimeWarning, match="건너뛰") as seen:
        assert [int(f[0, 0, 0]) for f in open_source(tmp_path)] == [1, 4]
    assert len(seen) == 2


def test_only_corrupt_pictures_is_an_error_not_silence(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"nope")
    with pytest.raises(ImageError, match="bad.png"):
        open_source(bad).read()
    (tmp_path / "worse.png").write_bytes(b"nope")
    with pytest.warns(RuntimeWarning), pytest.raises(ImageError):
        list(open_source(tmp_path))


@pytest.mark.parametrize("what", ["no/such.png", "no/such.mp4", "no/*.png", "", None, 1.5, True, b"a.png", -1, {"a": 1}])
def test_what_cannot_be_opened_says_so_in_korean(what):
    with pytest.raises(SpotCVError) as e:
        open_source(what)
    assert any("가" <= ch <= "힣" for ch in str(e.value))


def test_empty_folder_is_an_error(tmp_path):
    with pytest.raises(SourceError, match="사진이 없습니다"):
        open_source(tmp_path)


# ---------------------------------------------------------------- sources: 영상, 카메라, 배열
def test_video_gives_every_frame_with_time_and_numbered_names(tmp_path):
    path = video(tmp_path / "v.avi")
    with open_source(path) as source:
        assert not source.live
        seen = [(source.name, round(source.time, 3), int(f.mean())) for f in source]
    assert [n for n, _, _ in seen] == [f"{path}#{i}" for i in range(1, 6)]
    assert [t for _, t, _ in seen] == pytest.approx([0, 0.1, 0.2, 0.3, 0.4], abs=1e-3)
    assert [v for _, _, v in seen] == pytest.approx([0, 60, 120, 180, 240], abs=4)


def test_unreadable_video_is_an_error(tmp_path):
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"hello" * 100)
    with pytest.raises(SourceError, match="영상"):
        open_source(path)


def test_video_that_opens_but_has_no_frame_is_an_error(tmp_path, monkeypatch):
    path = tmp_path / "empty.mp4"
    path.write_bytes(b"x")
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture([]))
    with pytest.raises(SourceError, match="한 장도"):
        open_source(path).read()


def test_camera_asks_for_size_survives_a_dropped_frame_and_reports_unplugging(monkeypatch):
    monkeypatch.setattr(sources, "WARM_UP_SEC", 0)
    monkeypatch.setattr(sources, "GIVE_UP_SEC", 0.05)
    fake = FakeCapture([flat(1), None, flat(2)])
    monkeypatch.setattr(cv2, "VideoCapture", fake)
    source = open_source("0", size=(800, 600))
    assert fake.args == (0,) and source.live
    assert (fake.settings[cv2.CAP_PROP_FRAME_WIDTH], fake.settings[cv2.CAP_PROP_FRAME_HEIGHT]) == (800, 600)
    assert source.read()[0, 0, 0] == 1
    first = source.time
    assert source.read()[0, 0, 0] == 2
    assert source.name == "camera0#2" and source.time >= first
    with pytest.raises(SourceError, match="끊"):
        source.read()
    source.close()
    assert fake.released and source.read() is None


def test_missing_camera(monkeypatch):
    fake = FakeCapture([], opened=False)
    monkeypatch.setattr(cv2, "VideoCapture", fake)
    with pytest.raises(SourceError, match="카메라 7번"):
        open_source(7)
    assert fake.released


def test_stream_url_goes_to_opencv_and_just_ends(monkeypatch):
    fake = FakeCapture([flat(1)])
    monkeypatch.setattr(cv2, "VideoCapture", fake)
    source = open_source("rtsp://cam/1")
    assert fake.args[0] == "rtsp://cam/1" and source.live
    assert len(list(source)) == 1 and fake.released


def test_url_password_is_not_in_names_or_errors(monkeypatch):
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture([flat(1)]))
    source = open_source("rtsp://me:secret@cam/1")
    source.read()
    assert "secret" not in source.name and "cam/1" in source.name
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture([], opened=False))
    with pytest.raises(SourceError) as e:
        open_source("rtsp://me:secret@cam/1")
    assert "secret" not in str(e.value)


def test_picamera2_missing_and_present(monkeypatch):
    monkeypatch.setitem(sys.modules, "picamera2", None)
    with pytest.raises(SourceError, match="picamera2"):
        open_source("picamera2")

    class Picamera2:
        log = []
        def create_video_configuration(self, main): return main
        def configure(self, main): self.log.append(main["size"])
        def start(self): self.log.append("start")
        def capture_array(self): return flat(3)
        def stop(self): self.log.append("stop")
        def close(self): self.log.append("close")
    monkeypatch.setitem(sys.modules, "picamera2", types.SimpleNamespace(Picamera2=Picamera2))
    monkeypatch.setattr(sources, "WARM_UP_SEC", 0)
    with open_source("picamera2", size=(320, 240)) as source:
        assert source.live and source.read()[0, 0, 0] == 3
    assert Picamera2.log == [(320, 240), "start", "stop", "close"]


def test_iterables_of_arrays_single_array_and_existing_source():
    source = open_source(flat(i) for i in range(3))
    assert [int(f[0, 0, 0]) for f in source] == [0, 1, 2]
    gray = [np.full((5, 6), 9, np.uint8)]
    assert open_source(gray).read().shape == (5, 6, 3)
    assert len(list(open_source(flat(1)))) == 1                                 # 사진 한 장. 줄마다 나누지 않아요.
    assert len(list(open_source(np.zeros((4, 5, 6, 3), np.uint8)))) == 4        # 사진 묶음
    assert open_source(source) is source

    class Robot(Source):
        def read(self): return None
    assert list(open_source(Robot())) == []


def test_arrays_have_no_clock_unless_fps_is_given(tmp_path, monkeypatch):
    source = open_source([flat(1)] * 3)
    assert [source.time for _ in source] == [None] * 3
    paths = [spotcv.write(tmp_path / f"{i}.png", flat(i)) for i in range(3)]
    for what in ([flat(1)] * 3, (flat(i) for i in range(3)), np.zeros((3, 5, 6, 3), np.uint8), tmp_path, paths, video(tmp_path / "v.avi", (0, 9, 99))):
        source = open_source(what, fps=4)
        assert [source.time for _ in source] == [0, 0.25, 0.5]
    for bad in (0, -1, float("nan")):
        with pytest.raises(ValueError, match="fps"):
            open_source([flat(1)], fps=bad)
    fake = FakeCapture([flat(1)])
    monkeypatch.setattr(cv2, "VideoCapture", fake)
    for live in (0, "0", "picamera2", "rtsp://cam/1"):
        with pytest.raises(ValueError, match="실제 시계"):
            open_source(live, fps=30)
    with pytest.raises(ValueError, match="처음 열 때"):
        open_source(source, fps=30)


def test_which_picture_in_a_list_is_bad():
    source = open_source(iter([flat(1), None, flat(2)]))
    assert source.read() is not None
    with pytest.raises(ImageError, match="2번째 그림.*None"):
        source.read()
    assert open_source(x for x in []).read() is None and open_source([]).read() is None


def test_broken_video_says_how_much_was_read(tmp_path, monkeypatch):
    path = video(tmp_path / "한글 영상.avi", range(0, 250, 5))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(list(open_source(path))) == 50
    class Cut(FakeCapture):
        def get(self, key): return 50.0 if key == cv2.CAP_PROP_FRAME_COUNT else 0.0
    monkeypatch.setattr(cv2, "VideoCapture", Cut([flat(1)] * 20))
    source = open_source(path)
    with pytest.warns(RuntimeWarning, match="50장 가운데 20장") as seen:
        assert len(list(source)) == 20 and source.read() is None
    assert len(seen) == 1


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="이런 이름은 리눅스에만 있어요")
def test_video_name_that_is_not_utf8_is_an_error_not_a_crash(tmp_path):
    path = os.fsencode(video(tmp_path / "a.avi"))
    os.rename(path, path[:-5] + b"\xb0\xa1.avi")
    with pytest.raises(SourceError, match="UTF-8"):
        open_source(os.fsdecode(path[:-5] + b"\xb0\xa1.avi"))


def test_iteration_is_lazy():
    def endless():
        while True:
            yield flat(1)
    assert next(open_source(endless())).shape == (48, 64, 3)


# ---------------------------------------------------------------- draw
def box(label="red", score=0.9, at=(100, 100, 80, 60), **more):
    return Detection.from_box(label, score, at, **more)


def test_draw_returns_a_new_picture_and_marks_the_outline():
    image = flat(128, 300, 400)
    before = image.copy()
    out = draw(image, [box()], labels=False)
    assert (image == before).all() and out.shape == image.shape and out.dtype == np.uint8
    color = np.array(color_of("red"))
    assert np.abs(out[130, 100].astype(int) - color).max() < 40         # 왼쪽 변
    assert np.abs(out[130, 140].astype(int) - color).max() < 40         # 한가운데
    assert (out[115, 115] == 128).all() and (out[20, 20] == 128).all()  # 안과 밖은 그대로
    assert (draw(np.zeros((30, 30)), []) == 0).all()                    # 회색조도 BGR로


def test_colors_are_stable_and_distinct(monkeypatch):
    monkeypatch.setattr(draw_module, "_slots", {})
    code = "from spotcv.drawing import color_of; print(color_of('컵'))"      # 다른 실행에서도 같은 색
    env = dict(os.environ, PYTHONHASHSEED="77", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True).stdout.strip() == str(color_of("컵"))
    names = ["컵", "red", "blue", "circle", "빨간 컵", "가위", "QRCODE", "motion"]
    for colors in ([color_of(n) for n in names], [color_of(i) for i in range(1, 9)]):
        assert min(np.abs(np.subtract(a, b)).max() for i, a in enumerate(colors) for b in colors[:i]) > 50
    assert [color_of(n) for n in names] == [color_of(n) for n in reversed(names)][::-1]
    assert len({color_of(f"thing {i}") for i in range(100)}) == len(draw_module.PALETTE)       # 색보다 이름이 많아도 돼요.


def test_same_id_same_color_whatever_the_label():
    a, b = draw(flat(0, 300, 400), [box("a", id=3)], labels=False), draw(flat(0, 300, 400), [box("b", id=3)], labels=False)
    assert (a == b).all()


@pytest.mark.parametrize("background", [0, 128, 255])
def test_label_is_readable_on_any_background(background):
    out = draw(flat(background, 300, 400), [box("cup")])
    tag = out[60:98, 100:180].reshape(-1, 3).astype(int)
    luma = tag @ [0.114, 0.587, 0.299]
    assert luma.max() - luma.min() > 100
    assert (out[:60] == background).all()


def test_sizes_scale_with_the_picture():
    def tag_height(side):
        out = draw(flat(0, side, side), [box("cup", at=(side // 4, side // 2, side // 4, side // 4))])
        return side // 2 - np.flatnonzero(out.any(axis=(1, 2)))[0]
    assert tag_height(3200) > 3 * tag_height(640) > 30
    thin, thick = (draw(flat(0, 300, 300), [box()], labels=False, thickness=t).any(axis=2).sum() for t in (1, 9))
    assert thick > 2 * thin


def test_polygons_partly_or_far_outside_and_tiny_pictures():
    for at in ((-50, -40, 100, 80), (380, 280, 1000, 1000), (-1e7, -1e7, 2e7, 2e7), (1e5, 1e5, 10, 10), (5, 5, 0, 0)):
        assert draw(flat(9, 300, 400), [box(at=at)]).shape == (300, 400, 3)
    assert draw(flat(9, 1, 1), [box("긴 이름" * 20)]).shape == (1, 1, 3)
    out = draw(flat(0, 300, 400), [box("cup", at=(-50, -40, 100, 80))])
    assert out[45:75, :60].any()                                        # 위에 자리가 없으면 아래에 이름


def test_overlapping_labels_do_not_cover_each_other():
    one = draw(flat(0, 300, 400), [box("aaaa")])
    two = draw(flat(0, 300, 400), [box("aaaa"), box("bbbb")])
    tag = np.s_[70:96, 102:150]
    assert (one[tag] == two[tag]).mean() > 0.95


def test_tracks_are_drawn_from_their_detection():
    d = box("cup")
    seen = types.SimpleNamespace(id=4, label="cup", detection=d, visible=True, steady=True)
    lost = types.SimpleNamespace(id=4, label="cup", detection=d, visible=False, steady=True)
    image = flat(0, 300, 400)
    assert (draw(image, [seen]) == draw(image, [box("cup", id=4)])).all()
    assert draw(image, [lost]).sum() < draw(image, [seen]).sum()        # 지금 안 보이는 것은 흐리게
    assert d.id is None


def test_korean_label_without_a_font_uses_a_number_and_says_so(monkeypatch):
    monkeypatch.setattr(draw_module, "_font", lambda px: None)
    monkeypatch.setattr(draw_module, "_numbers", {})
    drawn = []
    real = cv2.putText
    monkeypatch.setattr(cv2, "putText", lambda img, text, *a, **k: drawn.append(text) or real(img, text, *a, **k))
    with pytest.warns(RuntimeWarning, match="글꼴이 없어") as seen:
        draw(flat(0, 300, 400), [box("빨간 cup")])
        draw(flat(0, 300, 400), [box("컵"), box("빨간 cup"), box("plain")])
    assert set(drawn) == {"[1] cup 0.90", "[2] 0.90", "plain 0.90"}
    assert len(seen) == 2 and "[1]로 그려요: 빨간 cup" in str(seen[0].message)             # 이름마다 한 번만 알려요.


def test_korean_label_with_a_system_font():
    if draw_module._font(20) is None:
        pytest.skip("PIL이나 한글 글꼴이 없음")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        one, other = (draw(flat(0, 300, 400), [box(t)]) for t in ("가위", "나비"))
        apart = draw(flat(0, 300, 400), [box(unicodedata.normalize("NFD", "가위"), id=1)])     # 맥의 파일 이름은 자모가 풀려 있어요.
        assert (apart == draw(flat(0, 300, 400), [box("가위", id=1)])).all()
    assert (one[60:98, 100:180] != other[60:98, 100:180]).any()


def test_thousands_of_labels_are_drawn_quickly():
    rng = np.random.default_rng(0)
    many = [box(f"l{i % 7}", 0.5, (*rng.uniform(0, 1900, 2), 20, 20)) for i in range(2500)]
    start = time.perf_counter()
    draw(flat(0, 1080, 1920), many)
    assert time.perf_counter() - start < 3          # 예전에는 개수의 제곱으로 늘었어요.


def test_odd_values_never_crash_draw():
    big = Detection("a\udcb0\n😀", 1, [(-1e30, -1e30), (1e30, 0), (0, 1e30)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for image in (flat(9), flat(9, 1, 1), flat(9, 2, 3000)):
            for thickness in (None, 0, -5, 10 ** 9):
                assert draw(image, [big, box("", at=(0, 0, 0, 0))], thickness=thickness).shape == image.shape


# ---------------------------------------------------------------- cli
@pytest.fixture
def bright(monkeypatch):
    """밝은 화면이면 상자 하나를 찾는 인식기"""
    class Bright(Detector):
        def __init__(self, least=100, names=("밝음",), fast=False):
            if least < 0:
                raise ValueError("least는 0 이상이어야 해요")
            self.least, self.names = least, names

        def _detect(self, bgr):
            return [Detection.from_box(n, 0.9, (5, 5, 20, 20), data={"text": "안녕"}) for n in self.names if bgr.mean() >= self.least]
    monkeypatch.setattr(registry, "_known", {})
    registry.register("bright")(Bright)
    monkeypatch.setattr(cli, "_load_detectors", lambda: None)


@pytest.fixture
def tracker(monkeypatch):
    class Tracker:
        def __init__(self): self.calls = []

        def update(self, detections, image=None, now=None):
            assert image is not None and now is not None
            self.calls.append(now)
            return [types.SimpleNamespace(id=7, label=d.label, detection=d, visible=v, steady=True, velocity=(np.float32(1.5), -2)) for d in detections for v in (True, False)]
    monkeypatch.setitem(sys.modules, "spotcv.track", types.SimpleNamespace(Tracker=Tracker))


@pytest.fixture
def store(monkeypatch, tmp_path):
    """진짜 등록 자료 대신 이름만 파일에 적는 Recognizer"""
    class Recognizer(Detector):
        def __init__(self): self.labels, self.learned = [], []

        def learn(self, label, images, box=None, polygon=None, mask=None, background=None):
            Recognizer.last = dict(label=label, images=images, box=box, background=background)
            self.labels.append(label)
            return len(images)

        def forget(self, label): self.labels.remove(label)
        def _detect(self, bgr): return [Detection.from_box(n, 0.8, (1, 1, 9, 9), kind="object") for n in self.labels]

        def save(self, folder):
            Path(folder).mkdir(exist_ok=True)
            (Path(folder) / "spotcv.json").write_text(json.dumps(self.labels), encoding="utf-8")

        @classmethod
        def load(cls, folder):
            path, rec = Path(folder) / "spotcv.json", cls()
            if not path.exists():
                raise StoreError(f"등록 자료가 없습니다: {path}")
            rec.labels = json.loads(path.read_text(encoding="utf-8"))
            return rec
    import spotcv.recognize
    monkeypatch.setattr(spotcv.recognize, "Recognizer", Recognizer, raising=False)
    Recognizer.folder = tmp_path / "things"
    return Recognizer


def photo(tmp_path, name="a.png", value=200):
    return str(spotcv.write(tmp_path / name, flat(value)))


def lines(capsys):
    return [json.loads(x) for x in capsys.readouterr().out.splitlines()]


def test_list(bright, capsys):
    assert main(["list"]) == 0
    assert "bright" in capsys.readouterr().out.split()


def test_list_one_shows_the_words_and_options(bright, capsys):
    @registry.register("t")
    class T(Detector):
        """설명"""
        def __init__(self, need, scales=(0.5, 2.0), colors=("red",), name="a", off=None, on=True, deep=((1, 2), (3, 4)), *, last=3):
            """need: 꼭 줄 것"""
    assert main(["list", "t"]) == 0
    out = capsys.readouterr().out
    assert "설명" in out and "need: 꼭 줄 것" in out and "need  (꼭 필요)" in out
    shown = dict(line.strip().split("=", 1) for line in out.split("--option t.")[1].splitlines()[1:] if "=" in line)
    assert {k: cli._value(v) for k, v in shown.items()} == dict(        # 보이는 그대로 --option에 넣을 수 있어요.
        scales=[0.5, 2.0], colors=["red"], name="a", off=None, on=True, deep=[[1, 2], [3, 4]], last=3)
    assert main(["list", "bright"]) == 0 and "Initialize self" not in capsys.readouterr().out
    assert main(["list", "nope"]) == 2 and "bright" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["code", "color", "line", "marker", "motion", "object", "shape", "template"])
def test_list_every_detector(name, capsys):
    assert main(["list", name]) == 0
    assert f"--option {name}." in capsys.readouterr().out


@pytest.mark.parametrize("name, option, words", [("shape", ["shape.nope=3"], ["nope", "min_area"]), ("shape", ["shape.min_area=abc"], ["min_area", "종류"]),
                                                 ("template", [], ["꼭 필요한", "template"])])
def test_wrong_options_are_explained(name, option, words, tmp_path, capsys):
    more = [x for o in option for x in ("--option", o)]
    assert main(["detect", photo(tmp_path), "--with", name, *more]) == 2
    err = capsys.readouterr().err
    assert all(w in err for w in words) and f"spotcv list {name}" in err and "argument" not in err


def test_found_things_are_sorted_across_detectors(bright, tmp_path, capsys):
    @registry.register("sure")
    class Sure(Detector):
        def _detect(self, bgr): return [Detection.from_box("s", v, (0, 0, 9, 9)) for v in (0.95, 0.5)]
    assert main(["detect", photo(tmp_path), "--with", "bright,sure", "--json"]) == 0
    assert [d["score"] for d in lines(capsys)[0]["detections"]] == [0.95, 0.9, 0.5]


def test_detect_json_is_one_line_per_frame(bright, tmp_path, capsys):
    a, b = photo(tmp_path), photo(tmp_path, "b.png", 0)
    assert main(["detect", str(tmp_path), "--with", "bright", "--json"]) == 0
    first, second = lines(capsys)
    assert first["source"] == a and second == {"source": b, "detections": []}
    assert set(first) == {"source", "detections"}
    found = Detection.from_dict(first["detections"][0])
    assert (found.label, found.kind, found.data) == ("밝음", "bright", {"text": "안녕"})


def test_detect_text_output_and_several_sources(bright, tmp_path, capsys):
    a, b = photo(tmp_path), photo(tmp_path, "b.png", 0)
    assert main(["detect", a, b, "--with", "bright"]) == 0                      # 셸이 *.png를 풀어 놓은 것
    out = capsys.readouterr().out
    assert "밝음" in out and "0.90" in out and "안녕" in out and a in out and b in out


def test_options_reach_the_detector(bright, tmp_path, capsys):
    a = photo(tmp_path)
    assert main(["detect", a, "--with", "bright", "--json", "--option", "bright.least=250"]) == 0
    assert lines(capsys)[0]["detections"] == []
    assert main(["detect", a, "--with", "bright", "--json", "--option", "bright.names=빨강,b", "--option", "bright.fast=true"]) == 0
    assert [d["label"] for d in lines(capsys)[0]["detections"]] == ["빨강", "b"]


@pytest.mark.parametrize("text, value", [("3", 3), ("-0.5", -0.5), ("true", True), ("False", False), ("none", None), ("red", "red"),
                                         ("1,2,3", [1, 2, 3]), ("[1, 2]", [1, 2]), ("red,", ["red"]), ("a=b", "a=b"), ("", "")])
def test_option_values(text, value):
    got = cli._option("x.key=" + text)
    assert got == ("x", "key", value) and type(got[2]) is type(value)


@pytest.mark.parametrize("args", [
    [], ["nope"], ["detect"], ["detect", "{a}", "--with", "nothing"], ["detect", "{a}", "--with", ""],
    ["detect", "{a}", "--with", "bright", "--option", "bright"], ["detect", "{a}", "--with", "bright", "--option", "color.least=1"],
    ["detect", "{a}", "--with", "bright", "--option", "bright.wrong=1"], ["detect", "{a}", "--with", "bright", "--option", "bright.least=-1"],
    ["learn", "s", "cup"], ["learn", "s", "cup", "{a}", "--box", "1,2,3"], ["learn", "s", "cup", "{a}", "--box", "1,2,0,5"],
    ["learn", "s", "cup", "{a}", "--box", "a,b,c,d"], ["learn", "s", "cup", "{a}", "{a}", "--box", "1,2,3,4"]])
def test_wrong_usage_is_2(args, bright, store, tmp_path, capsys):
    a = photo(tmp_path)
    assert main([x.format(a=a) for x in args]) == 2
    out, err = capsys.readouterr()
    assert out == "" and err.strip() and "Traceback" not in err


def test_errors_are_1_with_a_message(bright, store, tmp_path, capsys):
    for args in (["detect", "no.png", "--with", "bright"], ["find", str(tmp_path / "none"), photo(tmp_path)],
                 ["forget", str(tmp_path / "none"), "cup"], ["learn", str(store.folder), "cup", "no.png"]):
        assert main(args) == 1
        out, err = capsys.readouterr()
        assert out == "" and err.startswith("오류: ") and "Traceback" not in err
    assert not store.folder.exists()


def test_a_corrupt_picture_is_reported_without_python_noise(bright, tmp_path, capsys):
    photo(tmp_path)
    (tmp_path / "bad.png").write_bytes(b"x")
    assert main(["detect", str(tmp_path), "--with", "bright", "--json"]) == 0
    out, err = capsys.readouterr()
    assert len(out.splitlines()) == 1
    assert err.startswith("주의: ") and "bad.png" in err and "RuntimeWarning" not in err


def test_track_keeps_only_visible_tracks_with_ids(bright, tracker, tmp_path, capsys):
    path = video(tmp_path / "v.avi", (200, 200))
    assert main(["detect", str(path), "--with", "bright", "--track", "--json"]) == 0
    got = lines(capsys)
    assert [[d["id"] for d in g["detections"]] for g in got] == [[7], [7]]
    assert [g["time"] for g in got] == pytest.approx([0, 0.1]) and got[0]["detections"][0]["velocity"] == [1.5, -2]
    assert got[0]["detections"][0]["label"] == "밝음" and got[0]["detections"][0]["steady"] is True
    assert main(["detect", str(path), "--with", "bright", "--track"]) == 0
    assert "#7" in capsys.readouterr().out
    assert main(["detect", photo(tmp_path), "--with", "bright", "--track", "--json"]) == 0      # 사진 한 장에는 추적이 뜻이 없어요.
    out, err = capsys.readouterr()
    assert json.loads(out)["detections"][0]["id"] is None and "주의: " in err and "time" not in json.loads(out)


def test_save_pictures_keep_names_and_never_touch_the_originals(bright, tmp_path):
    here, out = tmp_path / "in", tmp_path / "out"
    for sub in ("x/a.png", "y/a.png", "컵.png"):
        photo(here, sub)
    assert main(["detect", str(here / "**" / "*.png"), "--with", "bright", "--save", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["a.jpg", "a_2.jpg", "컵.jpg"]
    assert (spotcv.read(out / "a.jpg") != 200).any()
    before = (here / "컵.png").read_bytes()
    assert main(["detect", str(here / "컵.png"), "--with", "bright", "--save", str(here)]) == 1
    assert (here / "컵.png").read_bytes() == before and len(list(here.iterdir())) == 3


def test_save_video_writes_numbered_pictures(bright, tmp_path):
    path, out = video(tmp_path / "v.avi", (200, 0, 200)), tmp_path / "out"
    assert main(["detect", str(path), "--with", "bright", "--save", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["000001.jpg", "000002.jpg", "000003.jpg"]


def test_save_numbers_of_a_video_after_pictures(bright, tmp_path):
    """예전에는 앞의 사진까지 세어서 000002부터 시작했고, 000003.jpg라는 사진이 있으면 덮어썼어요."""
    path, out = video(tmp_path / "v.avi", (200, 200)), tmp_path / "out"
    assert main(["detect", photo(tmp_path, "a.png"), photo(tmp_path, "000002.png"), str(path), "--with", "bright", "--save", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["000001.jpg", "000002.jpg", "000003.jpg", "a.jpg"]


def test_show_quits_on_q_and_without_a_screen_says_so(bright, tmp_path, capsys, monkeypatch):
    path = str(video(tmp_path / "v.avi", (200,) * 5))
    monkeypatch.setenv("DISPLAY", ":0")
    shown, closed = [], []
    monkeypatch.setattr(cv2, "imshow", lambda name, image: shown.append(image.shape))
    monkeypatch.setattr(cv2, "waitKey", lambda ms: ord("q") if len(shown) == 2 else -1)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: closed.append(1))
    assert main(["detect", path, "--with", "bright", "--show"]) == 0
    assert len(shown) == 2 and closed

    def headless(*a):
        raise cv2.error("The function is not implemented")
    monkeypatch.setattr(cv2, "imshow", headless)
    monkeypatch.setattr(cv2, "destroyAllWindows", headless)
    assert main(["detect", path, "--with", "bright", "--show"]) == 1
    assert "--save" in capsys.readouterr().err
    if sys.platform.startswith("linux"):        # 화면 없는 리눅스에서는 imshow가 프로세스를 죽일 수 있어 부르기 전에 막아요.
        monkeypatch.delenv("DISPLAY")
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        monkeypatch.setattr(cv2, "imshow", lambda *a: pytest.fail("화면이 없는데 창을 열었음"))
        assert main(["detect", path, "--with", "bright", "--show"]) == 1


def test_learn_find_forget(store, tmp_path, capsys):
    folder, a, b = str(store.folder), photo(tmp_path, "in/a.png"), photo(tmp_path, "in/b.png", 50)
    assert main(["learn", folder, "컵", a, "--box", "1,2,30,20", "--background", b]) == 0
    assert store.last["label"] == "컵" and store.last["box"] == [(1, 2, 30, 20)]
    assert store.last["images"][0][0, 0, 0] == 200 and store.last["background"][0, 0, 0] == 50
    assert "컵" in capsys.readouterr().out
    assert main(["learn", folder, "book", str(tmp_path / "in")]) == 0           # 폴더째, 이미 있는 자료에 더하기
    assert len(store.last["images"]) == 2 and store.last["box"] is None and store.last["background"] is None
    capsys.readouterr()
    assert main(["find", folder, a, "--json"]) == 0
    assert [d["label"] for d in lines(capsys)[0]["detections"]] == ["컵", "book"]
    assert main(["forget", folder, "컵"]) == 0
    assert store.load(folder).labels == ["book"]
    capsys.readouterr()
    assert main(["forget", folder, "컵"]) == 1
    assert "book" in capsys.readouterr().err                                    # 있는 이름을 알려 줘요.


def test_learn_never_overwrites_a_broken_store(store, tmp_path, monkeypatch):
    def broken(folder):
        raise StoreError("등록 자료가 깨졌습니다")
    store.folder.mkdir()
    (store.folder / "spotcv.json").write_text("{")
    monkeypatch.setattr(store, "load", broken)
    assert main(["learn", str(store.folder), "cup", photo(tmp_path)]) == 1
    assert (store.folder / "spotcv.json").read_text() == "{"


def test_ctrl_c_ends_quietly(bright, tmp_path, monkeypatch, capsys):
    def interrupt(self, bgr):
        raise KeyboardInterrupt
    monkeypatch.setattr(registry._known["bright"], "_detect", interrupt)
    assert main(["detect", photo(tmp_path), "--with", "bright"]) == 130
    assert "Traceback" not in capsys.readouterr().err


def test_json_is_utf8_whatever_the_terminal(bright, tmp_path, monkeypatch):
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp949"))
    assert main(["detect", photo(tmp_path), "--with", "bright", "--json"]) == 0
    assert "밝음" in raw.getvalue().decode("utf-8")


def test_python_m_spotcv_and_a_closed_pipe(tmp_path):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    run = subprocess.run([sys.executable, "-m", "spotcv", "--version"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert run.returncode == 0 and spotcv.__version__ in run.stdout
    read_end, write_end = os.pipe()
    os.close(read_end)                          # 읽는 쪽이 먼저 끝난 "| head"
    code = ("import sys, spotcv.cli as c; from spotcv import registry, Detector; c._load_detectors = lambda: None\n"
            "registry.register('none')(type('N', (Detector,), {'_detect': lambda s, b: []}))\n"
            "sys.exit(c.main(sys.argv[1:]))")
    run = subprocess.run([sys.executable, "-c", code, "detect", photo(tmp_path), "--with", "none", "--json"],
                         cwd=ROOT, env=env, stdout=write_end, stderr=subprocess.PIPE)
    os.close(write_end)
    assert run.returncode == 0 and run.stderr == b""


# ---------------------------------------------------------------- cli: 고약한 환경
def spotcv_command(*args, **more):
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1", **more)
    return subprocess.Popen([sys.executable, "-m", "spotcv", *map(str, args)], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


@pytest.mark.parametrize("encoding", ["ascii", "cp1252", "cp949"])
def test_help_on_a_terminal_without_these_letters(encoding, monkeypatch):
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding=encoding))
    assert main(["--help"]) == 0
    sys.stdout.flush()
    assert b"spotcv" in raw.getvalue()


def test_text_in_a_code_cannot_control_the_terminal(bright, tmp_path, capsys, monkeypatch):
    evil = "\x1b[2J\nfake.png: 없음\r"
    monkeypatch.setattr(registry._known["bright"], "_detect", lambda self, bgr: [Detection.from_box(evil, 1, (0, 0, 9, 9), data={"text": evil})])
    assert main(["detect", photo(tmp_path), "--with", "bright"]) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\r" not in out and len(out.splitlines()) == 2 and "\\x1b[2J\\n" in out


def test_json_of_a_plugin_that_gives_numpy_values(bright, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(registry._known["bright"], "_detect", lambda self, bgr: [Detection.from_box("a", 1, (0, 0, 9, 9), data={"v": np.float32(2)})])
    assert main(["detect", photo(tmp_path), "--with", "bright", "--json"]) == 0
    assert lines(capsys)[0]["detections"][0]["data"] == {"v": 2}


def test_originals_of_a_later_folder_are_safe_too(bright, tmp_path):
    """예전에는 y의 a.jpg를 그려 x/a.jpg에 덮어쓴 다음에야 x가 원래 사진의 폴더인 것을 알았어요."""
    x, y = tmp_path / "x", tmp_path / "y"
    for folder in (x, y):
        photo(folder, "a.jpg")
    before = (x / "a.jpg").read_bytes()
    assert main(["detect", str(y), str(x), "--with", "bright", "--save", str(x)]) == 1
    assert (x / "a.jpg").read_bytes() == before


def test_names_that_differ_only_in_case_do_not_overwrite(bright, tmp_path):
    photo(tmp_path, "x/A.png"), photo(tmp_path, "y/a.png")
    assert main(["detect", str(tmp_path / "x"), str(tmp_path / "y"), "--with", "bright", "--save", str(tmp_path / "out")]) == 0
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["A.jpg", "a_2.jpg"]


def test_learning_at_the_same_time_loses_nothing(tmp_path):
    a = spotcv.write(tmp_path / "a.png", spotcv.datasets.load("product").image)
    running = [spotcv_command("learn", tmp_path / "things", name, a) for name in ("컵", "책")]
    for p in running:
        assert p.wait(60) == 0, p.stderr.read().decode("utf-8", "replace")
    assert sorted(spotcv.Recognizer.load(tmp_path / "things").labels) == ["책", "컵"]


def test_forget_strips_the_name_like_learn(store, tmp_path):
    assert main(["learn", str(store.folder), "cup", photo(tmp_path)]) == 0 and main(["forget", str(store.folder), " cup "]) == 0


def test_nothing_registered_is_said(store, tmp_path, capsys):
    a = photo(tmp_path)
    assert main(["learn", str(store.folder), "cup", a]) == 0 and main(["forget", str(store.folder), "cup"]) == 0
    capsys.readouterr()
    assert main(["find", str(store.folder), a, "--json"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["detections"] == [] and err.startswith("주의: ") and "spotcv learn" in err


def test_object_without_a_folder_is_said(tmp_path, capsys):
    assert main(["detect", photo(tmp_path), "--with", "object"]) == 0
    assert "spotcv learn" in capsys.readouterr().err


def test_learn_speaks_of_files_and_options(tmp_path, capsys, monkeypatch):
    good = str(spotcv.write(tmp_path / "good.png", spotcv.datasets.load("product").image))
    bad = str(spotcv.write(tmp_path / "bad.png", spotcv.datasets.load("desk").image))
    assert main(["learn", str(tmp_path / "s"), "cup", good, bad]) == 1
    err = capsys.readouterr().err
    assert bad in err and "번째" not in err and "--box" in err and "box=(" not in err
    assert not (tmp_path / "s").exists()

    def learn(self, label, images, **more):
        warnings.warn("'cup' 2번째 사진에서 둘레(polygon)를 주면 더 정확해요")
        return 2
    monkeypatch.setattr(spotcv.Recognizer, "learn", learn)
    assert main(["learn", str(tmp_path / "s"), "cup", good, bad]) == 0
    err = capsys.readouterr().err
    assert err.startswith("주의: ") and bad in err and "번째" not in err


def test_box_may_start_with_a_minus(store, tmp_path):
    assert main(["learn", str(store.folder), "cup", photo(tmp_path), "--box", "-5,2,30,20"]) == 0
    assert store.last["box"] == [(-5, 2, 30, 20)]


def test_almost_a_full_turn_prints_zero(bright, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(registry._known["bright"], "_detect", lambda self, bgr: [Detection.from_box("a", 1, (0, 0, 9, 9), angle=359.97)])
    assert main(["detect", photo(tmp_path), "--with", "bright"]) == 0
    assert "각도 0\n" in capsys.readouterr().out
