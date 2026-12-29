"""결과 묶음과 여러 인식기 묶기"""
import copy
import json
import pickle

import numpy as np
import pytest

import spotcv as sc
from spotcv.pipeline import Pipeline, detect
from spotcv.results import Results
from spotcv.sources import Source, open_source


def box(label, x, score=0.9, kind="k"):
    return sc.Detection.from_box(label, score, (x, 0, 10, 10), kind=kind)


FOUND = Results([box("컵", 0), box("책", 50, 0.6, "j"), box("컵", 100, 0.4)])


def test_choose():
    assert FOUND.filter(label="컵").labels == ["컵", "컵"]
    assert FOUND.filter(label=["컵", "책"], min_score=0.5).labels == ["컵", "책"]
    assert FOUND.filter(kind="j").labels == ["책"] and FOUND.filter(inside=(90, 0, 30, 30)).centers[0] == pytest.approx((105, 5))
    assert FOUND.filter(min_area=101) == [] and FOUND.best("책").score == 0.6 and FOUND.best("없음") is None
    assert FOUND.counts() == {"컵": 2, "책": 1} and "컵 2개" in repr(FOUND)


def test_is_a_list_and_arrays():
    assert isinstance(FOUND[:2], Results) and isinstance(FOUND + [box("x", 1)], Results) and len(FOUND + FOUND) == 6
    assert FOUND.boxes.shape == (3, 4) and Results().boxes.shape == (0, 4) and Results().centers.shape == (0, 2)
    assert list(FOUND.scores) == pytest.approx([0.9, 0.6, 0.4])


def test_save_load(tmp_path):
    path = FOUND.save(tmp_path / "결과" / "a.json")
    assert Results.load(path).to_dicts() == FOUND.to_dicts() and "컵" in path.read_text(encoding="utf-8")


class Fixed(sc.Detector):
    def __init__(self, *found):
        self.found, self.resets = found, 0

    def _detect(self, bgr):
        return list(self.found)

    def reset(self):
        self.resets += 1


def test_detect_joins_detectors_and_sorts():
    image = np.zeros((20, 200), np.uint8)
    found = detect(image, Fixed(FOUND[2]), Fixed(FOUND[0], FOUND[1]))
    assert isinstance(found, Results) and list(found.scores) == pytest.approx([0.9, 0.6, 0.4])
    with pytest.raises(ValueError):
        detect(image)
    with pytest.raises(ValueError, match="옵션"):
        detect(image, Fixed(), a=1)
    with pytest.raises(TypeError):
        Pipeline(3)


def test_run_over_pictures():
    images = [np.zeros((20, 200, 3), np.uint8)] * 3
    a = Fixed(FOUND[0])
    pipe = Pipeline(a)
    frames = list(pipe.run(images))
    assert [f.index for f in frames] == [0, 1, 2] and all(f.found.labels == ["컵"] and f.tracks == [] for f in frames)
    pipe.reset()
    assert a.resets == 1


class Slides(sc.Detector):
    """화면마다 7px씩 가는 것"""
    def _detect(self, bgr):
        return [box("차", float(bgr[0, 0, 0]) * 7)]


class Clocked(Source):
    """이름과 시각을 스스로 아는 카메라. 시각은 1초에 10장"""
    def __init__(self, images): self.images, self.count = iter(images), -1

    def read(self):
        self.count += 1
        self.time = 5 + self.count / 10
        return next(self.images, None)


@pytest.mark.parametrize("wrap, options, fps, first", [
    (list, dict(fps=20), 20, 0), (iter, dict(fps=20), 20, 0),              # 추적기에 적은 fps
    (list, dict(), 30, 0), (iter, dict(), 30, 0),                          # 아무것도 모르면 30
    (lambda x: open_source(x, fps=50), dict(), 50, 0),                     # source에 적은 fps
    (lambda x: open_source(x, fps=50), dict(fps=20), 20, 0),               # 둘 다면 추적기
    (Clocked, dict(), 10, 5), (Clocked, dict(fps=20), 20, 0)])
def test_one_clock_that_does_not_depend_on_the_computer(wrap, options, fps, first):
    """예전에는 배열에도 실제 시계를 써서 Tracker(fps=)가 무시되고, 느린 컴퓨터에서는 속도가 느리게 나왔어요."""
    images = [np.full((20, 200, 3), i, np.uint8) for i in range(25)]
    frames = list(Pipeline(Slides(), tracker=sc.Tracker(**options)).run(wrap(images)))
    assert [f.time for f in frames] == pytest.approx([first + i / fps for i in range(25)])
    (track,) = frames[-1].tracks
    assert track.velocity == pytest.approx((7 * fps, 0), rel=0.01) and track.age == pytest.approx(24 / fps)


def test_run_without_tracker_or_time():
    class Robot(Source):        # time을 채우지 않는 카메라
        left = 3

        def read(self):
            self.left -= 1
            return np.zeros((20, 20, 3), np.uint8) if self.left >= 0 else None
    assert [f.time for f in Pipeline(Fixed()).run(Robot())] == pytest.approx([0, 1 / 30, 2 / 30])
    assert list(Pipeline(Fixed()).run(x for x in [])) == [] and list(Pipeline(Fixed()).run([])) == []


def test_pictures_that_change_size():
    rng = np.random.default_rng(0)
    images = [rng.integers(0, 255, shape, np.uint8) for shape in ((60, 80, 3), (90, 50, 3), (90, 50), (1, 1, 3), (60, 80, 4))]
    frames = list(Pipeline("motion", "color", tracker=sc.Tracker()).run(images))
    assert [f.image.shape for f in frames] == [(60, 80, 3), (90, 50, 3), (90, 50, 3), (1, 1, 3), (60, 80, 3)]


# ---------------------------------------------------------------- Results의 list 노릇과 저장
def test_every_way_of_joining_stays_results():
    for r in (FOUND.copy(), [box("x", 1)] + FOUND, FOUND + (box("x", 1),), copy.copy(FOUND), copy.deepcopy(FOUND), pickle.loads(pickle.dumps(FOUND))):
        assert isinstance(r, Results) and r.labels[-1] in ("컵", "x")
    assert ([box("x", 1)] + FOUND).labels == ["x", "컵", "책", "컵"] and FOUND.copy() == FOUND


def test_json_with_numpy_values_and_odd_letters(tmp_path):
    d = sc.Detection.from_box("a\udcb0😀\n", 1, (0, 0, 5, 5), id=np.int64(3), data={"n": np.float32(0.5), "a": np.arange(2)})
    json.dumps(sc.Detection.from_box("a", 1, (0, 0, 5, 5), id=np.int64(3)).to_dict())
    path = Results([d]).save(tmp_path / "a.json")
    json.loads(path.read_bytes().decode("utf-8"))           # 다른 프로그램도 읽을 수 있는 UTF-8
    (back,) = Results.load(path)
    assert (back.label, back.id, back.data) == (d.label, 3, {"n": 0.5, "a": [0, 1]})
    assert json.loads(Results([d]).to_json(ensure_ascii=True))[0]["label"] == d.label
    with pytest.raises(TypeError, match="JSON"):
        Results([sc.Detection.from_box("a", 1, (0, 0, 5, 5), data={"x": object()})]).save(path)
    assert len(Results.load(path)) == 1 and [p.name for p in tmp_path.iterdir()] == ["a.json"]       # 예전 파일은 그대로


def test_save_load_errors_say_why(tmp_path):
    (tmp_path / "a.json").write_text("{", encoding="utf-8")
    (tmp_path / "b.json").write_text('[{"label": 1}]', encoding="utf-8")
    for name in ("a.json", "b.json", "none.json"):
        with pytest.raises(sc.StoreError, match=name):
            Results.load(tmp_path / name)
    with pytest.raises(sc.StoreError, match="저장"):
        FOUND.save(tmp_path / "a.json" / "x.json")


# ---------------------------------------------------------------- 잘못 준 것은 만들 때 알려요
@pytest.mark.parametrize("tracker, why", [(sc.Tracker, "클래스.*Tracker\\(\\)"), (True, "bool.*Tracker\\(\\)")])
def test_wrong_tracker(tracker, why):
    with pytest.raises(TypeError, match=why):
        Pipeline("motion", tracker=tracker)


def test_wrong_detector_and_swapped_arguments():
    image = np.zeros((20, 200), np.uint8)
    with pytest.raises(TypeError, match="클래스.*Fixed\\(\\)"):
        detect(image, Fixed)
    for args in (("color", image), ("color", "desk.jpg")):
        with pytest.raises(TypeError, match="맨 앞"):
            detect(*args)
    with pytest.raises(TypeError) as e:
        Pipeline("color", image)
    assert "ndarray" in str(e.value) and len(str(e.value)) < 200            # 예전에는 배열을 통째로 적었어요.
