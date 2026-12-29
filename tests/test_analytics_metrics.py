"""세기·머문 시간·열지도·속도, 그리고 성적 매기기. 숫자는 손으로 셈한 값과 견줘요."""
import json
from dataclasses import dataclass

import numpy as np
import pytest

from spotcv.analytics import Heatmap, LineCounter, SpeedMeter, Zone, ZoneCounter
from spotcv.geometry import PlaneMap
from spotcv.metrics import evaluate, polygon_iou, tracking_report
from spotcv.types import Detection


@dataclass
class T:
    """추적기의 Track 가운데 여기서 쓰는 것만"""
    id: int
    detection: Detection
    visible: bool = True

    @property
    def label(self):
        return self.detection.label


def at(x, y, id=1, label="컵", s=40, visible=True):
    return T(id, Detection.from_box(label, 0.9, (x - s / 2, y - s / 2, s, s)), visible)


def walk(counter, points, **more):
    return [e for p in points for e in counter.update([at(*p, **more)])]


# ---------------------------------------------------------------- 선
def test_line_counts_both_ways_per_label():
    line = LineCounter((0, 100), (200, 100))
    down = [(100, y) for y in range(40, 170, 10)]
    events = walk(line, down)
    assert [(e.kind, e.id, e.label) for e in events] == [("in", 1, "컵")]
    assert events[0].point == pytest.approx((100, 100))
    assert walk(line, down[::-1])[0].kind == "out"          # 되돌아오면 또 세요.
    walk(line, down)
    walk(line, down[::-1], id=2, label="책")
    assert (line.count_in, line.count_out) == (2, 2)
    assert line.counts == {"컵": {"in": 2, "out": 1}, "책": {"in": 0, "out": 1}}
    line.reset()
    assert line.count_in == 0 and line.counts == {}


def test_line_direction_follows_start_and_end():
    assert walk(LineCounter((200, 100), (0, 100)), [(100, 40), (100, 160)])[0].kind == "out"
    assert walk(LineCounter((100, 200), (100, 0)), [(40, 100), (160, 100)])[0].kind == "in"     # 위로 보고 서면 왼쪽 → 오른쪽


def test_line_ignores_jitter():
    rng = np.random.default_rng(0)
    for seed_y, want in ((100, 0), (109, 1)):
        line = LineCounter((0, 100), (200, 100))
        walk(line, [(100, 40)] + [(100, seed_y + n) for n in rng.uniform(-1.9, 1.9, 300)] + [(100, 40)])
        assert (line.count_in, line.count_out) == (want, want)
    line = LineCounter((0, 100), (200, 100))
    ys = np.linspace(60, 140, 400) + rng.normal(0, 1.5, 400)        # 아주 천천히, 떨면서 건너요.
    walk(line, [(100, y) for y in ys])
    assert (line.count_in, line.count_out) == (1, 0)


def test_line_only_inside_the_segment():
    line = LineCounter((0, 100), (200, 100))
    assert walk(line, [(260, 40), (260, 160)]) == []            # 끝을 비켜 갔어요.
    assert [e.kind for e in walk(line, [(100, 160), (100, 40)])] == ["out"]
    assert walk(line, [(260, 40), (260, 160), (100, 160)], id=2) == []
    # 비스듬한 선을 한 걸음에 훌쩍 건너도 건넌 자리로 판단해요.
    slanted = LineCounter((0, 0), (100, 100))
    assert len(walk(slanted, [(300, 0), (-200, 100)], id=1)) == 1
    assert len(walk(slanted, [(500, 0), (0, 500)], id=2)) == 0


def test_line_totals_always_agree_with_where_things_ended():
    rng = np.random.default_rng(7)
    for _ in range(40):
        line, y = LineCounter((-9999, 100), (9999, 100)), 100 + np.cumsum(rng.normal(0, 8, 300))
        y[0], y[-1] = 40, rng.choice([40, 160])
        walk(line, [(50, v) for v in y])
        assert line.count_in - line.count_out == (y[-1] > 100)


def test_line_bridges_a_gap_and_ignores_guesses():
    line = LineCounter((0, 100), (200, 100))
    line.update([at(100, 50)])
    assert line.update([at(100, 150, visible=False)]) == [] and line.update([]) == []
    assert len(line.update([at(100, 150)])) == 1
    # 선 바로 위에서 처음 보이면 어디서 왔는지 모르니 세지 않아요.
    assert walk(line, [(100, 99), (100, 150)], id=7) == []


def test_line_bottom_anchor():
    line = LineCounter((0, 100), (200, 100), anchor="bottom")
    assert len(walk(line, [(100, 60), (100, 90)])) == 1         # 발(아래 변)은 80에서 110으로


# ---------------------------------------------------------------- 구역
SQUARE = [(100, 100), (200, 100), (200, 200), (100, 200)]


def test_zone_dwell_and_totals():
    z = ZoneCounter(Zone(SQUARE, "입구"))
    assert z.update([at(50, 150)], now=0) == []
    (e,) = z.update([at(120, 150)], now=1)
    assert (e.kind, e.id, e.zone) == ("enter", 1, "입구") and z.inside == {1: "컵"}
    z.update([at(150, 150), at(150, 120, id=2, label="책")], now=4)
    assert z.dwell == pytest.approx({1: 3, 2: 0}) and z.counts == {"컵": 1, "책": 1}
    (e,) = z.update([at(260, 150), at(150, 120, id=2, label="책")], now=6)
    assert e.kind == "leave" and e.dwell == pytest.approx(5)
    assert (z.entered, z.left, len(z.inside)) == (2, 1, 1) and z.mean_dwell == pytest.approx(5)
    z.reset()
    assert (z.entered, z.left, z.inside, z.mean_dwell) == (0, 0, {}, None)


def test_zone_jitter_on_the_edge_enters_once():
    rng = np.random.default_rng(1)
    z = ZoneCounter(SQUARE)
    for i, n in enumerate(rng.uniform(-4, 4, 300)):
        z.update([at(100 + n, 150)], now=i / 30)
    assert (z.entered, z.left) == (1, 0)
    z.update([at(20, 150)], now=11)
    assert (z.entered, z.left) == (1, 1)


def test_zone_tiny_and_concave():
    z = ZoneCounter([(100, 100), (106, 100), (106, 106), (100, 106)])       # 물건보다 훨씬 작은 구역
    z.update([at(103, 103, s=80)], now=0)
    assert z.entered == 1
    ell = Zone([(0, 0), (90, 0), (90, 30), (30, 30), (30, 90), (0, 90)])
    assert (15, 80) in ell and (80, 15) in ell and (60, 60) not in ell and ell.name


def test_zone_lost_track_leaves_when_last_seen():
    z = ZoneCounter(SQUARE, lost_after=2)
    z.update([at(150, 150)], now=0)
    z.update([at(150, 150)], now=3)
    assert z.update([], now=4) == [] and z.inside           # 잠깐 가려진 것은 아직 안에 있어요.
    assert z.update([at(150, 150, visible=False)], now=6) == [] and z.inside        # 추적기가 아직 기다려요.
    (e,) = z.update([], now=6.1)
    assert e.kind == "leave" and e.dwell == pytest.approx(3) and not z.inside
    z.update([at(150, 150)], now=7)
    assert z.entered == 2


def test_zone_counts_a_covered_thing_once():
    """예전에는 추적기가 번호를 지키는 동안에도 lost_after가 지나면 내보내서, 다시 보이면 두 번 셌어요."""
    from spotcv.track import Tracker
    z, tracker = ZoneCounter([(0, 0), (600, 0), (600, 600), (0, 600)]), Tracker(fps=10)
    for i in range(50):
        d = at(230, 230, s=60) if i < 10 or i >= 35 else at(230, 230, label="상자", s=160)
        z.update(iter(tracker.update([d.detection])), now=i / 10)
    assert z.counts == {"컵": 1, "상자": 1} and z.inside[1] == "컵" and z.dwell[1] == pytest.approx(4.8)


def test_counters_show_what_they_counted():
    line, zone = LineCounter((0, 100), (200, 100)), ZoneCounter(Zone(SQUARE, "입구"))
    walk(line, [(100, 40), (100, 160)])
    zone.update([at(150, 150)], now=0)
    assert repr(line) == "LineCounter((0, 100), (200, 100), in=1, out=0)"
    assert "입구" in repr(zone) and "entered=1" in repr(zone)


def test_zone_uses_the_clock_by_default():
    z = ZoneCounter(SQUARE)
    z.update([at(150, 150)])
    z.update([at(150, 150)])
    assert 0 <= z.dwell[1] < 5
    with pytest.raises(ValueError, match="거꾸로"):
        z.update([], now=-1)


# ---------------------------------------------------------------- 열지도
def test_heatmap_is_hot_where_things_stay():
    h = Heatmap((320, 240))
    for i in range(20):
        h.update([at(80, 60), at(200 + 5 * i, 180, id=2), at(300, 20, id=3, visible=False), at(-500, 0, id=4)])
    y, x = np.unravel_index(h.values.argmax(), h.values.shape)
    assert (x, y) == (80, 60) == h.peak and h.values.shape == (240, 320)
    assert h.values.max() == 1 and h.values[20, 300] == 0
    base = np.full((240, 320, 3), 90, np.uint8)
    out = h.draw(base)
    assert (base == 90).all() and out.shape == base.shape
    assert (out[20, 300] == 90).all() and np.abs(out[60, 80].astype(int) - 90).max() > 40
    assert h.image().shape == (240, 320, 3) and (h.image()[20, 300] == 0).all()
    assert h.draw(np.zeros((120, 160), np.uint8)).shape == (120, 160, 3)        # 줄인 그림에도 맞춰 그려요.
    h.reset()
    assert h.values.max() == 0 and h.peak is None and (h.draw(base) == base).all()


# ---------------------------------------------------------------- 속도
def test_speed_in_px_and_on_a_plane():
    rng = np.random.default_rng(2)
    px, cm = SpeedMeter(), SpeedMeter(PlaneMap(np.diag([0.1, 0.1, 1])), unit="cm")
    seen = []
    for i in range(60):
        t = at(10 + 3 * i + rng.normal(0, 0.5), 10 + 4 * i + rng.normal(0, 0.5))     # 5 px/화면 = 150 px/s
        still = at(300 + rng.normal(0, 0.5), 300 + rng.normal(0, 0.5), id=2)
        for m in (px, cm):
            speeds = m.update([t, still], now=i / 30)
        if i > 20:
            seen.append(px.speeds[1])
    assert np.abs(np.array(seen) - 150).max() < 5
    assert px.velocity(1) == pytest.approx((90, 120), abs=5) and px.speeds[2] < 5
    assert cm.speeds[1] == pytest.approx(px.speeds[1] / 10) == speeds[1]
    assert px.velocity(99) is None
    px.reset()
    assert px.speeds == {}


def test_speed_skips_places_beyond_the_horizon():
    m = SpeedMeter(PlaneMap([[1, 0, 0], [0, 1, 0], [0, -0.01, 1]]))      # y = 100이 지평선
    for i in range(20):
        speeds = m.update([at(10 + i, 50), at(10 + i, 150, id=2)], now=i / 30)
    assert speeds == {1: pytest.approx(60)}


def test_speed_needs_time_and_survives_slow_or_broken_frames():
    m = SpeedMeter()
    assert m.update([at(0, 0)], now=0) == {} and m.update([at(5, 0)], now=0.01) == {}       # 너무 짧으면 말하지 않아요.
    m = SpeedMeter()
    for i in range(4):
        m.update([at(100 * i, 0)], now=2.0 * i)
        m.update([at(100 * i, 0)], now=2.0 * i)         # 같은 시각이 두 번 와도 괜찮아요.
    assert m.speeds[1] == pytest.approx(50)
    m.update([at(300, 0, visible=False)], now=7)
    assert m.update([], now=60) == {}


# ---------------------------------------------------------------- 공통
def test_draw_and_dict_never_touch_the_input():
    image = np.full((240, 320, 3), 60, np.uint8)
    line, zone, heat, speed = LineCounter((0, 100), (300, 100)), ZoneCounter(SQUARE, "문"), Heatmap((320, 240)), SpeedMeter()
    for c in (line, zone, heat, speed):
        for i in range(30):
            args = {} if c in (line, heat) else {"now": i / 30}
            c.update([at(150, 50 + 4 * i)], **args)
        out = c.draw(image)
        assert (image == 60).all() and out.shape == image.shape and (out != image).any()
        assert c.draw(image[..., 0]).shape == image.shape
        json.dumps(c.to_dict(), allow_nan=False)
    assert line.to_dict()["in"] == 1 and zone.to_dict()["name"] == "문" and "1" in speed.to_dict()["speeds"]
    e = ZoneCounter(SQUARE).update([at(150, 150)], now=0)[0]
    assert json.loads(json.dumps(e.to_dict()))["kind"] == "enter"


def test_detections_with_ids_work_too():
    line = LineCounter((0, 100), (200, 100))
    for y in (50, 150):
        got = line.update([Detection.from_box("a", 1, (80, y - 20, 40, 40), id=5)])
    assert got[0].id == 5


@pytest.mark.parametrize("make", [
    lambda: LineCounter((1, 1), (1, 1)), lambda: LineCounter((0, 0), (1, float("nan"))), lambda: LineCounter((0, 0), (9, 9), anchor="top"),
    lambda: Zone([(0, 0), (1, 1)]), lambda: Zone([(0, 0), (1, 1), (2, 2)]), lambda: Zone([(0, 0), (9, 0), (9, float("inf"))]),
    lambda: Heatmap((0, 10)), lambda: Heatmap((240, 320, 3)), lambda: SpeedMeter(3), lambda: SpeedMeter(np.eye(2)), lambda: SpeedMeter(window=0),
    lambda: ZoneCounter(SQUARE, lost_after=-1),
    lambda: LineCounter((0, 0), (9, 9)).update([Detection.from_box("a", 1, (0, 0, 1, 1))]),
    lambda: LineCounter((0, 0), (9, 9)).update([3]),
    lambda: ZoneCounter(SQUARE).update([], now=float("nan")),
])
def test_analytics_bad_input(make):
    with pytest.raises((ValueError, TypeError)):
        make()


# ================================================================ 성적
def box(label, x, score=1.0, y=0, w=10, h=10, id=None):
    return Detection.from_box(label, score, (x, y, w, h), id=id)


def test_polygon_iou_exact():
    a = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert polygon_iou(a, a) == pytest.approx(1, abs=1e-12)
    assert polygon_iou(a, [(5, 0), (15, 0), (15, 10), (5, 10)]) == pytest.approx(1 / 3)
    assert polygon_iou(a, a[::-1]) == pytest.approx(1)                              # 도는 방향은 상관없어요.
    assert polygon_iou(a, [(0, 0), (10, 0), (0, 10)]) == pytest.approx(0.5)
    assert polygon_iou(a, [(5, -2.0710678), (12.0710678, 5), (5, 12.0710678), (-2.0710678, 5)]) == pytest.approx(82.8427 / 117.1573, abs=1e-4)
    ell = [(0, 0), (10, 0), (10, 2), (2, 2), (2, 10), (0, 10)]                      # 오목: 넓이 36
    assert polygon_iou(a, ell) == pytest.approx(0.36)
    assert polygon_iou(ell, [(3, 3), (10, 3), (10, 10), (3, 10)]) == 0              # 상자는 겹쳐도 속은 안 겹쳐요.
    comb = [(0, 0), (10, 0), (10, 10), (8, 10), (8, 2), (2, 2), (2, 10), (0, 10)]   # ㄷ자가 가로 막대와 두 군데에서 만나요.
    assert polygon_iou(comb, [(0, 5), (10, 5), (10, 6), (0, 6)]) == pytest.approx(4 / (52 + 10 - 4))
    assert polygon_iou(a, [(50, 50), (60, 50), (60, 60)]) == 0 and polygon_iou([(0, 0), (1, 1), (2, 2)], a) == 0
    far = np.array(a) + 1e6
    assert polygon_iou(far, far + (5, 0)) == pytest.approx(1 / 3)
    assert polygon_iou(box("a", 0), box("b", 5)) == pytest.approx(1 / 3)


def test_polygon_iou_matches_a_fine_raster():
    import cv2
    rng = np.random.default_rng(3)
    for _ in range(12):
        shapes = []
        for _ in range(2):
            t, r = np.sort(rng.uniform(0, 2 * np.pi, 14)), rng.uniform(15, 50, 14)
            shapes.append(np.stack([np.cos(t), np.sin(t)], 1) * r[:, None] + 60 + rng.uniform(-12, 12, 2))
        masks = []
        for p in shapes:
            m = np.zeros((2400, 2400), np.uint8)
            cv2.fillPoly(m, [np.rint(p * 20 - 0.5).astype(np.int32)], 1)
            masks.append(m > 0)
        want = (masks[0] & masks[1]).sum() / (masks[0] | masks[1]).sum()
        assert polygon_iou(*shapes) == pytest.approx(want, abs=0.006)


def test_perfect_and_empty():
    truth = [[box("a", 0), box("b", 50)], [box("a", 0)]]
    r = evaluate(truth, truth, sweep=True)
    assert (r.precision, r.recall, r.f1, r.mean_ap, r.mean_ap_sweep) == (1, 1, 1, 1, 1) and r.confusion == {}
    r = evaluate([[], []], truth)
    assert (r.precision, r.recall, r.mean_ap, r.fn) == (None, 0, 0, 3) and r.f1 == 0
    r = evaluate([[box("a", 0)]], [[]])
    assert (r.precision, r.recall, r.mean_ap, r.fp) == (0, None, None, 1)
    r = evaluate([[]], [[]])
    assert (r.precision, r.recall, r.f1, r.mean_ap) == (None,) * 4 and str(r)
    json.dumps(r.to_dict(), allow_nan=False)


def test_ap_by_hand():
    # 정답 3개. 점수 순서로 맞음, 틀림, 맞음, 틀림 → 정밀도 1, 1/2, 2/3, 2/4, 재현율 1/3, 1/3, 2/3, 2/3
    truth = [[box("a", 0), box("a", 100)], [box("a", 0)]]
    pred = [[box("a", 0, 0.9), box("a", 300, 0.8), box("a", 100, 0.7)], [box("a", 500, 0.6)]]
    r = evaluate(pred, truth)
    a = r.labels["a"]
    assert (a.tp, a.fp, a.fn, a.truths) == (2, 2, 1, 3)
    assert a.precision == 0.5 and a.recall == pytest.approx(2 / 3) and a.f1 == pytest.approx(4 / 7)
    assert a.ap == pytest.approx(1 / 3 * 1 + 1 / 3 * 2 / 3)
    # 앞의 틀린 것 때문에 낮아진 정밀도는 뒤의 더 높은 값으로 메워요(모든 점 보간): 틀림, 맞음, 맞음 → 2/3씩
    r = evaluate([[box("a", 300, 0.9), box("a", 0, 0.8), box("a", 50, 0.7)]], [[box("a", 0), box("a", 50)]])
    assert r.labels["a"].ap == pytest.approx(2 / 3)


def test_ap_does_not_depend_on_the_order_of_ties():
    truth = [[box("a", 0)]] * 2
    one = evaluate([[box("a", 0, 0.5)], [box("a", 90, 0.5)]], truth).mean_ap
    two = evaluate([[box("a", 90, 0.5)], [box("a", 0, 0.5)]], truth).mean_ap
    assert one == two == pytest.approx(0.25)


def test_one_to_one_by_score():
    truth = [[box("a", 0)]]
    r = evaluate([[box("a", 0, 0.6), box("a", 1, 0.9)]], truth)         # 겹쳐 찾은 둘째는 틀린 것
    assert (r.tp, r.fp, r.fn) == (1, 1, 0) and r.mean_ap == 1
    # 점수 높은 것이 더 많이 겹친 정답을 가져가고, 남은 것이 다음 정답과 짝이 돼요.
    r = evaluate([[box("a", 2, 0.9), box("a", 1, 0.8)]], [[box("a", 0), box("a", 3)]])
    assert (r.tp, r.fp, r.fn) == (2, 0, 0)


def test_ap_against_a_slow_definition():
    """AP = 재현율이 오르는 걸음마다, 그 재현율 이상에서 얻을 수 있는 가장 높은 정밀도"""
    rng = np.random.default_rng(6)
    for _ in range(30):
        truth = [[box("a", 20 * i) for i in range(rng.integers(0, 5))] for _ in range(4)]
        pred = [[box("a", 20 * i, s) for i, s in enumerate(rng.integers(1, 9, rng.integers(0, 7)) / 10)] for _ in range(4)]
        total = sum(map(len, truth))
        if not total:
            continue
        all_ = [(d.score, i < len(t)) for p, t in zip(pred, truth) for i, d in enumerate(p)]
        points = []
        for cut in {s for s, _ in all_}:
            kept = [ok for s, ok in all_ if s >= cut]
            points.append((sum(kept), sum(kept) / len(kept)))
        want = sum(max((p for n, p in points if n >= k), default=0) for k in range(1, total + 1)) / total
        assert evaluate(pred, truth).mean_ap == pytest.approx(want)


def test_iou_threshold_and_sweep():
    pred, truth = [[box("a", 2.5)]], [[box("a", 0)]]                # IoU = 7.5 / 12.5 = 0.6
    assert evaluate(pred, truth, iou=0.6).tp == 1 and evaluate(pred, truth, iou=0.61).tp == 0
    r = evaluate(pred, truth, sweep=True)
    assert r.mean_ap == 1 and r.mean_ap_sweep == pytest.approx(0.3)     # 0.5, 0.55, 0.6만 통과
    assert evaluate(pred, truth).mean_ap_sweep is None


def test_labels_average_and_confusion():
    truth = [[box("컵", 0), box("컵", 50), box("책", 100)]]
    pred = [[box("컵", 0, 0.9), box("책", 50, 0.8), box("책", 100, 0.7), box("공", 200, 0.6)]]
    r = evaluate(pred, truth)
    assert r.confusion == {"컵": {"책": 1}}
    assert (r.tp, r.fp, r.fn) == (2, 2, 1) and r.precision == 0.5 and r.recall == pytest.approx(2 / 3)
    assert r.labels["컵"].ap == 0.5 and r.labels["책"].ap == 0.5 and r.labels["공"].ap is None
    assert r.mean_ap == 0.5                                             # 정답이 없는 "공"은 평균에서 빼요.
    text = str(r)
    assert "정밀도" in text and "재현율" in text and "컵 → 책" in text
    d = json.loads(json.dumps(r.to_dict(), ensure_ascii=False, allow_nan=False))
    assert d["labels"]["컵"]["tp"] == 1 and d["confusion"] == {"컵": {"책": 1}} and d["pictures"] == 1


def test_polygon_option_is_stricter_than_boxes():
    # 상자는 같지만 서로 반대쪽 세모
    a = Detection("a", 1, [(0, 0), (10, 0), (0, 10)])
    b = Detection("a", 1, [(10, 10), (10, 0), (0, 10)])
    assert evaluate([[a]], [[b]]).tp == 1 and evaluate([[a]], [[b]], polygon=True).tp == 0
    assert evaluate([[a]], [[a]], polygon=True).tp == 1


def test_evaluate_is_fast_and_does_not_change_input():
    import time
    rng = np.random.default_rng(4)
    truth = [[box(str(i % 5), *rng.uniform(0, 2000, 1), y=rng.uniform(0, 2000), w=60, h=60) for i in range(60)] for _ in range(30)]
    pred = [[Detection(d.label, rng.uniform(0.1, 1), d.polygon + rng.normal(0, 3, 2)) for d in t] for t in truth]
    before = [d.to_dict() for t in pred for d in t]
    t0 = time.perf_counter()
    r = evaluate(pred, truth, sweep=True)
    assert time.perf_counter() - t0 < 3
    assert r.recall > 0.95 and [d.to_dict() for t in pred for d in t] == before


@pytest.mark.parametrize("call", [
    lambda: evaluate([[]], [[], []]), lambda: evaluate([box("a", 0)], [box("a", 0)]), lambda: evaluate([[]], [[]], iou=0),
    lambda: evaluate([[]], [[]], iou=1.5), lambda: evaluate([[3]], [[]]), lambda: evaluate(3, 4),
    lambda: polygon_iou([(0, 0), (1, 1)], [(0, 0), (1, 0), (1, 1)]), lambda: polygon_iou([(0, 0), (1, float("nan")), (3, 3)], [(0, 0), (1, 0), (1, 1)]),
    lambda: tracking_report([[]], []), lambda: tracking_report([[box("a", 0)]], [[]]),
    lambda: tracking_report([[box("a", 0, id=1), box("a", 50, id=1)]], [[]]),
])
def test_metrics_bad_input(call):
    with pytest.raises((ValueError, TypeError)):
        call()


# ---------------------------------------------------------------- 추적 성적
def frames(ids, x=0):
    """화면마다 같은 자리에 놓인 상자. None이면 없는 화면"""
    return [[] if i is None else [box("a", x, id=i)] for i in ids]


def join(*many):
    return [sum(f, []) for f in zip(*many)]


def test_tracking_perfect_whatever_the_numbers():
    r = tracking_report(join(frames([7] * 5), frames([3] * 5, 100)), join(frames([1] * 5), frames([2] * 5, 100)))
    assert (r.id_switches, r.mota, r.idf1, r.misses, r.false_alarms) == (0, 1, 1, 0, 0) and r.mean_iou == pytest.approx(1)


def test_tracking_switch_by_hand():
    # 정답 하나가 10장. 앞 6장은 1번, 뒤 4장은 2번으로 불렀어요. 짝은 1번: IDTP 6 → IDF1 = 12 / 20
    r = tracking_report(frames([1] * 6 + [2] * 4), frames([9] * 10))
    assert r.id_switches == 1 and r.mota == pytest.approx(0.9) and r.idf1 == pytest.approx(0.6)


def test_tracking_misses_false_alarms_and_swap():
    # 정답 10번 나옴, 2번 놓침, 헛것 1번, 끊겼다 같은 번호로 이어짐 → 번호 바뀜 0
    pred = join(frames([1, 1, None, None] + [1] * 6), frames([5] + [None] * 9, 300))
    r = tracking_report(pred, frames([1] * 10))
    assert (r.misses, r.false_alarms, r.id_switches) == (2, 1, 0) and r.mota == pytest.approx(0.7)
    assert r.idf1 == pytest.approx(16 / 19)
    # 둘이 중간에 번호를 맞바꾸면 두 번 바뀐 거예요.
    pred = join(frames([1] * 5 + [2] * 5), frames([2] * 5 + [1] * 5, 100))
    r = tracking_report(pred, join(frames([1] * 10), frames([2] * 10, 100)))
    assert r.id_switches == 2 and r.mota == pytest.approx(0.9) and r.idf1 == pytest.approx(0.5)
    assert "번호" in str(r) and json.dumps(r.to_dict(), allow_nan=False)


def test_tracking_keeps_the_earlier_pair_and_matches_as_many_as_possible():
    # 둘째 화면에서 2번이 더 잘 겹쳐도, 1번이 아직 맞으면 1번을 지켜요.
    truth = [[box("a", 0, id=1)]] * 2
    r = tracking_report([[box("a", 0, id=1)], [box("a", 3, id=1), box("a", 0, id=2)]], truth)
    assert r.id_switches == 0 and r.false_alarms == 1
    # 욕심내서 짝지으면 하나를 놓치는 배치: 두 쌍이 모두 맞아야 해요.
    r = tracking_report([[box("a", 2, id=1), box("a", -3, id=2)]], [[box("a", 0, id=1), box("a", 5, id=2)]], iou=0.5)
    assert r.misses == 0 and r.false_alarms == 0


def test_speed_forgets_what_was_before_a_long_gap():
    meter = SpeedMeter(window=0.5)
    for i in range(10):
        meter.update([box("a", 10 * i, id=1)], now=i / 10)
    for i in range(6):                      # 5초 뒤에 다시 나타나 반대로 빠르게
        speeds = meter.update([box("a", 900 - 30 * i, id=1)], now=6 + i / 10)
        assert i == 0 or 1 not in speeds or speeds[1] == pytest.approx(300)
    assert meter.velocity(1) == pytest.approx((-300, 0))
    slow = SpeedMeter(window=0.5)           # 화면이 window보다 드물게 와도 재요.
    for i in range(4):
        speeds = slow.update([box("a", 20 * i, id=1)], now=2 * i)
    assert speeds[1] == pytest.approx(10)


def test_with_the_real_tracker():
    """엇갈려 지나가는 둘과 멈춘 하나: 세기, 머문 시간, 속도, 추적 성적까지 이어서"""
    from spotcv.track import Tracker
    rng, tracker = np.random.default_rng(5), Tracker()
    line, zone, speed = LineCounter((160, 240), (160, 0)), ZoneCounter([(100, 0), (220, 0), (220, 100), (100, 100)]), SpeedMeter()
    found, truth = [], []
    for i in range(91):
        real = [box("차", 20 + 3 * i, y=40, w=30, h=20, id=1), box("차", 290 - 3 * i, y=150, w=30, h=20, id=2), box("컵", 250, y=200, w=20, h=20, id=3)]
        seen = [Detection(d.label, 0.9, d.polygon + rng.normal(0, 0.5, 2)) for d in real if rng.random() > 0.1]
        tracks = tracker.update(seen, now=i / 30)
        for c in (zone, speed):
            c.update(tracks, now=i / 30)
        line.update(tracks)
        truth.append(real)
        found.append(tracks)
    assert line.counts == {"차": {"in": 1, "out": 1}} and (zone.entered, zone.left) == (1, 1)
    assert zone.mean_dwell == pytest.approx(120 / 90, abs=0.1)      # 폭 120px을 90 px/s로
    assert sorted(speed.speeds.values())[-1] == pytest.approx(90, abs=4)
    r = tracking_report(found, truth)
    assert r.id_switches == 0 and r.idf1 > 0.9 and 0.85 < r.mota < 0.95 and r.false_alarms == 0


def test_tracking_accepts_tracks_and_empty():
    seen = [[T(1, box("a", 0)), T(2, box("a", 50), visible=False)]]
    r = tracking_report(seen, [[box("a", 0, id=1)]])
    assert r.mota == 1 and r.false_alarms == 0
    r = tracking_report([], [])
    assert r.mota is None and r.idf1 is None and str(r)
    # 이름이 다르면 짝이 아니에요.
    assert tracking_report([[box("b", 0, id=1)]], [[box("a", 0, id=1)]]).mota == -1
