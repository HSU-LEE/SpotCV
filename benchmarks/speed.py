"""인식기마다 그림 한 장에 드는 시간을 재요. 코어 하나, 중앙값, CPU ms(time.process_time)예요.

  python benchmarks/speed.py                    모든 크기와 장면
  python benchmarks/speed.py --quick            1280x720만, 적은 횟수로
  python benchmarks/speed.py --only shape code  이름에 이 글자가 들어간 것만

장면: plain은 민무늬 책상에 물건 셋, desk는 나뭇결 책상에 물건 여섯과 QR 코드, clutter는 도형과 글자 수십 개가 겹친 배경이에요.
큰 그림은 실제 사진처럼 물건도 함께 커져요. motion은 물건이 지나가는 영상에서, tracker는 화면 색까지 볼 때 한 화면에 드는 시간이에요.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")       # numpy보다 먼저 정해야 해요.
import cv2
import numpy as np

import scenes
import spotcv
from spotcv import Detection, Recognizer, Tracker
from spotcv.detectors.codes import make_qr
from spotcv.detectors.template import TemplateDetector

SIZES = (640, 480), (1280, 720), (4000, 3000)
KINDS = {"plain": "white", "desk": "wood", "clutter": "clutter"}
BASE = 1280             # 장면을 그리는 너비. 다른 크기는 늘이거나 줄여서 만들어요.


def _things():
    return scenes.plain_things() + scenes.printed_things(n=22)


@lru_cache(maxsize=None)
def scene(kind, size, moved=0):
    """장면 하나. moved는 첫 물건이 옆으로 간 거리(그리는 px)예요."""
    w, h = BASE, round(BASE * size[1] / size[0])
    img = scenes.background(KINDS[kind], 5, (w, h))
    things = _things()
    for i, k in enumerate({"plain": (0, 1, 8), "desk": (1, 2, 5, 8, 9, 10), "clutter": ()}[kind]):
        at = 160 + 190 * i + moved * (i == 0), h * (0.35 if i % 2 else 0.65)
        img = scenes.put(img, things[k], scenes.placement(things[k], at, 0.8, 40 * i, 10, 60))
    if kind == "desk":
        img[20:160, 1100:1240] = make_qr("https://example.com/spotcv", 140)[..., None]
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA if size[0] < BASE else cv2.INTER_CUBIC)
    return scenes.camera(img, 1 + moved)


def _template(**options):
    return TemplateDetector(_things()[8].image, **options)


def detectors():
    """{이름: 그림의 크기와 종류를 받아, 한 번 부를 때마다 한 장을 처리하는 함수를 만드는 것}"""
    def still(make):
        def prepare(kind, size):
            detector, img = make(), scene(kind, size)
            return lambda: detector.detect(img)
        return prepare

    def motion(kind, size):
        detector, frames, at = spotcv.create("motion"), [scene(kind, size, 12 * i) for i in range(4)], iter(range(10 ** 9))
        return lambda: detector.detect(frames[abs(next(at) % 6 - 3)])       # 왔다 갔다

    simple = {name: still(lambda name=name: spotcv.create(name)) for name in ("shape", "color", "line", "code", "marker")}
    return {**simple, "marker auto": still(lambda: spotcv.create("marker", dictionary="auto")), "motion": motion,
            "template": still(_template), "template 360도": still(lambda: _template(scales=(0.8, 1.2), angles=(0, 360)))}


@lru_cache(maxsize=1)
def _learned(count):
    r = Recognizer()
    for i, t in enumerate(_things()[:count]):
        img, box = scenes.learning_photo(t, i, scenes.plain_kind_for(t))[:2]
        r.learn(t.label, img, box=box)
    return r


def recognizer(count):
    def prepare(kind, size):
        r, img = _learned(count), scene(kind, size)
        return lambda: r.detect(img)
    return prepare


def tracker(count):
    """물건 count개가 천천히 움직이는 1280x720 영상"""
    t, img, now = Tracker(fps=30), scene("clutter", (1280, 720)), iter(range(10 ** 9))
    columns = int(np.ceil(np.sqrt(count * 2)))
    start = np.array([(30 + i % columns * 1100 / columns, 30 + i // columns * 1200 / columns) for i in range(count)])

    def step():
        shift = 40 * np.sin(next(now) / 10)
        t.update([Detection.from_box("thing", 0.9, (x + shift, y, 40, 30)) for x, y in start], img)
    return step


def median_ms(run, repeats, budget=8.0):
    """앞의 한 번(표 만들기 등)은 빼고 잰 중앙값(CPU ms). 느린 것은 budget초쯤에서 멈춰요."""
    run()
    times, began = [], time.process_time()
    while len(times) < repeats and (len(times) < 3 or time.process_time() - began < budget):
        t = time.process_time()
        run()
        times.append(time.process_time() - t)
    return 1000 * float(np.median(times))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="1280x720만, 적은 횟수로")
    p.add_argument("--only", nargs="*", default=[""], help="이름에 이 글자가 들어간 것만")
    a = p.parse_args()
    cv2.setNumThreads(1)
    sizes, repeats = (SIZES[1:2], 5) if a.quick else (SIZES, 9)
    wanted = lambda name: any(word in name for word in a.only)
    print(f"spotcv {spotcv.__version__}, OpenCV {cv2.__version__}, Python {sys.version.split()[0]}. 그림 한 장의 CPU ms")
    columns = [(f"{w}x{h}", kind, (w, h)) for w, h in sizes for kind in KINDS]
    print(" " * 16 + "".join(f"{size:>11}" for size, _, _ in columns))
    print(" " * 16 + "".join(f"{kind:>11}" for _, kind, _ in columns))
    rows = {**detectors(), **{f"recognizer {n}": recognizer(n) for n in (1, 8, 30)}}
    for name in filter(wanted, rows):
        print(f"{name:<16}", end="", flush=True)
        for _, kind, size in columns:
            print(f"{median_ms(rows[name](kind, size), repeats):11.1f}", end="", flush=True)
        print(flush=True)
    for name, n in (("tracker 10", 10), ("tracker 100", 100)):
        if wanted(name):
            print(f"{name:<16}{median_ms(tracker(n), 30):11.1f}")


if __name__ == "__main__":
    main()
