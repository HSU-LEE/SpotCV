"""조건을 바꿔 가며 등록한 물건을 얼마나 찾는지 재요.

  python benchmarks/robustness.py                          spotcv 전체 (물건마다 사진 1장)
  python benchmarks/robustness.py --system contour --set plain --n 10
  python benchmarks/robustness.py --system opencv          OpenCV만으로 흔히 하는 방법 (SIFT + findHomography)

시스템: spotcv, opencv, 그리고 엔진 하나씩만 재는 texture, contour(정확한 마스크를 줘요).
정답: 이름이 맞고, 찾은 자리와 진짜 자리의 겹침(IoU)이 0.5 이상. 오인식: 정답에 없는 자리나 다른 이름으로 답한 것.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")       # 여러 과정이 코어를 다투지 않게. numpy보다 먼저 정해야 해요.
import cv2
import numpy as np

import scenes
from opencv_only import OpenCVOnly
from spotcv.errors import LearnError
from spotcv.types import Detection, suppress

SETS = {"plain": scenes.plain_things, "printed": scenes.printed_things}
MATCH_IOU = 0.5


def area_overlap(p, q):
    """두 둘레가 겹치는 정도 (IoU)"""
    both = np.concatenate([p, q])
    lo = both.min(0)
    k = 200 / max((both.max(0) - lo).max(), 1)
    a, b = (cv2.fillPoly(np.zeros((204, 204), np.uint8), [np.int32((x - lo) * k)], 1) for x in (p, q))
    return (a & b).sum() / max((a | b).sum(), 1)


# ---------------------------------------------------------------- 재는 대상
def _photos(thing, i, seed, photos):
    """등록할 사진과 상자. 모든 시스템이 같은 것을 받아요."""
    for j in range(photos):
        yield scenes.learning_photo(thing, seed * 1000 + i * 10 + j, scenes.plain_kind_for(thing), None if j == 0 else 97.0 * j)[:2]


def make_system(name, things, seed, photos=1):
    if name == "opencv":
        r = OpenCVOnly()
        for i, t in enumerate(things):
            for img, box in _photos(t, i, seed, photos):
                try:
                    r.learn(t.label, img, box=box)
                except LearnError:      # 무늬가 없는 물건은 이 방법으로 등록할 수 없어요.
                    pass
        return r.detect
    if name == "spotcv":
        from spotcv import Recognizer
        r = Recognizer()
        for i, t in enumerate(things):
            for img, box in _photos(t, i, seed, photos):
                r.learn(t.label, img, box=box)
        return r.detect
    from spotcv.recognize.base import View
    if name == "texture":
        from spotcv.recognize.texture import TextureEngine as E
    elif name == "contour":
        from spotcv.recognize.contour import ContourEngine as E
    else:
        raise SystemExit(f"모르는 시스템: {name}")
    engine, data = E(), {}
    for i, t in enumerate(things):
        img, box, mask, _ = scenes.learning_photo(t, seed * 1000 + i * 10, scenes.plain_kind_for(t))
        x, y, w, h = (int(v) for v in box)
        s = np.s_[max(y - 20, 0):y + h + 20, max(x - 20, 0):x + w + 20]
        data[t.label] = [View(img[s].copy(), mask[s].copy())]
    engine.fit(data)

    def detect(img):
        found = [Detection(c.label, c.score, c.polygon(data[c.label][c.view]), data=dict(c.scores)) for c in engine.find(img) if c.score >= 0.5]
        return suppress(found, 0.3, same_label=False)
    return detect


# ---------------------------------------------------------------- 재기
_cache = {}


def _system(key):
    if key not in _cache:
        cv2.setNumThreads(1)
        name, set_, seed, photos = key
        things = SETS[set_]()
        _cache[key] = things, make_system(name, things, seed, photos)
    return _cache[key]


def judge(found, truth):
    """(맞힌 수, 오인식 수, 오인식 설명)"""
    left, hits, wrong = list(truth), 0, []
    for d in found:
        i = next((i for i, (label, p) in enumerate(left) if label == d.label and area_overlap(d.polygon, p) >= MATCH_IOU), None)
        if i is None:
            wrong.append((d.label, round(d.score, 2), [round(v) for v in d.center]))
        else:
            left.pop(i)
            hits += 1
    return hits, len(wrong), wrong


def one(job):
    key, condition, seed, count = job
    things, detect = _system(key)
    if condition == SIBLING:
        img, truth = scenes.sibling_scene(things, seed), []
    elif condition.startswith("없음:"):
        img, truth = scenes.empty_scene(condition[3:], seed), []
    else:
        img, truth = scenes.test_scene(things, condition, seed, count)
    t = time.perf_counter()
    found = detect(img)
    ms = (time.perf_counter() - t) * 1000
    hits, wrong, what = judge(found, truth)
    return dict(condition=condition, seed=seed, truth=[l for l, _ in truth], total=len(truth), hits=hits, wrong=wrong, what=what, ms=ms)


EMPTY = ("없음:clutter", "없음:blobs", "없음:wood")
SIBLING = "색만 다른 제품"


def run(system="spotcv", sets=("plain", "printed"), n=20, seed=0, conditions=None, jobs=None, count=1, photos=1):
    conditions = list(conditions or [*scenes.CONDITIONS, *EMPTY, SIBLING])
    out = {}
    with ProcessPoolExecutor(jobs or os.cpu_count()) as pool:
        for s in sets:
            key = (system, s, seed, photos)
            work = [(key, c, seed * 100_000 + i, count) for c in conditions for i in range(n)]
            out[s] = list(pool.map(one, work, chunksize=max(1, len(work) // 40)))
    return out


def summary(rows):
    table = {}
    for r in rows:
        t = table.setdefault(r["condition"], dict(hits=0, total=0, wrong=0, images=0))
        t["hits"] += r["hits"]; t["total"] += r["total"]; t["wrong"] += r["wrong"]; t["images"] += 1
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="spotcv")
    ap.add_argument("--set", choices=[*SETS, "all"], default="all")
    ap.add_argument("--n", type=int, default=20, help="조건마다 그림 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--count", type=int, default=1, help="그림 하나에 놓는 물건 수 (최대 3)")
    ap.add_argument("--photos", type=int, default=1, help="물건마다 등록할 사진 수")
    ap.add_argument("--condition", action="append")
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--verbose", action="store_true", help="틀린 것을 하나씩 보여 줘요")
    ap.add_argument("--json", help="결과를 저장할 파일")
    a = ap.parse_args(argv)
    result = run(a.system, tuple(SETS) if a.set == "all" else (a.set,), a.n, a.seed, a.condition, a.jobs, a.count, a.photos)
    for s, rows in result.items():
        print(f"\n[{a.system} / {s}] 씨앗 {a.seed}")
        table = summary(rows)
        for c, t in table.items():
            print(f"  {c:<14} " + (f"{t['hits']:>3}/{t['total']:<3}" if t["total"] else "   -   ") + f"  오인식 {t['wrong']}/{t['images']}장")
        total = sum(t["total"] for t in table.values())
        print(f"  전체 {sum(t['hits'] for t in table.values()) / max(total, 1):.1%}, 오인식 {sum(t['wrong'] for t in table.values())}/{len(rows)}장, "
              f"한 장에 중앙값 {np.median([r['ms'] for r in rows]):.0f}ms, 95% {np.percentile([r['ms'] for r in rows], 95):.0f}ms (코어 1개)")
        if a.verbose:
            for r in rows:
                if r["wrong"] or r["hits"] < r["total"]:
                    print("   ", r["condition"], r["seed"], "정답", r["truth"], "오인식" if r["wrong"] else "놓침", r["what"])
    if a.json:
        Path(a.json).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
