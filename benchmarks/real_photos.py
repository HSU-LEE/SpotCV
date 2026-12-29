"""실제 사진으로 재요: 어질러진 책상 위의 식료품과 공구 21가지 (YCB-Video, BOP 시험용 900장, MIT).

자료는 저장소에 없어요. 한 번 내려받아 풀어 주세요 (660MB).
  https://huggingface.co/datasets/bop-benchmark/ycbv  의 ycbv_test_bop19.zip

  python benchmarks/real_photos.py 풀어놓은곳/test --n 60

재는 방법: 물건마다 한 장면에서만 사진 몇 장을 골라 등록하고, 그 물건이 나오는 "다른 장면"에서 찾아요.
등록할 때는 사람이 그리듯 상자만 줘요. 정답: 이름이 맞고, 찾은 상자와 진짜 상자의 겹침(IoU)이 0.5 이상.
"본 적 있는 면"은 등록한 사진 가운데 하나와 보는 방향이 40도 안쪽이고 60% 넘게 보이는 것이에요. 뒷면만 보이는 것은 원래 알 수 없어요.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")       # 여러 과정이 코어를 다투지 않게. numpy보다 먼저 정해야 해요.
import cv2
import numpy as np

from opencv_only import OpenCVOnly

NAMES = ("커피캔 크래커상자 설탕상자 토마토수프캔 머스터드병 참치캔 푸딩상자 젤라틴상자 스팸캔 바나나 "
         "물병 표백제통 그릇 머그컵 전동드릴 나무토막 가위 마커펜 큰집게 더큰집게 스펀지벽돌").split()
PRINTED = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12}      # 겉에 글자나 그림이 있는 것
SEEN_DEG, SEEN_SHARE, MATCH_IOU = 40, 0.6, 0.5


def load(root):
    """[{scene, image, path, things: [{obj, view, share, box, box_visible, index}]}]"""
    out = []
    for scene in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        gt = json.loads((scene / "scene_gt.json").read_text())
        info = json.loads((scene / "scene_gt_info.json").read_text())
        for im, rows in gt.items():
            things = []
            for i, (r, more) in enumerate(zip(rows, info[im])):
                R = np.reshape(r["cam_R_m2c"], (3, 3))
                t = np.asarray(r["cam_t_m2c"], float)
                things.append(dict(obj=r["obj_id"], view=-R.T @ (t / np.linalg.norm(t)), share=more["visib_fract"], box=more["bbox_obj"], box_visible=more["bbox_visib"], index=i))
            out.append(dict(scene=scene.name, image=int(im), path=str(scene / "rgb" / f"{int(im):06d}.png"), things=things))
    return out


def name_of(obj):
    return NAMES[obj - 1] if NAMES else f"물건{obj}"


def pick_photos(data, obj, k, split=False):
    """(등록에 쓴 장면들, 사진들). 가장 잘 보이는 장면에서 보는 방향이 서로 가장 다른 k장.

    split: 장면이 많고 장면마다 사진이 적은 자료에서, 앞쪽 절반 장면에서 장면마다 가장 크게 보이는 1장씩
    """
    if split:
        names = sorted({d["scene"] for d in data})
        half, best = set(names[:len(names) // 2]), {}
        for d in data:
            for t in d["things"]:
                if d["scene"] in half and t["obj"] == obj and t["share"] > 0.9:
                    best.setdefault(d["scene"], []).append((t["box"][2] * t["box"][3], d["image"], d, t))
        rows = sorted((max(v, key=lambda r: r[:2]) for v in best.values()), key=lambda r: -r[0])[:k]
        return half, [r[2:] for r in rows]
    by_scene = {}
    for d in data:
        for t in d["things"]:
            if t["obj"] == obj and t["share"] > 0.95:
                by_scene.setdefault(d["scene"], []).append((d, t))
    if not by_scene:
        return set(), []
    scene = max(by_scene, key=lambda s: (len(by_scene[s]), s))
    rows = by_scene[scene]
    chosen = [max(range(len(rows)), key=lambda i: rows[i][1]["box"][2] * rows[i][1]["box"][3])]
    while len(chosen) < min(k, len(rows)):
        near = [max(rows[i][1]["view"] @ rows[c][1]["view"] for c in chosen) for i in range(len(rows))]
        chosen.append(int(np.argmin(near)))
    return {scene}, [rows[i] for i in chosen]


_rec, _views, _learned_in = None, {}, {}


def _setup(root, k, exact, only, engine=None, system="spotcv", split=False):
    global _rec, _views, _learned_in
    cv2.setNumThreads(1)
    from spotcv import LearnError, Recognizer
    if engine:
        from spotcv.recognize import recognizer
        both = recognizer._new_engines
        recognizer._new_engines = lambda: [e for e in both() if type(e).__name__.lower().startswith(engine)]
    data = load(root)
    _rec, _views, _learned_in = Recognizer() if system == "spotcv" else OpenCVOnly(), {}, {}
    for obj in only:
        scenes, photos = pick_photos(data, obj, k, split)
        for d, t in photos:
            image = cv2.imread(d["path"])
            hint = dict(mask=cv2.imread(str(Path(root) / d["scene"] / "mask_visib" / f"{d['image']:06d}_{t['index']:06d}.png"), 0) > 0) if exact else dict(box=_loose(t["box_visible"]))
            try:
                _rec.learn(name_of(obj), image, **hint)
                _views.setdefault(obj, []).append(t["view"])
            except LearnError:
                pass
        _learned_in[obj] = scenes


def _loose(box):
    x, y, w, h = box
    return x - 0.04 * w, y - 0.04 * h, 1.08 * w, 1.08 * h


def iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / (a[2] * a[3] + b[2] * b[3] - max(w, 0) * max(h, 0))


def one(d):
    image = cv2.imread(d["path"])
    start = time.perf_counter()
    found = _rec.detect(image)
    ms = (time.perf_counter() - start) * 1000
    rows, left = [], list(found)
    for t in d["things"]:
        name = name_of(t["obj"])
        hit = next((f for f in left if f.label == name and iou(f.box, t["box"]) >= MATCH_IOU), None)
        if hit is not None:
            left.remove(hit)
        if d["scene"] in _learned_in.get(t["obj"], ()) or t["obj"] not in _views:
            continue            # 등록한 장면에서 찾은 것은 세지 않아요.
        near = max(float(t["view"] @ v) for v in _views[t["obj"]])
        rows.append(dict(obj=t["obj"], hit=hit is not None, seen=bool(near >= np.cos(np.radians(SEEN_DEG)) and t["share"] >= SEEN_SHARE)))
    # 남은 답 가운데 그 물건 위에 있기는 한 것(자리만 헐거움)과 아주 틀린 것을 나눠요.
    there = lambda f: any(name_of(t["obj"]) == f.label and iou(f.box, t["box"]) >= 0.2 for t in d["things"])
    wrong = [("헐거움" if there(f) else "틀림", f.label, round(f.score, 2), f.data.get("source")) for f in left]
    return dict(rows=rows, wrong=wrong, right=len(found) - len(left), ms=ms, where=f"{d['scene']}/{d['image']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--n", type=int, default=60, help="잴 사진 수 (장면마다 고르게)")
    ap.add_argument("--offset", type=int, default=0, help="다른 사진을 고르려면 바꾸세요")
    ap.add_argument("--photos", type=int, default=5, help="물건마다 등록할 사진 수")
    ap.add_argument("--exact", action="store_true", help="상자 대신 정확한 마스크로 등록")
    ap.add_argument("--objects", choices=["all", "printed", "plain"], default="all")
    ap.add_argument("--engine", choices=["texture", "contour"], help="엔진 하나만")
    ap.add_argument("--system", choices=["spotcv", "opencv"], default="spotcv", help="opencv는 견줄 기준이에요 (opencv_only.py)")
    ap.add_argument("--split", action="store_true", help="장면이 많은 다른 자료(HOPE 등): 앞쪽 절반 장면에서 등록하고 뒤쪽 절반에서 재요")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    global NAMES
    data = load(a.root)
    if a.split:
        NAMES = []
    only = [o for o in sorted({t["obj"] for d in data for t in d["things"]}) if a.split or a.objects == "all" or (o in PRINTED) == (a.objects == "printed")]
    learned = {o: pick_photos(data, o, 1, a.split)[0] for o in only}     # 등록한 장면이 아닌 곳에 물건이 있는 사진만 재요.
    data = [d for d in data if any(learned.get(t["obj"]) and d["scene"] not in learned[t["obj"]] for t in d["things"])]
    step = max(len(data) // a.n, 1)
    work = data[a.offset % step::step][:a.n]
    setup = (a.root, a.photos, a.exact, only, a.engine, a.system, a.split)
    if "fork" in multiprocessing.get_all_start_methods():       # 등록은 한 번만 하고 나눠 써요.
        _setup(*setup)
        _rec.detect(np.zeros((64, 64, 3), np.uint8))
        options = dict(mp_context=multiprocessing.get_context("fork"))
    else:
        options = dict(initializer=_setup, initargs=setup)
    with ProcessPoolExecutor(a.jobs, **options) as pool:
        out = list(pool.map(one, work))
    rows = [r for o in out for r in o["rows"]]
    share = lambda rs: f"{sum(r['hit'] for r in rs):>4}/{len(rs):<4} ({sum(r['hit'] for r in rs) / max(len(rs), 1):.0%})"
    print(f"사진 {len(work)}장, 물건마다 등록 사진 최대 {a.photos}장, {'정확한 마스크' if a.exact else '상자'}로 등록\n{'':<14}{'본 적 있는 면':<18}모든 경우")
    for title, objs in [("모든 물건", set(only))] if a.split else [("글자·그림 있음", PRINTED), ("무늬 없음", set(range(1, 22)) - PRINTED)]:
        some = [r for r in rows if r["obj"] in objs]
        print(f"{title:<12}{share([r for r in some if r['seen']])}   {share(some)}")
    if a.verbose:
        for obj in only:
            some = [r for r in rows if r["obj"] == obj]
            print(f"  {name_of(obj):<10} {share([r for r in some if r['seen']])}   {share(some)}")
        for o in out:
            for w in o["wrong"]:
                print("  오인식", o["where"], *w)
    right, wrong, loose = sum(o["right"] for o in out), *(sum(w[0] == k for o in out for w in o["wrong"]) for k in ("틀림", "헐거움"))
    print(f"답 {right + wrong + loose}개 가운데 맞음 {right}, 물건은 맞지만 자리가 헐거움 {loose}, 틀림 {wrong} → 이름이 맞은 비율 {(right + loose) / max(right + wrong + loose, 1):.1%}")
    print(f"한 장에 중앙값 {np.median([o['ms'] for o in out]):.0f}ms (코어 1개, 등록 사진 {sum(map(len, _views.values())) if _views else '?'}장)")


if __name__ == "__main__":
    main()
