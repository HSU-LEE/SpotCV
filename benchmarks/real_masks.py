"""상자만 보고 물건을 얼마나 정확히 오려 내는지 실제 사진으로 재요. 자료는 real_photos.py와 같아요.

  python benchmarks/real_masks.py 풀어놓은곳/test --per 6
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import real_photos as R
import cv2
import numpy as np


def one(job):
    from spotcv import LearnError
    from spotcv.recognize.segment import cut_out_with_quality
    path, mask_path, obj, box = job
    cv2.setNumThreads(1)
    image, true = cv2.imread(path), cv2.imread(mask_path, 0) > 0
    # 오려 낸 그림이 어디였는지 알아내려고 좌표를 색으로 바꾼 그림을 쓰지 않고, 같은 자리를 다시 찾아요.
    try:
        view, quality, _ = cut_out_with_quality(image, box=box)
    except LearnError as e:
        return obj, 0.0, 0.0, 0.0, str(e)
    at = cv2.minMaxLoc(cv2.matchTemplate(image, view.image, cv2.TM_SQDIFF))[2]
    h, w = view.mask.shape
    truth = true[at[1]:at[1] + h, at[0]:at[0] + w]
    both = (truth & view.mask).sum()
    return obj, both / (truth | view.mask).sum(), both / max(truth.sum(), 1), quality, ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--per", type=int, default=6, help="물건마다 사진 수")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    data, jobs = R.load(a.root), []
    for obj in range(1, 22):
        rows = [(d, t) for d in data for t in d["things"] if t["obj"] == obj and t["share"] > 0.95 and min(t["box"][2:]) >= 40]
        step = max(len(rows) // a.per, 1)
        for d, t in rows[a.offset % step::step][:a.per]:
            scene = Path(d["path"]).parents[1]
            jobs.append((d["path"], str(scene / "mask_visib" / f"{d['image']:06d}_{t['index']:06d}.png"), obj, R._loose(t["box_visible"])))
    with ProcessPoolExecutor(a.jobs) as pool:
        out = list(pool.map(one, jobs))
    for obj in range(1, 22):
        some = [r for r in out if r[0] == obj]
        if some:
            print(f"  {R.NAMES[obj - 1]:<10} 겹침 {np.mean([r[1] for r in some]):.2f} (최저 {min(r[1] for r in some):.2f})  담은 비율 {np.mean([r[2] for r in some]):.2f}  품질 {np.mean([r[3] for r in some]):.2f}")
    print(f"전체 {len(out)}장: 겹침 {np.mean([r[1] for r in out]):.3f}, 담은 비율 {np.mean([r[2] for r in out]):.3f}, 겹침 0.8 미만 {sum(r[1] < .8 for r in out)}장, 실패 {sum(bool(r[4]) for r in out)}장")


if __name__ == "__main__":
    main()
