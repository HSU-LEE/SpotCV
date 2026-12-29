"""정상일 때의 사진과 견주어 달라진 곳을 찾아요. 카메라가 조금 움직이고 밝기가 달라져도 돼요.

    python examples/gallery/difference.py [결과 폴더]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import spotcv
from spotcv import datasets

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "docs" / "images"

# 정상: 물건 여섯 개. 오늘: 열쇠가 없어지고, 동전이 새로 생기고, 카메라가 조금 돌아갔어요.
things = ["notebook", "book", "mug", "phone", "tea", "key"]
spots = [(170, 200, 1, 6), (420, 190, 1, -8), (680, 170, 1.1), (840, 380, 1, -12), (560, 520, 1), (230, 560, 1.2, 20)]
normal = datasets.make_scene(things, spots).image
today = datasets.make_scene([*things[:-1], "coin"], [*spots[:-1], (380, 440, 1.2)]).image
today, _ = datasets.augment(today, seed=4, rotation=3, scale=(0.97, 1.0), perspective=0.02, light=0.15, blur=0.5, noise=3)

changed = spotcv.difference(today, normal)
print(f"달라진 곳 {len(changed)}개")
for d in changed:
    print(f"  상자 {[round(v) for v in d.box]}  달라진 정도 {d.data['contrast']:.0f}")

picture = np.hstack([normal, spotcv.draw(today, changed)])
picture = cv2.resize(picture, (1200, 450), interpolation=cv2.INTER_AREA)
folder.mkdir(parents=True, exist_ok=True)
cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(folder / "difference.jpg")
