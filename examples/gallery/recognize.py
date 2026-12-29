"""사진 한 장씩으로 물건을 등록하고, 어질러진 선반에서 찾아요.

    python examples/gallery/recognize.py [결과 폴더]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import spotcv
from spotcv import datasets

NAMES = ["tea", "juice", "tuna", "berry"]
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "docs" / "images"

# 1. 등록: 고른 배경에 물건만 놓고 찍은 사진이면 상자도 필요 없어요.
rec = spotcv.Recognizer()
photos = {name: datasets.make_scene([name], [(480, 360, 2.0)], "white").image for name in NAMES}
for name, photo in photos.items():
    rec.learn(name, photo)

# 2. 찾기: 크기가 다르고, 돌아가 있고, 여러 개여도 돼요.
shelf = datasets.load("shelf").image
found = rec.detect(shelf)
print(found)
for d in found:
    print(f"  {d.label:6} 점수 {d.score:.2f}  자리 ({d.center[0]:.0f}, {d.center[1]:.0f})  각도 {round(d.angle) % 360}도")

# 3. 그림: 왼쪽은 등록한 사진, 오른쪽은 찾은 결과
thumbs = [cv2.resize(photo, (240, 180), interpolation=cv2.INTER_AREA) for photo in photos.values()]
for name, thumb in zip(NAMES, thumbs):
    cv2.putText(thumb, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
picture = np.hstack([np.vstack(thumbs), found.draw(shelf)])
folder.mkdir(parents=True, exist_ok=True)
cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(folder / "recognize.jpg")
