"""움직이는 것을 찾아 번호를 붙이고, 지나온 길을 그려요. 무엇인지 몰라도 돼요.

    python examples/gallery/tracking.py [결과 폴더]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import spotcv
from spotcv import datasets
from spotcv.drawing import color_of

FPS = 30
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "docs" / "images"

# 화면마다 달라진 곳을 찾고(MotionDetector), 앞 화면과 이어 줘요(Tracker).
detector, tracker = spotcv.MotionDetector(), spotcv.Tracker(fps=FPS)
trails = {}
for count, (image, _) in enumerate(datasets.video("crossing", 67), 1):
    tracks = tracker.update(detector.detect(image), image)
    for t in tracks:
        if t.visible:
            trails.setdefault(t.id, []).append(t.center)

print(f"화면 {count}장에서 움직인 것 {len(trails)}개")
for t in tracks:
    print(f"  #{t.id}  {t.hits}번 봤음  속도 {np.hypot(*t.velocity):.0f}px/초")

# 마지막 화면 위에 지나온 길을 먼저, 그 위에 번호를 그려요.
picture = image.copy()
for id, trail in trails.items():
    cv2.polylines(picture, [np.int32(trail)], False, color_of(id), 3, cv2.LINE_AA)
picture = spotcv.draw(picture, tracks)
folder.mkdir(parents=True, exist_ok=True)
cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(folder / "tracking.jpg")
