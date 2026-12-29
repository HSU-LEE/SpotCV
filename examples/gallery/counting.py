"""컨베이어를 지나가는 상자를 이름별로 세고, 검사 구역에 있는 것과 머문 시간을 봐요.

    python examples/gallery/counting.py [결과 폴더]
"""
import sys
from pathlib import Path

import cv2

import spotcv
from spotcv import datasets

FPS = 30
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "docs" / "images"

# 상자마다 색이 달라서 빠른 ColorDetector로 충분해요. min_area로 상자에 찍힌 작은 그림은 빼요.
# 색이 비슷한 상자들이라면 Recognizer에 사진을 등록해서 쓰세요.
boxes = spotcv.ColorDetector({"tea": (96, 150, 60), "juice": (70, 150, 236), "tuna": (176, 136, 84), "berry": (150, 110, 200)}, min_area=9000)

# 선은 "in" 방향이 있어요. 아래에서 위로 그으면 왼쪽에서 오른쪽으로 건너는 것이 in이에요.
line = spotcv.LineCounter((640, 680), (640, 90))
gate = spotcv.ZoneCounter(spotcv.Zone([(130, 150), (450, 150), (450, 570), (130, 570)], "검사"))

tracker = spotcv.Tracker(fps=FPS)
for i, (image, _) in enumerate(datasets.video("conveyor", 122)):
    tracks = tracker.update(boxes.detect(image), image)
    now = i / FPS                       # 녹화한 영상이면 화면 번호로 시각을 계산해요.
    for event in line.update(tracks) + gate.update(tracks, now=now):
        print(f"  {now:4.1f}초  {event.kind:5}  #{event.id} {event.label}")

print("선을 건넌 수:", line.counts)
print("지금 구역 안:", gate.inside)

picture = line.draw(spotcv.draw(gate.draw(image), [t for t in tracks if t.visible]))
folder.mkdir(parents=True, exist_ok=True)
cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(folder / "counting.jpg")
