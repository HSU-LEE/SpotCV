"""비스듬히 찍은 책상을 위에서 내려다본 그림으로 바꾸고, 물건 사이의 실제 거리를 재요.

    python examples/gallery/top_view.py [결과 폴더]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import spotcv
from spotcv import datasets

TABLE = 800, 600                        # 책상의 실제 크기(mm)
CORNERS = [(250, 120), (730, 90), (930, 610), (40, 660)]        # 사진에서 책상 네 귀퉁이(px). 직접 찍거나 마커로 알아내요.
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "docs" / "images"

# 비스듬히 찍은 사진 만들기
desk = datasets.load("desk").image
view = cv2.getPerspectiveTransform(np.float32([(0, 0), (960, 0), (960, 720), (0, 720)]), np.float32(CORNERS))
photo = cv2.warpPerspective(desk, view, (960, 720), flags=cv2.INTER_AREA, borderValue=(74, 66, 62))

# 화면의 네 점과 실제 좌표를 짝지으면 준비 끝
plane = spotcv.PlaneMap.from_points(CORNERS, [(0, 0), (TABLE[0], 0), TABLE, (0, TABLE[1])])

rec = spotcv.Recognizer()
for name in ["book", "tea"]:
    rec.learn(name, datasets.make_scene([name], [(480, 360, 2.0)], "white").image)
found = rec.detect(photo)
book, tea = found.best("book"), found.best("tea")
if book is None or tea is None:
    sys.exit(f"물건을 찾지 못했어요: {found}")
far = plane.distance(book, tea)
print("책의 자리(mm):", plane.to_world(book).round().tolist(), " 차 상자의 자리(mm):", plane.to_world(tea).round().tolist())
print(f"둘 사이의 거리: {far:.0f}mm")

# 1mm가 1.2px이 되게 펴면 960x720. 실제 좌표에 1.2를 곱하면 그림의 자리예요.
flat = plane.top_view(photo, scale=1.2, area=(0, 0, *TABLE))
a, b = (tuple(np.rint(plane.to_world(d) * 1.2).astype(int).tolist()) for d in (book, tea))
cv2.arrowedLine(flat, a, b, (255, 255, 255), 6, cv2.LINE_AA, tipLength=0.05)
cv2.arrowedLine(flat, a, b, (40, 40, 215), 3, cv2.LINE_AA, tipLength=0.05)
middle = (a[0] + b[0]) // 2 + 16, (a[1] + b[1]) // 2
for color, thick in (((255, 255, 255), 8), ((40, 40, 215), 2)):
    cv2.putText(flat, f"{far:.0f} mm", middle, cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, thick, cv2.LINE_AA)
picture = cv2.resize(np.hstack([found.draw(photo), flat]), (1200, 450), interpolation=cv2.INTER_AREA)
folder.mkdir(parents=True, exist_ok=True)
cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(folder / "top_view.jpg")
