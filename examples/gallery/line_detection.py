"""곧은 선을 찾아 방향별로 나눠요. 도로의 선, 선반, 벽의 모서리 같은 것에 써요.

    python examples/gallery/line_detection.py [결과 폴더]
"""
import sys
from pathlib import Path

import cv2

import spotcv
from spotcv import datasets

COLORS = {"가로": (40, 60, 230), "세로": (230, 120, 20)}
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "docs" / "images"
image = datasets.load("chessboard").image

lines = spotcv.LineDetector(min_length=40).detect(image)


picture = image // 2 + 110              # 선이 잘 보이게 바탕을 옅게
counts = dict.fromkeys(COLORS, 0)
for d in lines:
    name = "세로" if 45 < d.angle < 135 else "가로"       # angle은 0 이상 180 미만, 가로선이 0이에요.
    counts[name] += 1
    start, end = (tuple(round(v) for v in d.data[k]) for k in ("start", "end"))
    cv2.line(picture, start, end, COLORS[name], 3, cv2.LINE_AA)
print(f"선 {len(lines)}개:", counts)
print(f"가장 긴 선: {max(d.data['length'] for d in lines):.0f}px")

folder.mkdir(parents=True, exist_ok=True)
cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(folder / "line_detection.jpg")
