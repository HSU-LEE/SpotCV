"""QR 코드의 글과 ArUco 마커의 번호를 읽어요. 돌아가 있거나 여러 개여도 한 번에요.

    python examples/gallery/codes_markers.py [결과 폴더]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import spotcv
from spotcv import datasets

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "docs" / "images"

labels = datasets.load("codes").image
codes = spotcv.CodeDetector().detect(labels)
for d in codes:
    print(f"  {d.label}: {d.data['text']!r}  각도 {d.angle or 0:.0f}도")
    d.label = d.data["text"]            # 그림에는 종류 대신 담긴 글을 써요.

# 마커는 만들 때 고른 묶음(dictionary)을 그대로 적어야 읽을 수 있어요.
board = datasets.load("markers").image
markers = spotcv.MarkerDetector(dictionary="4x4_50").detect(board)
print(f"코드 {len(codes)}개, 마커 {len(markers)}개: 번호 {sorted(d.data['id'] for d in markers)}")

picture = np.hstack([codes.draw(labels), markers.draw(board)])
picture = cv2.resize(picture, (1200, 450), interpolation=cv2.INTER_AREA)
folder.mkdir(parents=True, exist_ok=True)
cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(folder / "codes_markers.jpg")
