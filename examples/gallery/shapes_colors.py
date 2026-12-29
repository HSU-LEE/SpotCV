"""인식기 두 개를 함께 써서 "빨간 원", "파란 삼각형"처럼 불러요. 등록은 필요 없어요.

    python examples/gallery/shapes_colors.py [결과 폴더]
"""
import sys
from pathlib import Path

import cv2

import spotcv
from spotcv import datasets

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "docs" / "images"
image = datasets.load("shapes").image

shapes = spotcv.detect(image, "shape")
colors = spotcv.detect(image, "color")

# 도형마다 가장 많이 겹치는 색 덩어리를 찾아 이름을 합쳐요.
named = spotcv.Results()
for shape in shapes:
    color = max(colors, key=shape.iou, default=None)
    if color is not None and shape.iou(color) > 0.5:
        shape.label = f"{color.label} {shape.label}"
    named.append(shape)

print(f"도형 {len(shapes)}개, 색 덩어리 {len(colors)}개")
for d in named:
    print(f"  {d.label:18} 점수 {d.score:.2f}  넓이 {d.area:.0f}px")
print("빨간 것만:", [d.label for d in named if d.label.startswith("red")])

folder.mkdir(parents=True, exist_ok=True)
cv2.imencode(".jpg", named.draw(image), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(folder / "shapes_colors.jpg")
