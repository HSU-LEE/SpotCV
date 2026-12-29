"""비스듬히, 그늘지게 찍은 종이를 찾아서 복사기로 읽은 것처럼 반듯하고 하얗게 펴요. 그림의 색은 그대로 남아요.

    python examples/gallery/document_scan.py [결과 폴더]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import spotcv
from spotcv import datasets

HEIGHT = 720
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "docs" / "images"

# 책상 위의 A4 종이에, 왼쪽 아래로 그늘을 드리워요.
photo = datasets.load("document").image
yy, xx = np.mgrid[:720, :960]
photo = (photo * (0.5 + 0.5 / (1 + np.exp((yy - xx - 40) / 40)))[..., None]).astype(np.uint8)

page = spotcv.find_document(photo)      # 네 귀퉁이만 필요할 때. 없으면 None이에요.
if page is None:
    sys.exit("문서를 찾지 못했어요")
flat = spotcv.scan(photo)               # 찾고, 펴고, 그늘까지 없애요.
print(f"문서: 점수 {page.score:.2f}, 귀퉁이 {page.polygon.round().astype(int).tolist()}")
print(f"짐작한 가로세로 비율 {page.data['aspect']:.2f} (A4는 {210 / 297:.2f}), 편 그림 {flat.shape[1]}x{flat.shape[0]}")

flat = cv2.resize(flat, (round(flat.shape[1] * HEIGHT / flat.shape[0]), HEIGHT), interpolation=cv2.INTER_AREA)
picture = np.hstack([spotcv.draw(photo, [page]), np.full((HEIGHT, 12, 3), 160, np.uint8), flat])
picture = cv2.resize(picture, (1200, round(HEIGHT * 1200 / picture.shape[1])), interpolation=cv2.INTER_AREA)
folder.mkdir(parents=True, exist_ok=True)
cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(folder / "document_scan.jpg")
