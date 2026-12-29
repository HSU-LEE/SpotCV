"""한자리에서 돌려 가며 찍은 사진 세 장을 한 장으로 이어요. 순서는 섞여 있어도 돼요.

    python examples/gallery/panorama.py [결과 폴더]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import spotcv
from spotcv import datasets

W, H, FOCAL = 640, 560, 900             # 가상 카메라의 사진 크기와 초점 거리(px)
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "docs" / "images"
things = ["book", "tea", "mug", "juice", "phone", "berry", "note", "coin", "notebook", "key", "tuna", "pencil"]
spots = [(180 + 230 * (i % 6), 235 + 275 * (i // 6), 1, 8 - 7 * (i % 3)) for i in range(12)]
wide = datasets.make_scene(things, spots, size=(1500, 740)).image


def shoot(degrees):
    """넓은 장면을 카메라를 옆으로 돌려서 찍은 사진"""
    turn = cv2.Rodrigues(np.array([0, np.radians(-degrees), 0]))[0]
    to_ray = np.linalg.inv([[FOCAL, 0, 750], [0, FOCAL, 370], [0, 0, 1.0]])
    camera = np.array([[FOCAL, 0, W / 2], [0, FOCAL, H / 2], [0, 0, 1.0]])
    return cv2.warpPerspective(wide, camera @ turn @ to_ray, (W, H), flags=cv2.INTER_AREA)


photos = [shoot(16), shoot(-16), shoot(0)]
panorama = spotcv.stitch(photos, crop=True)
print(f"{W}x{H} 사진 {len(photos)}장 -> {panorama.shape[1]}x{panorama.shape[0]} 한 장")

top = np.hstack([cv2.copyMakeBorder(cv2.resize(p, (392, 343), interpolation=cv2.INTER_AREA), 4, 8, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in photos])
bottom = cv2.resize(panorama, (1200, round(panorama.shape[0] * 1200 / panorama.shape[1])), interpolation=cv2.INTER_AREA)
folder.mkdir(parents=True, exist_ok=True)
cv2.imencode(".jpg", np.vstack([top, bottom]), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(folder / "panorama.jpg")
