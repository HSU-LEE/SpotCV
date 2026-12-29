"""사진첩에서 같은 장면의 사진을 찾아요. 돌아가고, 어둡고, 흐려진 사진으로 물어봐도 돼요.

    python examples/gallery/image_search.py [결과 폴더]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import spotcv
from spotcv import datasets

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "docs" / "images"

# 사진첩: 예제 그림들과, 같은 책상을 물건만 옮겨서 찍은 사진
album = {name: datasets.load(name).image for name in datasets.names()}
album["desk 2"] = datasets.make_scene(["notebook", "book", "mug", "phone", "tea"], seed=3).image
index = spotcv.ImageIndex()
for name, image in album.items():
    index.add(name, image)

query, _ = datasets.augment(album["desk"], seed=2, rotation=25, light=0.4)
hits = index.query(query, top=4)
print(f"사진 {len(album)}장에서 찾기")
for hit in hits:
    print(f"  {hit.key:12} 점수 {hit.score:.2f}  {'같은 장면이나 물건이 있어요' if hit.same else '아니에요'}")


def card(image, text, color):
    """테두리와 이름을 붙인 작은 사진"""
    small = cv2.resize(image, (224, 168), interpolation=cv2.INTER_AREA)
    out = cv2.copyMakeBorder(small, 34, 8, 8, 8, cv2.BORDER_CONSTANT, value=color)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


cards = [card(query, "query", (150, 90, 40))]
cards += [card(album[h.key], f"{h.key}  {h.score:.2f}", (70, 140, 50) if h.same else (130, 130, 130)) for h in hits]
folder.mkdir(parents=True, exist_ok=True)
cv2.imencode(".jpg", np.hstack(cards), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(folder / "image_search.jpg")
