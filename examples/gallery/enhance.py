"""어둡고 누런 사진과 안개 낀 사진을 살려요. 무엇이 문제인지는 enhance()가 스스로 재요.

    python examples/gallery/enhance.py [결과 폴더]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import spotcv
from spotcv import datasets

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "docs" / "images"
good = datasets.load("desk").image
rng = np.random.default_rng(0)

# 밤에 전등 아래서 찍은 사진(어둡고 누럼)과 안개 낀 사진 만들기
dark = np.clip(good * [0.2, 0.3, 0.38] + rng.normal(0, 1.5, good.shape), 0, 255).astype(np.uint8)
fog = np.linspace(0.8, 0.4, len(good))[:, None, None]
foggy = np.clip(good * (1 - fog) + 215 * fog, 0, 255).astype(np.uint8)

pairs = [("dark", dark, "enhance()", spotcv.enhance.enhance(dark)),
         ("foggy", foggy, "dehaze()", spotcv.enhance.dehaze(foggy))]


def panel(image, text):
    out = cv2.resize(image, (600, 450), interpolation=cv2.INTER_AREA)
    cv2.rectangle(out, (0, 0), (24 + 14 * len(text), 36), (40, 40, 40), -1)
    cv2.putText(out, text, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return out


for before, bad, after, fixed in pairs:
    print(f"{before:6} 밝기 {bad.mean():.0f} -> {fixed.mean():.0f}, 대비 {bad.std():.0f} -> {fixed.std():.0f}  ({after})")
picture = np.vstack([np.hstack([panel(bad, before), panel(fixed, after)]) for before, bad, after, fixed in pairs])
folder.mkdir(parents=True, exist_ok=True)
cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(folder / "enhance.jpg")
