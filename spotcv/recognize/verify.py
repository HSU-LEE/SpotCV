"""엔진이 찾은 자리가 색만 다른 형제 제품은 아닌지 다시 봐요.

무늬와 윤곽만 보면 판형이 같은 초록 상자와 파란 상자는 같은 물건이에요.
색이 "얼마나 맞는지"는 조명, 그늘, 반사 때문에 실제 사진에서 크게 흔들려요.
그래서 색이 "뚜렷이 다른" 칸이 얼마나 되는지를 봐요. 진짜라면 조명이 달라져도 그런 칸은 적어요.
"""
from __future__ import annotations

import cv2
import numpy as np

SIDE = 32               # 물건을 긴 변이 이만큼인 칸으로 나눠 봐요. 글자의 획이 아니라 바탕색을 보려고요.
COLORFUL = 0.07         # 채널 비율이 회색에서 이만큼 떨어져 있으면 색조가 있는 칸이에요.
DARK = 24               # 이보다 어두우면 색조를 믿을 수 없어요.
FULL = 247              # 이보다 밝으면 색이 하얗게 날아갔을 수 있어서, 색이 옅어졌다고 다른 색으로 보지 않아요.
TURNED = np.cos(np.radians(50))     # 색조가 이보다 벌어지면 다른 색이에요. 전등 색이 바뀌는 정도로는 넘지 않아요.
APART = 0.15            # 회색이던 칸에 색이 들거나 색이 빠질 때, 채널 비율이 이만큼 달라지면 다른 색이에요. 색이 있는 전등은 0.07쯤 바꿔요.
FEW = 12                # 칸이 이보다 적으면 그 색으로는 판단하지 않아요.
MOST = 0.6              # 칸의 이만큼 넘게 색이 다르면 형제 제품이에요. 절반까지는 다른 것에 가려졌을 수 있어요.
FADED = 0.85            # 색이 빠진 칸은 이만큼 넘게. 센 빛을 받은 진짜 물건도 0.75까지 색이 빠져 보여요.


def other_color(bgr, view, matrix) -> bool:
    """찾은 자리에 보이는 것이 등록한 물건과 뚜렷이 다른 색인지"""
    h, w = view.mask.shape
    k = min(SIDE / max(h, w), 1.0)
    size = max(round(w * k), 1), max(round(h * k), 1)
    mask = cv2.resize(view.mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.9
    known, a, _ = _tint(cv2.resize(view.image, size, interpolation=cv2.INTER_AREA)[mask])
    # 찾은 자리를 등록한 사진의 모양으로 펴요. 네 배 촘촘하게 편 뒤 평균을 내서 계단을 막아요.
    fine = size[0] * 4, size[1] * 4
    to_view = np.diag([w / fine[0], h / fine[1], 1.0])
    flat = cv2.warpPerspective(bgr, np.asarray(matrix, float) @ to_view, fine, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    seen, b, bright = _tint(cv2.resize(flat, size, interpolation=cv2.INTER_AREA)[mask])
    apart = np.linalg.norm(known - seen, axis=1) > APART
    colorful, vivid = a > COLORFUL, b > COLORFUL
    if colorful.sum() >= FEW:
        turned = vivid & ((known * seen).sum(1) < TURNED * a * b)
        if turned[colorful].mean() > MOST or (turned | apart & ~vivid & (bright < FULL))[colorful].mean() > FADED:
            return True
    # 물건이 대부분 무채색이면 거기에 색이 들었는지 봐요.
    return bool((~colorful).sum() >= max(FEW, colorful.sum()) and apart[~colorful].mean() > MOST)


def _tint(color):
    """(밝기를 뺀 색의 방향과 크기, 크기, 가장 밝은 채널). 회색은 0이에요."""
    color = color.astype(np.float32)
    top = color.max(1)
    ratio = color / np.maximum(color.sum(1, keepdims=True), 1) - 1 / 3
    ratio[top < DARK] = 0
    return ratio, np.linalg.norm(ratio, axis=1), top
