"""움직임 찾기. 배경 사진과 다른 곳, 또는 영상에서 스스로 배운 배경과 다른 곳을 찾아요.

    MotionDetector(background=빈_책상).detect(사진)       # 빈 책상과 견주어 새로 놓이거나 없어진 것
    d = MotionDetector()                                  # 영상: 화면마다 차례대로 d.detect(frame)

밝기만 달라진 곳(노출, 부드러운 그림자, 조명)은 움직임으로 보지 않아요. 색이 달라졌거나, 새 가장자리가 생겼거나,
그림자라기에는 너무 어둡거나 밝은 곳만 증거로 쓰고, 그 증거가 둘러싼 안쪽을 물건으로 봐요.

알아 둘 것
  - 붙어 있는 물건은 한 덩어리로 찾아요. 따로 있다가 붙은 것은 Tracker가 나눠서 번호를 지켜요.
  - 컨베이어처럼 무늬가 흘러가는 배경은 무늬가 옅을 때만 돼요. 물건이 없을 때의 사진을 background로 주면 훨씬 나아요
    (처음부터 물건이 실려 있으면 그 자리가 배경에 섞여서, 배경이 드러날 때까지 틀려요). 물결이나 흔들리는 나무처럼 진한 무늬가 움직이면 그것도 찾아요.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..errors import ImageError
from ..image import as_bgr, fit_within, to_original
from ..registry import Detector, register
from ..types import Detection

__all__ = ["MotionDetector"]

WORK = 640              # 긴 변을 이만큼으로 줄여서 견줘요. 아래의 px는 모두 이 크기에서예요.
BLUR = 1.0              # 견주기 전에 잡음을 줄이는 흐림(표준편차 px)
WIGGLE = np.ones((3, 3), np.uint8)      # 맞춘 뒤에도 남는 1px 안의 어긋남은 봐줘요.
# --- 다르다고 보는 기준. 밝기는 0~255
CHROMA = 12.0           # 밝기를 맞춘 뒤의 색 차이
SLOPE = 6.0             # 새로 생기거나 없어진 가장자리의 1px당 밝기 변화. 부드러운 그림자의 테두리는 이보다 완만해요.
SLOPE_REL = 0.03        # 밝은 곳은 그림자의 테두리도 그만큼 진해요.
DARK, BRIGHT = 0.45, 1.7        # 배경의 이 배보다 어둡거나 밝으면 그림자나 조명으로 보지 않아요.
LEVEL = 25.0            # 단, 밝기 차이가 이보다 커야 해요. 아주 어두운 곳은 배율이 쉽게 커져요.
SURE = 5.0              # 화면의 잡음(표준편차)의 이만큼은 넘어야 해요.
BAND = 32               # 증거를 재는 가로 띠의 높이(px)
# --- 화면 전체의 변화
GAIN = 0.4, 2.5         # 노출이 이 배보다 더 달라지면 견줄 수 없어요.
SHIFT = 3.0             # 카메라의 흔들림을 맞춰 주는 한계(px)
CHANGED_MAX = 0.5       # 화면의 이만큼이 달라졌으면 물건이 아니라 카메라나 조명이 바뀐 거예요.
CELLS, STEEP = 8, 3.0   # 배경의 무늬가 제자리에 있는지 가로세로 이만큼의 칸으로 나눠 확인해요. STEEP보다 가파른 곳(1px당)이 무늬예요.
GONE, KEPT, KEPT_MAX = 0.3, 0.85, 0.25      # 무늬가 GONE보다 덜 남은 칸은 어긋났고, KEPT보다 더 남은 칸은 제자리예요. 카메라가 움직이면 제자리인 칸이
                                            # KEPT_MAX도 안 돼요. 그보다 많으면 카메라가 아니라 컨베이어처럼 화면 속의 큰 것이 움직이는 거예요.
# --- 배경 배우기
LEARN = 0.05            # 달라지지 않은 곳의 배경을 화면마다 이만큼씩 고쳐요.
SAME = 12.0             # 앞 화면과 밝기 차이가 이 안이면 그대로 있는 거예요.
SETTLED = 10            # 드러난 곳이 이만큼의 화면 동안 그대로이고, 지금 배경이 보였던 것보다 오래 보였으면 이쪽이 배경일 수 있어요.
TRACE = 0.25            # 그 둘레의 이만큼에서 배경의 뚜렷한 테두리가 지금은 없어야 물건이 떠난 자리예요.


@register("motion")
class MotionDetector(Detector):
    """배경과 달라진 곳. label은 "motion", polygon은 실제 윤곽, data["share"]는 화면에서 차지하는 넓이의 비율이에요.

    note에는 마지막 화면을 견줄 수 없었던 이유가 있어요(없으면 빈 글자).
    """

    def __init__(self, background=None, min_area: float = 0.0005, fade: int = 300):
        """background: 아무것도 없을 때의 사진. 없으면 영상을 보며 배워요(첫 화면은 언제나 빈 목록).
        min_area: 화면 넓이의 이 비율보다 작은 것은 버려요. 0.0005는 640x480에서 12x12px쯤이에요.
        fade: 배경을 배울 때, 멈춘 것이 이만큼의 화면이 지나면 배경이 돼요. background가 있으면 쓰지 않아요.
        """
        if not 0 < min_area < 1:
            raise ValueError("min_area는 화면 넓이의 비율이라 0과 1 사이여야 해요")
        if fade < 1:
            raise ValueError("fade는 1 이상이어야 해요")
        self.background = None if background is None else as_bgr(background).copy()
        self.min_area, self.fade = min_area, fade
        self.reset()

    def reset(self):
        """배운 배경을 잊어요. 준 배경 사진은 그대로예요."""
        self.note = ""
        self._ref = self._last = self._still = self._shape = None

    def _detect(self, bgr):
        small = _soften(fit_within(bgr, WORK)[0])
        if self._shape != bgr.shape:
            self.reset()
            if self.background is not None:
                self._ref = self._fit_background(bgr.shape, small.shape)
            self._shape = bgr.shape
            if self.background is None:
                self._relearn(small)
                return []
        self.note = ""
        gain = _gain(small, self._ref)
        if gain is None:
            return self._lost(small, "배경과 밝기가 너무 달라요")
        ref = np.clip(self._ref * gain, 0, 255)
        shift = _shift(small, ref)
        here = cv2.warpAffine(small, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), small.shape[1::-1],
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        a, b = _gray(here), _gray(ref)
        slopes, slopes0 = _slopes(a), _slopes(b)
        strength, differs = _evidence(here, ref, a, b, slopes, slopes0)
        mask = _bodies(strength > 1, differs)
        if mask.mean() > CHANGED_MAX or _misplaced(slopes, slopes0):
            return self._lost(small, "배경과 맞지 않아요. 카메라가 움직였거나 조명이 바뀌었어요")

        found = []
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]:
            x, y, w, h = cv2.boundingRect(contour)
            body = np.zeros((h, w), np.uint8)
            cv2.drawContours(body, [contour], -1, 1, cv2.FILLED, offset=(-x, -y))
            area = body.mean() * (w * h) / mask.size
            if area < self.min_area:
                continue
            place = slice(y, y + h), slice(x, x + w)
            if self.background is None and _left_behind(contour, slopes, slopes0):
                self._ref[place][body > 0] = (here / gain)[place][body > 0]
                mask[place][body > 0] = 0
                continue
            proof = strength[place][(body > 0) & (strength[place] > 1)]
            polygon = cv2.approxPolyDP(contour, 0.7, True)
            if len(polygon) < 3 or not proof.size:
                continue
            found.append(Detection("motion", 1 - 0.5 / float(proof.mean()), to_original(polygon.reshape(-1, 2) + shift, small.shape, bgr.shape),
                                   data={"share": round(float(area), 5)}))
        if self.background is None:
            self._learn(here, a, gain, mask, slopes, slopes0)
        return found

    def _fit_background(self, shape, small_shape):
        h, w = self.background.shape[:2]
        if abs(w * shape[0] / (h * shape[1]) - 1) > 0.02:
            raise ImageError(f"배경 사진({w}x{h})과 그림({shape[1]}x{shape[0]})의 가로세로 비율이 달라요. 같은 카메라로 배경을 다시 찍어 주세요")
        ref = cv2.resize(self.background, small_shape[1::-1], interpolation=cv2.INTER_AREA)
        return _soften(ref)

    def _lost(self, small, why):
        self.note = why
        if self.background is None:
            self._relearn(small)
        return []

    def _relearn(self, small):
        self._ref, self._last, self._seen = small, _gray(small), 1
        self._still = np.zeros(small.shape[:2], np.int32)       # 배경과 다른 채로 그대로 있는 화면 수
        self._shown = np.ones(small.shape[:2], np.int32)        # 지금의 배경이 실제로 보인 화면 수

    def _learn(self, here, a, gain, mask, slopes, slopes0):
        """배경을 지금의 밝기에 맞추고, 달라지지 않은 곳과 fade만큼 멈춰 있던 곳을 배워요. a는 here의 밝기"""
        self._seen += 1
        still = (cv2.blur(cv2.absdiff(a, self._last), (5, 5)) < SAME).astype(np.uint8)
        self._still = (self._still + 1) * (mask & still)
        self._shown += mask == 0
        cv2.accumulateWeighted(a, self._last, LEARN, still)     # 앞 화면을 조금씩 섞은 것과 견줘서 느린 움직임도 알아채요.
        cv2.copyTo(a, 1 - still, self._last)
        near = cv2.dilate(mask, np.ones((5, 5), np.uint8))      # 물건의 흐린 테두리가 배경에 스미지 않게
        self._ref = self._ref * gain
        cv2.accumulateWeighted(here, self._ref, max(1 / self._seen, LEARN), 1 - near)
        new = (self._still >= self.fade).astype(np.uint8) | self._uncovered(slopes, slopes0)
        cv2.copyTo(here, new, self._ref)
        cv2.copyTo(self._still, new, self._shown)

    def _uncovered(self, slopes, slopes0):
        """배경에 잘못 배운 물건이 떠나서 드러난 진짜 배경(0, 1). 다른 물건과 붙어 있어도 돼요.

        처음부터 있던 물건은 떠날 때까지만 보였으니, 드러난 곳이 그보다 오래 보이면 바꿔요. 막 멈춘 물건이나 천천히 지나가는 민무늬 물건도
        그럴 수 있어서, 배경에 있던 물건의 테두리가 사라진 것까지 확인해요.
        """
        calm = (self._still >= np.maximum(self._shown, SETTLED)).astype(np.uint8)
        out = np.zeros_like(calm)
        if not calm.any():
            return out
        light = _gray(self._ref)
        now, before = (cv2.dilate(cv2.magnitude(*s), np.ones((5, 5), np.uint8)) > SLOPE + SLOPE_REL * light for s in (slopes, slopes0))
        for contour in cv2.findContours(calm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]:
            x, y = contour[:, 0].T
            gone, new = np.mean(before[y, x] & ~now[y, x]), np.mean(now[y, x] & ~before[y, x])
            if gone > max(TRACE, new):
                cv2.drawContours(out, [contour], -1, 1, cv2.FILLED)
        return out & calm


def _soften(img):
    return cv2.GaussianBlur(img.astype(np.float32), (0, 0), BLUR)


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _gain(img, ref):
    """채널마다 노출이 몇 배가 되었는지. 너무 다르면 None. 물건이 화면 일부를 가려도 배경이 정해요."""
    a, b = img[::4, ::4].reshape(-1, 3), ref[::4, ::4].reshape(-1, 3)
    out = np.ones(3, np.float32)
    for c in range(3):
        ok = (b[:, c] < 250) & (b[:, c] > 8)        # 하얗게 날아간 곳과 새까만 곳은 배율을 알 수 없어요.
        if 2 * (a[ok, c] >= 250).sum() < ok.sum():          # 배경이 이번에 거의 다 날아갔으면 날아간 만큼이라도 맞춰요.
            ok &= a[:, c] < 250
        if ok.sum() < 30:
            continue
        ratio = np.sort(a[ok, c] / b[ok, c])
        g = ratio[len(ratio) // 2]
        for width in (0.2, 0.07):
            low, high = np.searchsorted(ratio, (g - width * g - 0.01, g + width * g + 0.01))
            g = ratio[(low + high) // 2]
        out[c] = g
    return out if GAIN[0] <= out.min() and out.max() <= GAIN[1] else None


def _shift(img, ref):
    """카메라가 흔들려 밀린 거리 (x, y) px. 달라지지 않은 곳만 보고, 밝기의 기울기로 풀어요(루카스-카나데)."""
    a, b = _gray(img), _gray(ref)
    gx, gy = _slopes(b)
    gx, gy, base = gx[::2, ::2], gy[::2, ::2], b[::2, ::2]
    steep = np.flatnonzero(gx * gx + gy * gy > 1.5 ** 2)        # 평평한 곳은 잡음뿐이에요.
    move = np.zeros(2)
    if len(steep) < 50:
        return move
    G = np.stack([np.take(gx, steep), np.take(gy, steep)], 1).astype(float)
    size, base = base.shape[::-1], np.take(base, steep)
    limit = 40.0
    for _ in range(6):
        moved = cv2.warpAffine(a, np.float32([[2, 0, move[0]], [0, 2, move[1]]]), size,      # 한 칸씩 건너뛰며
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        off = (np.take(moved, steep) - base).astype(float)
        use = np.abs(off) < limit
        seen = G[use]
        A = seen.T @ seen
        if len(seen) < 50 or np.linalg.cond(A) > 1e3:
            return np.zeros(2)
        step = np.linalg.solve(A, -seen.T @ off[use])
        move += np.clip(step, -1, 1)
        limit = max(limit / 1.6, 10.0)
        if np.abs(step).max() < 0.02:
            break
    return move if np.abs(move).max() <= SHIFT else np.zeros(2)


def _slopes(gray):
    return cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1 / 8)


def _outside(value, ref, light):
    """배경의 가까운 곳 어디와도 맞지 않는 만큼. light는 그 자리에 드리운 그림자나 조명의 배율"""
    lo, hi = cv2.erode(ref, WIGGLE), cv2.dilate(ref, WIGGLE)
    lo, hi = cv2.min(lo, cv2.multiply(lo, light)), cv2.max(hi, cv2.multiply(hi, light))
    return cv2.max(cv2.subtract(lo, value), cv2.subtract(value, hi))        # 안쪽이면 음수


def _noise(x, y):
    """두 그림이 다른 정도의 표준편차. 물건이 섞여 있어도 가운데의 값으로 짐작해요."""
    return 1.4826 * float(np.median(np.abs(x[::4, ::4] - y[::4, ::4])))


def _evidence(img, ref, a, b, slopes, slopes0):
    """(픽셀마다 다르다는 증거의 세기: 1을 넘으면 다름, 밝기까지 쳐서 조금이라도 다른 곳). a와 b는 밝기"""
    level = max(LEVEL, SURE * _noise(a, b))
    pairs = [(cv2.subtract(cv2.extractChannel(img, c), a), cv2.subtract(cv2.extractChannel(ref, c), b)) for c in (0, 2)]
    pairs = [(*p, max(CHROMA, SURE * _noise(*p)), 0.0) for p in pairs] + [(*p, max(SLOPE, SURE * _noise(*p)), SLOPE_REL) for p in zip(slopes, slopes0)]
    strength, differs = np.empty_like(a), np.empty(a.shape, bool)
    # 큰 배열을 거듭 훑으면 메모리를 기다리는 시간이 대부분이라, 가로 띠로 나눠서 한 띠씩 끝내요.
    for y in range(0, len(a), BAND):
        top = max(y - 1, 0)
        band, inner = slice(top, y + BAND + 1), slice(y - top, y - top + BAND)
        here, there = a[band], b[band]
        light = cv2.divide(here + 2, there + 2)
        far = cv2.max(cv2.subtract(cv2.erode(there, WIGGLE), here), cv2.subtract(here, cv2.dilate(there, WIGGLE)))
        extreme = cv2.max((1 - light) * (1 / (1 - DARK)), (light - 1) * (1 / (BRIGHT - 1)))
        most = cv2.min(extreme, far * (1 / level))
        for value, value0, least, relative in pairs:
            off = _outside(value[band], value0[band], light)
            most = cv2.max(most, off / np.maximum(SLOPE + relative * there, least) if relative else off * (1 / least))
        strength[y:y + BAND], differs[y:y + BAND] = most[inner], far[inner] > level / 2
    return strength, differs


def _bodies(strong, differs):
    """증거를 이어 붙이고 안쪽을 채운 마스크(0, 1)"""
    raw = cv2.medianBlur(strong.astype(np.uint8), 3)
    join = max(3, max(raw.shape) // 70) | 1
    pad = cv2.copyMakeBorder(raw, join, join, join, join, cv2.BORDER_CONSTANT, value=0)
    closed = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (join, join)))[join:-join, join:-join]
    # 테두리 안쪽. 화면 끝에 걸린 물건은 테두리가 열려 있으므로, 테두리와 화면 끝이 가둔 곳이 대부분 달라졌으면 안쪽으로 봐요.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(1 - closed, connectivity=4)
    changed = np.bincount(labels[differs], minlength=n) / np.maximum(stats[:, 4], 1)
    h, w = raw.shape
    touches = (stats[:, 0] == 0) | (stats[:, 1] == 0) | (stats[:, 0] + stats[:, 2] == w) | (stats[:, 1] + stats[:, 3] == h)
    inside = ~touches | (changed > 0.8)
    inside[0] = True        # 0번은 테두리 자신
    return cv2.morphologyEx(np.take(inside.astype(np.uint8), labels), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _left_behind(contour, slopes, slopes0):
    """물건이 떠난 자리인지. 배운 배경에는 테두리가 있는데 지금은 없으면, 물건은 배경에 잘못 배운 것이에요."""
    x, y, w, h = cv2.boundingRect(contour)
    x, y = max(x - 2, 0), max(y - 2, 0)
    place = slice(y, y + h + 4), slice(x, x + w + 4)
    line = np.zeros(slopes[0][place].shape, np.uint8)
    cv2.drawContours(line, [contour], -1, 1, 3, offset=(-x, -y))
    now, before = (np.hypot(gx[place], gy[place])[line > 0].mean() for gx, gy in (slopes, slopes0))
    return now < 0.5 * before


def _misplaced(slopes, slopes0):
    """배경의 무늬가 화면 곳곳에서 제자리에 없는지. 물건은 몇 칸만 가리지만, 카메라가 움직이면 거의 모든 칸이 어긋나요."""
    g2 = slopes0[0] ** 2 + slopes0[1] ** 2
    steep = (g2 > STEEP ** 2).astype(np.float32)
    kept = (slopes[0] * slopes0[0] + slopes[1] * slopes0[1]) * steep
    cells = lambda x: cv2.resize(x, (CELLS, CELLS), interpolation=cv2.INTER_AREA)
    total, kept, share = cells(g2 * steep), cells(kept), cells(steep)
    known = share > 0.02
    if known.sum() < 6:
        return False
    left = kept[known] / total[known]
    return np.mean(left < GONE) > 0.5 and np.mean(left > KEPT) < KEPT_MAX
