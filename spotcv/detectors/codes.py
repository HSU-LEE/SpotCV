"""QR 코드와 바코드 읽기.

QR은 OpenCV의 QRCodeDetector 대신 직접 찾고 읽어요. 모서리 무늬 셋을 윤곽의 포함 관계로 찾고, 정해진 무늬 전부에
원근 변환을 맞춘 다음, 칸을 하나씩 읽어 오류를 고쳐요. 그래서 기울고 흐리고 작은 코드에 더 강하고, OpenCV 버전이 달라도 결과가 같아요.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from ..registry import Detector, register
from ..types import Detection, suppress

__all__ = ["CodeDetector", "make_qr"]

# ---------------------------------------------------------------- QR 규격 (ISO/IEC 18004)
LEVELS = "MLHQ"         # 형식 정보의 두 비트가 뜻하는 오류 복구 수준
ECC_LENGTH = {          # 버전 1~40에서 블록 하나의 복구용 바이트 수
    "L": [7, 10, 15, 20, 26, 18, 20, 24, 30, 18, 20, 24, 26, 30, 22, 24, 28, 30, 28, 28, 28, 28, 30, 30, 26, 28] + [30] * 14,
    "M": [10, 16, 26, 18, 24, 16, 18, 22, 22, 26, 30, 22, 22, 24, 24, 28, 28, 26, 26, 26, 26] + [28] * 19,
    "Q": [13, 22, 18, 26, 18, 24, 18, 22, 20, 24, 28, 26, 24, 20, 30, 24, 28, 28, 26, 30, 28, 30, 30, 30, 30, 28] + [30] * 14,
    "H": [17, 28, 22, 16, 22, 28, 26, 26, 24, 28, 24, 28, 22, 24, 24, 30, 28, 28, 26, 28, 30, 24] + [30] * 18}
BLOCKS = {              # 버전 1~40에서 블록 수
    "L": [1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4, 6, 6, 6, 6, 7, 8, 8, 9, 9, 10, 12, 12, 12, 13, 14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 24, 25],
    "M": [1, 1, 1, 2, 2, 4, 4, 4, 5, 5, 5, 8, 9, 9, 10, 10, 11, 13, 14, 16, 17, 17, 18, 20, 21, 23, 25, 26, 28, 29, 31, 33, 35, 37, 38, 40, 43, 45, 47, 49],
    "Q": [1, 1, 2, 2, 4, 4, 6, 6, 8, 8, 8, 10, 12, 16, 12, 17, 16, 18, 21, 20, 23, 23, 25, 27, 29, 34, 34, 35, 38, 40, 43, 45, 48, 51, 53, 56, 59, 62, 65, 68],
    "H": [1, 1, 2, 4, 4, 4, 5, 6, 8, 8, 11, 11, 16, 16, 18, 16, 19, 21, 25, 25, 25, 34, 30, 32, 35, 37, 40, 42, 45, 48, 51, 54, 57, 60, 63, 66, 70, 74, 77, 81]}
ALPHANUMERIC = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"
CHARSETS = {3: "latin-1", 20: "shift_jis", 26: "utf-8", 28: "big5", 29: "gb18030", 30: "euc_kr"}    # ECI 번호
MASKS = (lambda x, y: (x + y) % 2, lambda x, y: y % 2, lambda x, y: x % 3, lambda x, y: (x + y) % 3,
         lambda x, y: (x // 3 + y // 2) % 2, lambda x, y: x * y % 2 + x * y % 3,
         lambda x, y: (x * y % 2 + x * y % 3) % 2, lambda x, y: ((x + y) % 2 + x * y % 3) % 2)


def _field():
    """GF(256)의 거듭제곱 표와 로그 표"""
    exp, log, v = [0] * 512, [0] * 256, 1
    for i in range(255):
        exp[i] = exp[i + 255] = v
        log[v] = i
        v = v << 1 ^ (0x11D if v & 0x80 else 0)
    return exp, log


EXP, LOG = _field()


def _format_codes():
    """형식 정보 32가지를 비트로 (32, 15), 낮은 자리부터"""
    codes = []
    for value in range(32):
        rest = value
        for _ in range(10):
            rest = rest << 1 ^ (rest >> 9) * 0x537
        code = (value << 10 | rest) ^ 0x5412
        codes.append([code >> i & 1 for i in range(15)])
    return np.array(codes)


FORMATS = _format_codes()


def _alignment(version):
    """작은 맞춤 무늬의 한가운데 칸 번호"""
    if version == 1:
        return []
    n = version // 7 + 2
    step = 26 if version == 32 else (version * 4 + n * 2 + 1) // (n * 2 - 2) * 2
    last = version * 4 + 10
    return [6] + [last - i * step for i in range(n - 1)][::-1]


@lru_cache(maxsize=None)
def _layout(version):
    """(늘 정해진 칸, 데이터 칸의 순서). 정해진 칸은 어두우면 1, 밝으면 -1, 그 밖은 0."""
    n = version * 4 + 17
    known = np.zeros((n, n), np.int8)
    known[6, :] = known[:, 6] = np.where(np.arange(n) % 2 == 0, 1, -1)
    ring = lambda r: np.maximum(*np.abs(np.mgrid[-r:r + 1, -r:r + 1]))      # 한가운데에서 몇 번째 네모인지
    finder = np.where(np.isin(ring(4), (0, 1, 3)), 1, -1)
    big = np.zeros((n + 2, n + 2), np.int8)
    big[1:-1, 1:-1] = known
    for y, x in ((4, 4), (4, n - 3), (n - 3, 4)):
        big[y - 4:y + 5, x - 4:x + 5] = finder
    known = big[1:-1, 1:-1].copy()
    centers = _alignment(version)
    spots = [(y, x) for y in centers for x in centers if (y, x) not in ((6, 6), (6, n - 7), (n - 7, 6))]
    for y, x in spots:
        known[y - 2:y + 3, x - 2:x + 3] = np.where(ring(2) == 1, -1, 1)
    known[n - 8, 8] = 1
    used = known != 0
    used[:9, :9] = used[:9, n - 8:] = used[n - 8:, :9] = True       # 형식 정보
    if version >= 7:
        used[n - 11:n - 8, :6] = used[:6, n - 11:n - 8] = True      # 버전 정보
    order, right = [], n - 1
    while right >= 1:
        right -= right == 6
        rows = range(n - 1, -1, -1) if (right + 1) & 2 == 0 else range(n)
        order += [(y, x) for y in rows for x in (right, right - 1) if not used[y, x]]
        right -= 2
    known.setflags(write=False)
    return known, tuple(np.array(order).T), spots


# ---------------------------------------------------------------- 칸을 글자로
def _repair(block, ecc):
    """리드-솔로몬으로 고친 (바이트 목록, 고친 개수). 못 고치면 None."""
    n = len(block)
    a = np.array(block)
    logs, live = np.array(LOG)[a], a != 0
    powers = np.array(EXP[:255])[(logs + np.arange(ecc)[:, None] * np.arange(n - 1, -1, -1)) % 255] * live
    syndromes = [int(v) for v in np.bitwise_xor.reduce(powers, axis=1)]
    if not any(syndromes):
        return block, 0
    mul = lambda p, q: EXP[LOG[p] + LOG[q]] if p and q else 0
    div = lambda p, q: EXP[LOG[p] - LOG[q] + 255] if p else 0
    # 벌리캠프-매시: 틀린 자리를 근으로 갖는 식(낮은 차수부터)
    locator, previous, size, gap, last = [1], [1], 0, 1, 1
    for i in range(ecc):
        delta = syndromes[i]
        for j in range(1, min(size, len(locator) - 1) + 1):
            delta ^= mul(locator[j], syndromes[i - j])
        if not delta:
            gap += 1
            continue
        k = div(delta, last)
        shifted = [0] * gap + [mul(k, v) for v in previous]
        m = max(len(shifted), len(locator))
        updated = [x ^ y for x, y in zip(locator + [0] * (m - len(locator)), shifted + [0] * (m - len(shifted)))]
        if 2 * size <= i:
            size, previous, last, gap = i + 1 - size, locator, delta, 1
        else:
            gap += 1
        locator = updated
    while not locator[-1]:
        locator.pop()
    if len(locator) - 1 != size or size > ecc // 2:
        return None
    evaluate = lambda p, x: _horner(p, x, mul)
    wrong = [i for i in range(n) if evaluate(locator, EXP[(255 - (n - 1 - i)) % 255]) == 0]
    if len(wrong) != size:
        return None
    omega = [0] * ecc
    for i, s in enumerate(syndromes):
        for j, v in enumerate(locator[:ecc - i]):
            omega[i + j] ^= mul(s, v)
    slope = [v if i % 2 == 0 else 0 for i, v in enumerate(locator[1:])]
    fixed = list(block)
    for i in wrong:
        inverse = EXP[(255 - (n - 1 - i)) % 255]
        fixed[i] ^= mul(EXP[n - 1 - i], div(evaluate(omega, inverse), evaluate(slope, inverse)))
    return fixed, size


def _horner(poly, x, mul):
    v = 0
    for c in reversed(poly):
        v = mul(v, x) ^ c
    return v


def _decode_bytes(raw, charset):
    # 문자 집합을 적지 않은 코드가 대부분이에요. UTF-8이 아니면 옛 한글(CP949)일 때가 많고, latin-1은 무엇이든 받아요.
    for name in ([charset] if charset else []) + ["utf-8", "cp949", "latin-1"]:
        try:
            return raw.decode(name)
        except UnicodeDecodeError:
            pass


def _read_text(data, version):
    """데이터 바이트를 글자로. 규격에 어긋나면 None."""
    bits, at = "".join(f"{v:08b}" for v in data), 0
    text, raw, charset = "", bytearray(), None
    group = 0 if version < 10 else 1 if version < 27 else 2

    def take(n):
        nonlocal at
        if at + n > len(bits):
            raise ValueError
        at += n
        return int(bits[at - n:at], 2)

    try:
        while len(bits) - at >= 4:
            mode = take(4)
            if mode == 0:
                break
            if mode == 1:           # 숫자
                left = take((10, 12, 14)[group])
                while left:
                    k = min(left, 3)
                    v = take((4, 7, 10)[k - 1])
                    if v >= 10 ** k:
                        return None
                    raw += f"{v:0{k}d}".encode()
                    left -= k
            elif mode == 2:         # 숫자와 영어 대문자
                left = take((9, 11, 13)[group])
                while left:
                    k = min(left, 2)
                    v = take((6, 11)[k - 1])
                    if v >= 45 ** k:
                        return None
                    raw += ((ALPHANUMERIC[v // 45] if k == 2 else "") + ALPHANUMERIC[v % 45]).encode()
                    left -= k
            elif mode == 4:         # 바이트
                raw += bytes(take(8) for _ in range(take((8, 16, 16)[group])))
            elif mode == 8:         # 일본 한자
                text, raw = text + _decode_bytes(bytes(raw), charset), bytearray()
                for _ in range(take((8, 10, 12)[group])):
                    v = take(13)
                    v = v // 0xC0 << 8 | v % 0xC0
                    text += (v + (0x8140 if v < 0x1F00 else 0xC140)).to_bytes(2, "big").decode("shift_jis")
            elif mode == 7:         # 문자 집합
                text, raw = text + _decode_bytes(bytes(raw), charset), bytearray()
                v = take(8)
                v = v if v < 128 else (v & 63) << 8 | take(8) if v < 192 else (v & 31) << 16 | take(16)
                charset = CHARSETS.get(v)
            elif mode == 3:         # 여러 코드로 나눈 글. 코드마다 자기 몫을 돌려줘요.
                take(16)
            elif mode == 9:         # 산업용 표시. 뜻만 있고 글자는 없어요.
                take(8)
            elif mode != 5:
                return None
    except (ValueError, OverflowError):
        return None
    return text + _decode_bytes(bytes(raw), charset)


def _decode_grid(dark):
    """칸 (N, N) bool을 (글, 고친 비율 0~1)로. 못 읽으면 None."""
    n = len(dark)
    version = (n - 17) // 4
    column = [(i, 8) for i in range(6)] + [(7, 8), (8, 8), (8, 7)] + [(8, 14 - i) for i in range(9, 15)]
    row = [(8, n - 1 - i) for i in range(8)] + [(n - 15 + i, 8) for i in range(8, 15)]
    distance = np.stack([(FORMATS != dark[tuple(np.array(c).T)]).sum(1) for c in (column, row)]).min(0)
    value = int(distance.argmin())
    if distance[value] > 3:         # 이 코드는 틀린 비트를 3개까지 고칠 수 있어요.
        return None
    level = LEVELS[value >> 3]
    _, (ys, xs), _ = _layout(version)
    bits = dark[ys, xs] ^ (MASKS[value & 7](xs, ys) == 0)
    words = np.packbits(bits[:len(bits) // 8 * 8])
    ecc, count = ECC_LENGTH[level][version - 1], BLOCKS[level][version - 1]
    short = len(words) // count - ecc                   # 짧은 블록의 데이터 길이
    n_short = count - len(words) % count
    split = short * count + (count - n_short)
    data, repairs = [], 0
    for b in range(count):
        block = [int(v) for v in words[:short * count][b::count]]
        if b >= n_short:
            block.append(int(words[short * count + b - n_short]))
        fixed = _repair(block + [int(v) for v in words[split:][b::count]], ecc)
        if fixed is None:
            return None
        data += fixed[0][:len(block)]
        repairs = max(repairs, fixed[1] / (ecc // 2))
    text = _read_text(data, version)
    return (text, repairs) if text else None


# ---------------------------------------------------------------- 사진에서 칸으로
MAX_FINDERS = 60        # 한 배율에서 살펴볼 모서리 무늬 수. 넘으면 큰 것부터 봐요.
MAX_TRIPLES = 80        # 한 배율에서 맞춰 볼 셋의 수
WINDOW = 41             # 밝기를 견주는 창(px). 한 칸이 2~8px인 무늬가 들어와요. 더 큰 것은 줄인 그림에서 찾아요.
FIT_LEAST = 0.55        # 정해진 칸과 읽은 밝기의 상관. 무작위 칸은 0 근처, 흐린 코드도 0.7은 넘어요.


def _finders(gray):
    """모서리 무늬 후보. [(한가운데 (2,), 바깥 네모의 꼭짓점 (4, 2), 한 칸의 px)]

    무늬는 네모 셋이 겹친 모양이라, 이진 그림에서 윤곽 셋이 차례로 들어 있고 한 변이 7:5:3이에요.
    밝고 어두움이 뒤집힌 코드에서도 똑같이 들어 있어요.
    """
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    binary = cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, WINDOW, 3)
    contours, tree = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[-2:]
    if tree is None:
        return []
    parent = tree[0][:, 3]
    grand = np.where(parent >= 0, parent[parent], -1)
    cache = {}

    def measure(i):
        """실제 넓이. 구멍의 윤곽은 바깥 픽셀을 지나서 넓게, 덩어리의 윤곽은 좁게 재져요."""
        if i not in cache:
            c = contours[i]
            hole = grand[i] >= 0 and depth[i] % 2 == 1
            cache[i] = cv2.contourArea(c) + (-0.5 if hole else 0.5) * cv2.arcLength(c, True) + 1
        return cache[i]

    depth = np.zeros(len(parent), int)
    up = parent.copy()
    while (up >= 0).any():
        depth += up >= 0
        up = np.where(up >= 0, parent[up], -1)
    found = []
    for i in np.flatnonzero(grand >= 0):
        inner, middle, outer = i, parent[i], grand[i]
        if len(contours[outer]) < 4 or len(contours[inner]) < 3:
            continue
        a, b, c = measure(inner), measure(middle), measure(outer)
        # 넓이의 비는 25/9=2.8, 49/25=2.0이에요. 흐려서 선이 한 칸의 1/3쯤 굵거나 가늘어지는 것까지 받아요.
        if a < 4 or not 1.5 < b / a < 6 or not 1.35 < c / b < 3.2:
            continue
        hull = cv2.convexHull(contours[outer])
        if cv2.contourArea(hull) > 1.35 * c:
            continue
        x, y = cv2.minAreaRect(contours[inner])[0]
        middle_box, outer_box = cv2.minAreaRect(contours[middle]), cv2.minAreaRect(hull)
        unit = np.sqrt(c) / 7
        if max(np.hypot(x - q[0][0], y - q[0][1]) for q in (middle_box, outer_box)) > 1.2 * unit:
            continue
        if max(outer_box[1]) > 3.5 * min(outer_box[1]):
            continue
        corners = cv2.approxPolyDP(hull, 0.06 * cv2.arcLength(hull, True), True).reshape(-1, 2)
        if len(corners) != 4:
            corners = cv2.boxPoints(outer_box)
        found.append((np.array([x, y]), corners.astype(float), unit))
    found.sort(key=lambda f: -f[2])
    return found[:MAX_FINDERS]


def _triples(finders):
    """(왼쪽 위, 오른쪽 위, 왼쪽 아래)일 만한 셋을 그럴듯한 것부터"""
    if len(finders) < 3:
        return []
    c = np.array([f[0] for f in finders])
    unit = np.array([f[2] for f in finders])
    v = c[None] - c[:, None]                    # v[a, b] = a에서 b로
    length = np.linalg.norm(v, axis=2) + 1e-9
    a, b, d = np.indices((len(c),) * 3).reshape(3, -1)
    keep = (a != b) & (a != d) & (b != d)
    a, b, d = a[keep], b[keep], d[keep]
    cross = v[a, b, 0] * v[a, d, 1] - v[a, b, 1] * v[a, d, 0]
    cosine = (v[a, b] * v[a, d]).sum(1) / (length[a, b] * length[a, d])
    ratio = np.maximum(length[a, b], length[a, d]) / np.minimum(length[a, b], length[a, d])
    units = np.stack([unit[a], unit[b], unit[d]])
    spread = units.max(0) / units.min(0)
    modules = (length[a, b] + length[a, d]) / 2 / units.mean(0)
    # 60도 기울여 봐도 남는 범위예요. 모서리 무늬 사이는 14칸(버전 1)에서 170칸(버전 40)이에요.
    keep = (cross > 0) & (np.abs(cosine) < 0.65) & (ratio < 2.2) & (spread < 1.8) & (modules > 8) & (modules < 260)
    cost = np.abs(cosine) + np.log(ratio) + np.log(spread) + 0.004 * modules
    index = np.flatnonzero(keep)
    index = index[np.argsort(cost[index], kind="stable")][:MAX_TRIPLES]
    return [(int(a[i]), int(b[i]), int(d[i])) for i in index]


def _sample(image, H, points):
    """칸 좌표의 밝기"""
    p = cv2.perspectiveTransform(points.reshape(1, -1, 2), H)[0].astype(np.float32)
    # remap은 한 변이 32767을 넘지 못해서 두 줄 이상으로 접어요.
    side = 1024
    pad = -len(p) % side
    p = np.pad(p, ((0, pad), (0, 0)))
    out = cv2.remap(image, p[:, 0].reshape(-1, side), p[:, 1].reshape(-1, side), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1, *image.shape[2:])[:len(p) - pad]


@lru_cache(maxsize=None)
def _targets(version):
    """맞출 때 쓰는 점: (칸 좌표, 부드럽게 한 밝고 어두움). 한 칸에 3x3개"""
    known = _layout(version)[0]
    fine = np.kron(known, np.ones((3, 3), np.int8)).astype(np.float32)
    soft = cv2.GaussianBlur(fine, (5, 5), 1.2, borderType=cv2.BORDER_REPLICATE)
    # 모르는 칸과 닿은 곳은 옆 칸이 번져서 값을 믿을 수 없어요.
    sure = cv2.erode((fine != 0).astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=1) > 0
    ys, xs = np.nonzero(sure)
    return np.stack([xs, ys], 1) / 3.0 + 1 / 6, soft[ys, xs]


def _polish(stack, H, version):
    """정해진 무늬 전부에 원근 변환을 맞춰요(가우스-뉴턴). stack: 밝기, 가로 기울기, 세로 기울기"""
    points, target = _targets(version)
    x, y = points.T
    n = version * 4 + 17
    norm = np.diag([n, n, 1.0])             # 칸 좌표를 0~1로 바꿔야 풀이가 흔들리지 않아요.
    u, v = x / n, y / n
    G = H @ norm
    base = np.stack([np.ones_like(u), u, v, target, target * u, target * v], 1)     # 밝기가 자리마다 조금씩 다른 것
    for _ in range(8):
        G = G / G[2, 2]
        px, py, pw = G @ np.stack([u, v, np.ones_like(u)])
        px, py = px / pw, py / pw
        value, gx, gy = _sample(stack, G, np.stack([u, v], 1)).T
        gx, gy = gx / pw, gy / pw
        s = -(gx * px + gy * py)
        A = np.stack([gx * u, gx * v, gx, gy * u, gy * v, gy, s * u, s * v], 1)
        size = np.linalg.norm(A, axis=0) + 1e-9
        full = np.concatenate([A / size, -base * 100, -value[:, None]], 1).astype(float)
        full = cv2.mulTransposed(full, True)            # full.T @ full. 작은 곱에 BLAS가 스레드를 여러 개 띄우는 것을 피해요.
        step = np.linalg.solve(full[:14, :14] + 1e-3 * np.eye(14), full[:14, 14])[:8] / size
        G = G + np.append(step, 0).reshape(3, 3)
        corner = np.abs(step[[2, 5]]).max() + np.abs(step[[0, 1, 3, 4]]).max()
        if corner < 0.02:
            break
    return G / G[2, 2] @ np.linalg.inv(norm)


def _correlation(values, target):
    v = values - values.mean()
    t = target - target.mean()
    return float(v @ t / (np.linalg.norm(v) * np.linalg.norm(t) + 1e-9))


def _agreement(gray, H, version):
    """시간 무늬(점선 두 줄)가 맞는 정도, -1~1. 뒤집힌 코드는 음수예요."""
    n = version * 4 + 17
    k = np.arange(8, n - 8)
    points = np.concatenate([np.stack([k, np.full_like(k, 6)], 1), np.stack([np.full_like(k, 6), k], 1)]) + 0.5
    return _correlation(_sample(gray, H, points), np.where(points.sum(1).astype(int) % 2 == 1, 1.0, -1.0))


def _start(finders, version):
    """모서리 무늬 셋의 한가운데와 꼭짓점 12개로 어림한 변환"""
    n = version * 4 + 17
    ideal = np.array([(3.5, 3.5), (n - 3.5, 3.5), (3.5, n - 3.5)])
    centers = np.array([f[0] for f in finders])
    back = np.linalg.inv(cv2.getAffineTransform(ideal.astype(np.float32), centers.astype(np.float32))[:, :2])
    source, target = list(ideal), list(centers)
    for (center, corners, unit), spot in zip(finders, ideal):
        grown = (corners - center) * (1 + 1 / (7 * unit))       # 윤곽은 가장자리 픽셀의 한가운데를 지나서 0.5px 안쪽이에요.
        side = np.sign(grown @ back.T)
        if len(np.unique(side, axis=0)) == 4 and (side != 0).all():
            source += list(spot + 3.5 * side)
            target += list(center + grown)
    if len(source) < 7:
        return None
    return cv2.findHomography(np.array(source), np.array(target))[0], source, target


def _pull(gray, H, version, source, target, tone):
    """오른쪽 아래의 맞춤 무늬를 둘레에서 찾아 변환을 바로잡아요."""
    c = version * 4 + 10.5
    q, reach = 3, 4             # 한 칸에 3점, 둘레 4칸. 50도 기운 버전 5에서 어긋남이 3칸쯤이에요.
    k = (np.arange((5 + 2 * reach) * q) + 0.5) / q - 2.5 - reach
    grid = np.stack(np.meshgrid(k, k), -1) + c
    patch = _sample(gray, H, grid).reshape(len(k), len(k))
    known = _layout(version)[0]
    m = version * 4 + 10
    pattern = np.kron(known[m - 2:m + 3, m - 2:m + 3], np.ones((q, q)) * tone).astype(np.float32)
    heat = cv2.matchTemplate(cv2.blur(patch, (3, 3)), cv2.blur(pattern, (3, 3), borderType=cv2.BORDER_REPLICATE), cv2.TM_CCOEFF_NORMED)
    best = cv2.minMaxLoc(heat)
    if best[1] < 0.6:
        return H
    spot = c + np.array(best[3]) / q - reach
    seen = cv2.perspectiveTransform(spot.reshape(1, 1, 2), H)[0, 0]
    moved = cv2.findHomography(np.array(source + [(c, c)] * 6), np.array(target + [seen] * 6))[0]
    return H if moved is None else moved


def _read_grid(gray, H, version, tone):
    """변환을 믿고 칸을 읽어요. (글, 확실한 정도). 코드는 맞는데 못 읽으면 글이 None, 코드가 아니면 None."""
    known = _layout(version)[0]
    n = len(known)
    ys, xs = np.mgrid[0:n, 0:n]
    offsets = np.array([(dx, dy) for dy in (-0.2, 0, 0.2) for dx in (-0.2, 0, 0.2)]) + 0.5
    cells = np.stack([xs, ys], -1).reshape(-1, 1, 2) + offsets
    level = _sample(gray, H, cells).reshape(n, n, 9).mean(2) * tone
    fit = _correlation(level[known != 0], known[known != 0].astype(float))
    if fit < FIT_LEAST:
        return None
    # 정해진 칸의 밝은 쪽과 어두운 쪽 한가운데를 지나는 면이 기준이에요. 그늘이 비스듬해도 따라가요.
    y, x = np.nonzero(known)
    side = known[y, x].astype(float)
    A = np.stack([np.ones_like(side), x / n, y / n, side, side * x / n, side * y / n], 1)
    plane = np.linalg.lstsq(A, level[y, x], rcond=None)[0]
    flat = plane[0] + plane[1] * xs / n + plane[2] * ys / n
    blurred = cv2.blur(level, (3, 3), borderType=cv2.BORDER_REFLECT)
    local = cv2.blur(level, (9, 9), borderType=cv2.BORDER_REFLECT)
    # 옆 칸이 번진 만큼 빼면(sharp) 흐린 코드가, 둘레의 평균을 기준으로 하면(local) 얼룩진 코드가 읽혀요.
    for sharp, limit in ((0.0, flat), (0.6, flat), (0.0, local), (1.5, flat), (1.5, local)):
        dark = level + sharp * (level - blurred) > limit
        dark[known != 0] = known[known != 0] > 0
        for grid in (dark, dark.T):             # 거울에 비친 코드는 줄과 칸이 바뀌어 있어요.
            text = _decode_grid(grid)
            if text:
                return text[0], fit * (1 - 0.4 * text[1])
    return None, fit / 2


def _read_triple(gray, stack, finders):
    """모서리 무늬 셋으로 코드를 읽어요. (글, 확실한 정도, 둘레) 또는 None. 못 읽은 코드는 글이 None."""
    ab, ad = finders[1][0] - finders[0][0], finders[2][0] - finders[0][0]
    local = [np.ptp((f[1] - f[0]) @ np.linalg.inv(np.stack([ab, ad])), axis=0) * (1 + 1 / (7 * f[2])) for f in finders]
    modules = 7 / np.mean(local)                # 모서리 무늬 사이의 칸 수. 기울어도 변하지 않아요.
    guess = (modules - 10) / 4
    reach = 1.5 + 0.15 * guess                  # 큰 코드일수록 무늬 크기로 센 칸 수가 부정확해요.
    options = []
    for version in range(max(1, int(np.ceil(guess - reach))), min(40, int(guess + reach)) + 1):
        start = _start(finders, version)
        if start is not None and start[0] is not None:
            options.append((_agreement(gray, start[0], version), version, start))
    options.sort(key=lambda o: -abs(o[0]))
    unread = None
    for agreement, version, (H, source, target) in options[:3]:
        if abs(agreement) < 0.3:                # 다른 무늬에 얹으면 0 근처예요. 맞추기 전이라 조금만 요구해요.
            break
        tone = np.sign(agreement)
        if version > 1:
            H = _pull(gray, H, version, source, target, tone)
        H = _polish(stack, H, version)
        if not np.isfinite(H).all():
            continue
        read = _read_grid(gray, H, version, tone)
        if read:
            n = version * 4 + 17
            read = (*read, cv2.perspectiveTransform(np.array([[(0, 0), (n, 0), (n, n), (0, n)]], float), H)[0])
            if read[0]:
                return read
            unread = max(unread or read, read, key=lambda r: r[1])
    return unread


def _read_qr(gray, known=()):
    """그림 한 배율에서 QR을 모두 읽어요. [(글 또는 None, 확실한 정도, 둘레)]. known은 이미 읽은 코드의 둘레예요."""
    finders = [f for f in _finders(gray) if not any(_inside(p, f[0]) for p in known)]
    triples = _triples(finders)
    if not triples:
        return []
    smooth = cv2.GaussianBlur(gray, (0, 0), 0.8).astype(np.float32)
    stack = cv2.merge([smooth, cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=1 / 8)])
    image = gray.astype(np.float32)
    used, out = set(), []
    for t in triples:
        if used & set(t):
            continue
        found = _read_triple(image, stack, [finders[i] for i in t])
        if found:
            out.append(found)
            if found[0]:
                used |= set(t)
    return out


def _inside(polygon, point):
    return cv2.pointPolygonTest(np.float32(polygon), (float(point[0]), float(point[1])), False) >= 0


DENSE = 10              # 9x9 둘레 평균과의 차이(밝기). 2px 칸 코드는 25를 넘고, 잡음은 표준편차 12라도 10이 안 돼요.
SMALLEST = 27           # 2px 칸짜리 버전 1(42px)을 45도 돌렸을 때 안에 들어가는 네모보다 조금 작게
ENLARGE_BUDGET = 1.5e6  # 키워서 볼 넓이의 합(px). 무늬 많은 큰 사진에서 시간이 터지지 않게 해요.


def _dense_regions(gray):
    """잔무늬가 빽빽한 자리 [(x0, y0, x1, y1)]. 칸이 작은 코드는 여기에만 있어요."""
    contrast = cv2.blur(cv2.absdiff(gray, cv2.blur(gray, (9, 9))), (9, 9))[::4, ::4]       # 이미 부드러워서 4칸마다 봐도 돼요.
    side = SMALLEST // 4
    dense = cv2.morphologyEx((contrast > DENSE).astype(np.uint8), cv2.MORPH_OPEN, np.ones((side, side), np.uint8))
    boxes = cv2.connectedComponentsWithStats(dense)[2][1:]
    out, left = [], ENLARGE_BUDGET
    for x, y, w, h, _ in sorted((boxes * 4).tolist(), key=lambda b: b[2] * b[3]):
        x0, y0, x1, y1 = max(x - 12, 0), max(y - 12, 0), min(x + w + 12, gray.shape[1]), min(y + h + 12, gray.shape[0])
        left -= (x1 - x0) * (y1 - y0)
        if left < 0:
            break
        out.append((x0, y0, x1, y1))
    return out


SCALES = (0.125, 0.25, 0.5, 1.0)    # 싼 것부터. 한 배율이 한 칸 2~8px을 맡아서 64px까지 빈틈이 없어요.


def _all_qr(gray):
    """여러 배율을 돌며 QR을 읽어요. 읽은 자리는 다음 배율에서 건너뛰어요."""
    read, unread = [], []

    def look(part, corner, scale):
        known = [(r[2] - corner + 0.5) * scale - 0.5 for r in read]
        for text, score, polygon in _read_qr(part, known):
            polygon = (polygon + 0.5) / scale - 0.5 + corner
            (read if text else unread).append((text, score, polygon))

    for scale in SCALES:
        size = [max(1, round(v * scale)) for v in gray.shape[1::-1]]
        if min(size) >= 21:
            look(gray if scale == 1 else cv2.resize(gray, size, interpolation=cv2.INTER_AREA), 0, scale)
    for x0, y0, x1, y1 in _dense_regions(gray):
        if not any(_inside(r[2], ((x0 + x1) / 2, (y0 + y1) / 2)) for r in read):
            look(cv2.GaussianBlur(cv2.resize(gray[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), (3, 3), 0), np.array([x0, y0]), 2.0)
    return read, unread


# ---------------------------------------------------------------- 바코드 (EAN-13, EAN-8, UPC-A)
DIGITS = np.array([(3, 2, 1, 1), (2, 2, 2, 1), (2, 1, 2, 2), (1, 4, 1, 1), (1, 1, 3, 2), (1, 2, 3, 1), (1, 1, 1, 4), (1, 3, 1, 2), (1, 2, 1, 3), (3, 1, 1, 2)])
FIRST = ["LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG", "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL"]     # 왼쪽 여섯의 짝이 첫 숫자예요.
LAYOUTS = [(half, 8 * half + 11, np.r_[:3, 4 * half + 3:4 * half + 8, 8 * half + 8:8 * half + 11][:, None]) for half in (6, 4)]     # 한쪽의 숫자 수, 막대와 여백의 수, 양 끝과 가운데의 가는 막대(폭 1칸) 번호
SMALL_SIDE = 16                 # 방향을 재는 창(px). 막대 서너 개가 들어와요.
COHERENT = 0.75                 # 둘레의 밝기 변화가 한 방향인 정도 0~1. 막대는 0.9를 넘고 글자나 잡음은 0.5 아래예요.
NARROWEST = 80                  # 읽을 수 있는 가장 좁은 줄무늬(px). EAN-8(67칸)의 한 칸이 1.2px일 때예요.
DIGIT_ERROR = 0.9               # 숫자 하나의 막대 폭이 규격과 다른 정도의 평균(칸). 다른 숫자와는 적어도 2칸 달라요.
LINES = 12                      # 바코드 하나를 훑는 줄 수
LEAST_LINES = 3                 # 같은 글을 읽은 줄 수. 검산만으로는 열에 하나가 우연히 맞아서 여러 줄이 같아야 해요.


def _bar_regions(gray):
    """줄무늬가 한 방향으로 모인 자리 [(한가운데, 막대를 가로지르는 방향, 막대 방향, 가로 길이, 막대 길이)]"""
    f = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(f, cv2.CV_32F, 0, 1, scale=1 / 8)
    window = (SMALL_SIDE + 1,) * 2
    xx, yy, xy = (cv2.blur(cv2.multiply(p, q), window)[::2, ::2] for p, q in ((gx, gx), (gy, gy), (gx, gy)))     # 부드러워서 한 칸씩 건너뛰어도 돼요.
    energy = xx + yy
    bars = (cv2.magnitude(xx - yy, 2 * xy) > COHERENT * energy) & (energy > 9)       # 기울기가 평균 3은 돼야 잡음이 아니에요.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bars.astype(np.uint8))
    out = []
    order = 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA], kind="stable")[:20]
    for i in order:
        x, y, w, h, area = stats[i]
        if area < NARROWEST * 8 / 4:
            break
        part = labels[y:y + h, x:x + w] == i
        a, b, c = (float(v[y:y + h, x:x + w][part].sum()) for v in (xx, yy, xy))
        angle = 0.5 * np.arctan2(2 * c, a - b)
        u = np.array([np.cos(angle), np.sin(angle)])
        v = np.array([-u[1], u[0]])
        ys, xs = np.nonzero(part)
        points = 2 * np.stack([xs + x, ys + y], 1)
        if np.ptp(points @ u) < NARROWEST:
            continue
        lo_u, hi_u = np.percentile(points @ u, (0.5, 99.5))
        lo_v, hi_v = np.percentile(points @ v, (2, 98))
        if hi_u - lo_u >= NARROWEST:
            out.append((u * (lo_u + hi_u) / 2 + v * (lo_v + hi_v) / 2, u, v, hi_u - lo_u, max(hi_v - lo_v, 6.0)))
    return out


def _edges(lines, module):
    """밝기를 읽은 줄마다 막대가 시작되고 끝나는 자리. 첫 값은 늘 막대의 시작이에요."""
    k = np.ones((1, max(3, int(module * 12)) | 1), np.uint8)
    high = cv2.dilate(lines, k)
    contrast = high - cv2.erode(lines, k)
    at = 0.8 * (lines.shape[1] - 1)     # 80백분위수. np.percentile은 짧은 줄에서 몇 배 느려요.
    low, up = np.partition(contrast, (int(at), int(at) + 1), axis=1)[:, [int(at), int(at) + 1]].T
    contrast = np.maximum(contrast, 0.5 * (low + (up - low) * (at % 1))[:, None])      # 막대가 없는 여백은 밝은 쪽에 남겨요.
    values = lines - (high - contrast / 2)
    dark = values < 0
    turns = dark[:, 1:] != dark[:, :-1]
    out = []
    for v, first, turn in zip(values, dark[:, 0], turns):
        at = np.flatnonzero(turn)[int(first):]
        out.append(at + v[at] / (v[at] - v[at + 1]))
    return out


def _digits(runs):
    """막대 폭 (..., 4)를 (숫자, 거꾸로 된 짝인지, 어긋난 정도)로"""
    runs = runs * 7 / runs.sum(-1, keepdims=True)
    # 번지면 막대가 모두 같은 만큼 굵거나 가늘어져요. 막대+여백의 합은 그대로라서 그것으로 견줘요.
    pair = lambda r: np.stack([r[..., 0] + r[..., 1], r[..., 1] + r[..., 2], (r[..., 0] + r[..., 2] - r[..., 1] - r[..., 3]) / 2], -1)
    table = np.concatenate([DIGITS, DIGITS[:, ::-1]])
    error = np.abs(pair(runs)[..., None, :] - pair(table)).sum(-1)
    best = error.argmin(-1)
    return best % 10, best >= 10, error.min(-1)


def _read_line(edges):
    """막대 자리에서 EAN/UPC를 찾아요. [(글, 시작, 끝)]"""
    out = []
    runs = np.diff(edges)
    for half, n_runs, guards in LAYOUTS:
        if len(runs) < n_runs:
            continue
        starts = np.arange(0, len(runs) - n_runs + 1, 2)
        middle = 3 + 4 * half
        unit = (edges[starts + n_runs] - edges[starts]) / (half * 14 + 11)
        guard = np.abs(runs[guards + starts] - unit)
        fit = guard.sum(0) < 0.6 * len(guards) * unit
        if not fit.any():       # 거의 모든 줄이 여기서 끝나요.
            continue
        starts, unit = starts[fit], unit[fit]
        w = runs[starts[:, None] + np.arange(n_runs)]
        left, right = w[:, 3:middle].reshape(-1, half, 4), w[:, middle + 5:-3].reshape(-1, half, 4)
        # 숫자 하나의 폭은 7칸이에요. 기울어 보여도 이웃 숫자와는 크게 다르지 않아요.
        widths = np.concatenate([left, right], 1).sum(2)
        ok = widths.max(1) < 1.7 * widths.min(1)
        if half == 4:       # EAN-13의 한가운데가 EAN-8로 읽히기도 해요. 코드 안의 여백은 4칸이 끝이라, 양옆이 더 넓어야 진짜예요.
            around = np.concatenate([[np.inf], runs, [np.inf]])
            ok &= np.minimum(around[starts], around[starts + n_runs + 1]) > 5 * unit
        for i in np.flatnonzero(ok):
            digits, mirrored, error = _digits(np.concatenate([left[i], right[i]]))
            if mirrored[half:].any() or error.mean() > DIGIT_ERROR or error.max() > 2.2 * DIGIT_ERROR:
                continue
            text = "".join(map(str, digits))
            parity = "".join("LG"[int(m)] for m in mirrored[:half])
            if half == 6:
                if parity not in FIRST:
                    continue
                text = str(FIRST.index(parity)) + text
            elif "G" in parity:
                continue
            values = [int(c) for c in reversed(text)]
            if (sum(values[::2]) + 3 * sum(values[1::2])) % 10 == 0:
                out.append((text, edges[starts[i]], edges[starts[i] + n_runs]))
    return out


def _read_bars(gray, region):
    """줄무늬 하나를 여러 줄로 훑어 읽어요. (이름, 글, 확실한 정도, 둘레) 또는 None"""
    center, u, v, wide, tall = region
    n = int(np.clip(wide * 1.4 * 2, 200, 2400))
    x, y = np.linspace(-0.7, 0.7, n) * wide, np.linspace(-0.42, 0.42, LINES * 3) * tall
    lines = _look(gray, center + x[None, :, None] * u + y[:, None, None] * v).reshape(LINES, 3, n).mean(1)
    y = y.reshape(LINES, 3).mean(1)
    module = n / 1.4 / 95
    soft = cv2.GaussianBlur(lines, (0, 0), sigmaX=1.2 * module, sigmaY=0.01)
    clear = lines + 1.5 * (lines - soft)
    if np.median([len(e) for e in _edges(clear[1::4], module)]) < 40:     # EAN-8도 막대의 끝이 44개예요.
        return None
    votes = {}
    for sharp in (0.0, 1.5, 4.0):       # 흐린 코드는 번진 만큼 되돌려야 가는 막대가 살아나요.
        for tone in (1, -1):
            for k, edges in enumerate(_edges(tone * (lines + sharp * (lines - soft)), module)):
                for sign, ordered in ((1, edges), (-1, (n - 1 - edges)[::-1][len(edges) % 2:])):
                    for text, a, b in _read_line(ordered):
                        votes.setdefault((text, sign), {})[k] = (a, b)
        if not votes:
            continue
        (text, sign), seen = max(votes.items(), key=lambda kv: len(kv[1]))
        others = max([len(s) for key, s in votes.items() if key[0] != text], default=0)
        if len(seen) >= max(LEAST_LINES, 2 * others):
            name = "ean8" if len(text) == 8 else "upca" if text[0] == "0" else "ean13"
            ends = (np.array(list(seen.values())) / (n - 1) * 1.4 - 0.7) * wide * sign
            polygon = _bar_outline(gray, center, u, v, y[list(seen)], ends, tall, sign)
            return name, text[1:] if name == "upca" else text, 0.5 + 0.5 * len(seen) / LINES, polygon
    return None


def _look(gray, grid):
    grid = grid.astype(np.float32)
    return cv2.remap(gray, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def _bar_outline(gray, center, u, v, y, ends, tall, sign):
    """줄마다 읽은 시작과 끝에 직선을 맞추고, 막대가 이어지는 데까지 위아래로 늘려요."""
    # 줄 하나가 조금 어긋나도 괜찮게, 두 줄씩 이은 기울기의 중앙값을 써요.
    i, j = np.triu_indices(len(y), 1)
    apart = np.abs(y[j] - y[i])
    i, j = i[apart >= apart.max() / 2], j[apart >= apart.max() / 2]
    slope = np.clip(np.median((ends[j] - ends[i]) / (y[j] - y[i])[:, None], axis=0), -0.5, 0.5)
    base = np.median(ends - slope * y[:, None], axis=0)
    at = lambda t, k: center + np.multiply.outer(base[k] + slope[k] * t, u) + np.multiply.outer(t, v)
    reach = np.median(y) + np.linspace(-1, 1, 201) * (tall / 2 + SMALL_SIDE * 4)      # 100번째가 읽은 줄이에요.
    s = np.linspace(0.01, 0.99, 190)[None, :, None]
    rows = _look(gray, at(reach, 0)[:, None] * (1 - s) + at(reach, 1)[:, None] * s)
    pattern = rows[98:103].mean(0)
    pattern -= pattern.mean()
    rows -= rows.mean(1, keepdims=True)
    amount = rows @ pattern / (pattern @ pattern)       # 막대 한가운데에서 1, 끊긴 곳에서 0
    off = np.flatnonzero(amount < 0.5)
    top, bottom = off[off < 100], off[off > 100]
    t0, t1 = reach[top[-1] + 1 if len(top) else 0], reach[bottom[0] - 1 if len(bottom) else -1]
    if t1 - t0 < tall / 2:      # 많이 기울면 줄마다 어긋나서 끊겨 보여요. 그때는 줄무늬가 있던 자리를 그대로 써요.
        t0, t1 = -tall / 2, tall / 2
    t = np.array([t0, t1])[::sign]
    (a0, a1), (b0, b1) = at(t, 0), at(t, 1)
    return np.array([a0, b0, b1, a1])


def _all_bars(gray):
    out = []
    for scale in SCALES:
        size = [max(1, round(v * scale)) for v in gray.shape[1::-1]]
        if min(size) < SMALL_SIDE:
            continue
        for center, u, v, wide, tall in _bar_regions(gray if scale == 1 else cv2.resize(gray, size, interpolation=cv2.INTER_AREA)):
            center = (center + 0.5) / scale - 0.5
            if not any(_inside(r[3], center) for r in out):
                found = _read_bars(gray, (center, u, v, wide / scale, tall / scale))
                # 같은 글이 반 개 거리 안에 또 있으면 한 코드를 두 조각으로 본 거예요.
                if found and not any(r[1] == found[1] and np.linalg.norm(r[3].mean(0) - found[3].mean(0)) < wide / scale / 2 for r in out):
                    out.append(found)
    return out


# ---------------------------------------------------------------- 인식기
def _heading(polygon):
    """윗변의 방향. 반시계 방향 도"""
    (x0, y0), (x1, y1) = polygon[:2]
    return float(np.degrees(np.arctan2(y0 - y1, x1 - x0)))


@register("code")
class CodeDetector(Detector):
    """QR 코드와 바코드(EAN-13, EAN-8, UPC-A)를 읽어요.

        for d in CodeDetector().detect("상자.jpg"):
            print(d.label, d.data["text"])      # qr https://..., ean13 8801234567893

    label은 "qr", "ean13", "ean8", "upca"예요. polygon은 코드 자신의 왼쪽 위부터 시계 방향이고(QR은 여백 제외),
    angle은 코드 윗변의 방향(반시계 방향 도)이에요. 끝까지 읽어서 검산이 맞은 것만 돌려줘요.
    한 칸이 2px보다 작거나, 종이가 많이 휘었거나, QR의 모서리 무늬가 가려진 코드는 못 읽을 수 있어요.

    undecoded=True: 자리는 찾았지만 못 읽은 QR도 돌려줘요. data["text"]가 None이고 score가 0.5 이하예요.
    """

    def __init__(self, undecoded: bool = False):
        self.undecoded = undecoded

    def _detect(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        read, unread = _all_qr(gray)
        found = [Detection("qr", s, p, angle=_heading(p), data={"text": t}) for t, s, p in read]
        found += [Detection(name, s, p, angle=_heading(p), data={"text": t}) for name, t, s, p in _all_bars(gray)]
        if self.undecoded:
            missed = [Detection("qr", s, p, angle=_heading(p), data={"text": None}) for t, s, p in unread]
            found = suppress(found + missed, 0.2, same_label=False)
        return found


LONGEST = 2331          # 가장 큰 QR(버전 40, 복구 수준 M)에 들어가는 바이트 수. 넘으면 OpenCV가 죽어요.


def make_qr(text: str, side: int = 400) -> np.ndarray:
    """QR 코드 그림을 만들어요. side x side 회색조이고, 읽는 데 필요한 흰 여백 4칸이 들어 있어요.

        spotcv.write("qr.png", make_qr("https://example.com"))
    """
    if not text:
        raise ValueError("QR에 넣을 글이 비어 있어요")
    length = len(text.encode())
    if length > LONGEST:
        raise ValueError(f"글이 너무 길어서 QR에 넣을 수 없어요({length}바이트). {LONGEST}바이트 이하로 줄여 주세요")
    options = cv2.QRCodeEncoder_Params()
    options.correction_level = cv2.QRCODE_ENCODER_CORRECT_LEVEL_M
    cells = cv2.QRCodeEncoder.create(options).encode(text)
    if len(cells) == 21 * 4 + 17 + 4:       # OpenCV는 버전 21의 맞춤 무늬를 규격과 다른 자리에 그려요.
        options.version = 22
        cells = cv2.QRCodeEncoder.create(options).encode(text)
    cells = cv2.copyMakeBorder(cells, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)       # OpenCV가 두 칸은 이미 넣어 줘요.
    n = len(cells)
    if side < 2 * n:
        raise ValueError(f"이 글을 담으려면 side가 {2 * n} 이상이어야 해요 (지금 {side})")
    cells = np.kron(cells, np.ones((side // n,) * 2, np.uint8))         # 칸의 크기가 모두 같아야 잘 읽혀요. 남는 곳은 여백이에요.
    before = (side - len(cells)) // 2
    after = side - len(cells) - before
    return cv2.copyMakeBorder(cells, before, after, before, after, cv2.BORDER_CONSTANT, value=255)
