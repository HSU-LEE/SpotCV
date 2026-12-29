"""등록 자료를 폴더에 쓰고 읽어요. 그림은 PNG, 목록은 spotcv.json 하나예요.

쓰는 도중에 끊겨도 예전 자료가 남도록 그림을 먼저 새 이름으로 쓰고, 목록을 마지막에 한 번에 바꿔요.
목록이 가리키는 그림은 늘 온전하고, 여러 프로그램이 같은 폴더에 쓰면 마지막에 바꾼 것이 통째로 남아요.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np

from ..errors import SpotCVError, StoreError
from ..image import read, read_file, replace_file, write
from .base import View

FILE = "spotcv.json"
FORMAT = 1          # 쓰는 방식이 바뀌면 올려요.
OURS = re.compile(r"[0-9a-f]+_\d+_\d+(_mask)?\.png|\.spotcv-[0-9a-f]+\.tmp")      # save()가 붙이는 이름. 이것만 지워요.
BROKEN = (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, SpotCVError)      # 깨진 자료를 읽다 나는 오류
LEFT_OVER_SEC = 3600    # 목록에 없는 우리 그림이 이보다 오래됐으면, 쓰다 끊긴 것이에요. 새것은 다른 프로그램이 쓰는 중일 수 있어요.


def save(folder, things: dict[str, list[View]]) -> None:
    folder = Path(folder)
    path = folder / FILE
    if folder.exists() and not folder.is_dir():
        raise StoreError(f"폴더가 아니라 파일입니다: {folder}")
    stamp = f"{time.time_ns():x}{os.urandom(4).hex()}"      # 같은 때에 쓰는 다른 프로그램과 겹치지 않게
    listed, names = [], set()
    try:
        for i, (label, views) in enumerate(things.items()):
            rows = []
            for j, v in enumerate(views):
                row = {"image": f"{stamp}_{i:03d}_{j:02d}.png", "mask": f"{stamp}_{i:03d}_{j:02d}_mask.png"}
                names.update(row.values())
                _to_disk(write(folder / row["image"], v.image))
                _to_disk(write(folder / row["mask"], v.mask))
                rows.append(row)
            listed.append({"label": label, "views": rows})
        folder.mkdir(parents=True, exist_ok=True)
        old = _files_of(path)
        text = json.dumps({"format": FORMAT, "things": listed}, ensure_ascii=False, indent=1)
        replace_file(path, text.encode("utf-8", "backslashreplace"))        # UTF-8이 아닌 글자는 JSON의 \udcb0 꼴로 남아요.
    except BaseException as e:          # Ctrl-C도. 막 바꾼 뒤였다면 새 그림을 지우면 안 돼요.
        for name in names - _files_of(path):
            _remove(folder / name)
        if isinstance(e, OSError):
            raise StoreError(f"등록 자료를 저장할 수 없습니다: {folder} ({e})") from e
        raise
    _sweep(folder, old, names | _files_of(path))


def load(folder) -> dict[str, list[View]]:
    path = Path(folder) / FILE
    data = _read(path)
    while True:
        try:
            return _things(path, data)
        except StoreError:
            again = _read(path)
            if again == data:
                raise
            data = again            # 읽는 사이에 다른 프로그램이 새로 저장했어요.


def _read(path) -> bytes:
    try:
        return read_file(path)
    except (FileNotFoundError, NotADirectoryError) as e:
        raise StoreError(f"등록 자료가 없습니다: {path}. 먼저 물건을 등록하고 저장하세요") from e
    except OSError as e:
        raise StoreError(f"등록 자료를 읽을 수 없습니다: {path} ({e.strerror or e})") from e


def _things(path, data):
    try:
        data = json.loads(data)
        if data["format"] != FORMAT:
            raise StoreError(f"다른 버전의 spotcv가 만든 자료입니다: {path} (형식 {data['format']}, 읽을 수 있는 것 {FORMAT})")
        out: dict[str, list[View]] = {}
        for t in data["things"]:        # 손으로 고쳐 같은 이름이 둘이 되었으면 합쳐요.
            out.setdefault(str(t["label"]), []).extend(_view(path.parent, v) for v in t["views"])
        if not all(out.values()):
            raise ValueError("사진이 하나도 없는 물건이 있음")
        return out
    except StoreError:
        raise
    except BROKEN as e:
        raise StoreError(f"등록 자료가 깨졌습니다: {path} ({type(e).__name__}: {e})") from e


def load_robotarm(folder) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """옛 robotarm_vision이 저장한 것에서 (이름, 사진, 마스크)를 꺼내요. ObjectStore 폴더와 calibration 폴더 모두 돼요."""
    folder = Path(folder)
    try:
        found = [(f.read_text(encoding="utf-8").strip(), f.parent) for f in sorted(folder.glob("*/name.txt"))]
    except (OSError, ValueError) as e:
        raise StoreError(f"물건 이름(name.txt)을 읽을 수 없습니다: {folder} ({e})") from e
    if not found and (folder / "calibration.json").exists():
        found = [("bottle", folder)]
    if not found:
        raise StoreError(f"robotarm_vision의 등록 자료가 아닙니다: {folder}")
    out = []
    for label, sub in found:
        path = sub / "calibration.json"
        try:
            for v in json.loads(path.read_text(encoding="utf-8"))["views"]:
                image, mask = (read(sub / Path(v[k]).name) for k in ("image", "mask"))
                out.append((label, image, mask[..., 0] > 127))
        except BROKEN as e:
            raise StoreError(f"등록 자료가 깨졌습니다: {path} ({type(e).__name__}: {e})") from e
    return out


def _view(folder, row):
    image = read(folder / Path(row["image"]).name)
    mask = read(folder / Path(row["mask"]).name)[..., 0] > 127
    if not mask.any():
        raise ValueError(f"빈 마스크: {row['mask']}")
    return View(image, mask)


def _files_of(path):
    """목록에 적힌 그림의 이름들"""
    try:
        return {Path(v[k]).name for t in json.loads(read_file(path))["things"] for v in t["views"] for k in ("image", "mask")}
    except BROKEN:
        return set()


def _sweep(folder, old, keep):
    """예전 목록의 그림과, 전에 쓰다 끊겨 남은 그림을 지워요. 폴더의 다른 파일은 목록에 적혀 있어도 건드리지 않아요."""
    try:
        for f in folder.iterdir():
            if OURS.fullmatch(f.name) and f.name not in keep and (f.name in old or time.time() - f.lstat().st_mtime > LEFT_OVER_SEC):
                _remove(f)
    except OSError:         # 못 치워도 저장은 이미 끝났어요.
        pass


def _to_disk(path):
    """목록이 디스크에 닿기 전에 그림이 먼저 닿게 해요. 전원이 갑자기 꺼져도 목록이 빈 그림을 가리키지 않아요."""
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


def _remove(path):
    try:
        path.unlink()
    except OSError:
        pass
