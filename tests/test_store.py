"""등록 자료 쓰고 읽기: 끊김, 함께 쓰기, 이상한 이름, 깨진 파일"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import spotcv
from spotcv import StoreError
from spotcv.recognize import store
from spotcv.recognize.base import View

ROOT = Path(__file__).resolve().parents[1]


def view(seed=0):
    mask = np.zeros((40, 50), bool)
    mask[5:30, 5:40] = True
    return View(np.random.default_rng(seed).integers(0, 255, (40, 50, 3), np.uint8), mask)


def same(a, b):
    return list(a) == list(b) and all(len(a[k]) == len(b[k]) and all(
        np.array_equal(p.image, q.image) and np.array_equal(p.mask, q.mask) for p, q in zip(a[k], b[k])) for k in a)


def files(folder):
    return sorted(p.name for p in Path(folder).iterdir())


def edit(folder, change):
    path = Path(folder) / store.FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


OLD, NEW = {"컵": [view(1), view(2)]}, {"컵": [view(3)], "책": [view(4)]}


# ---------------------------------------------------------------- 끊김
class Dead(BaseException):
    pass


def test_killed_at_any_step_keeps_the_old_or_the_new_store(tmp_path, monkeypatch):
    """디스크를 고치는 n번째 일에서 죽어요. 죽은 뒤에는 치우는 일도 못 해요."""
    results = []
    for n in range(100):
        folder, count = tmp_path / str(n), [0]
        store.save(folder, OLD)

        def dying(real, half=False):
            def call(*args, **more):
                count[0] += 1
                if count[0] > n:
                    if half and count[0] == n + 1:
                        real(args[0], args[1][:len(args[1]) // 2])
                    raise Dead
                return real(*args, **more)
            return call
        with monkeypatch.context() as m:
            m.setattr(Path, "write_bytes", dying(Path.write_bytes, half=True))
            m.setattr(Path, "unlink", dying(Path.unlink))
            m.setattr(os, "replace", dying(os.replace))
            m.setattr(os, "fsync", dying(os.fsync))
            try:
                store.save(folder, NEW)
                done = True
            except Dead:
                done = False
        got = store.load(folder)
        assert same(got, OLD) or same(got, NEW), n
        results.append(same(got, NEW))
        for f in folder.iterdir():                      # 두 시간 뒤에 다시 저장하면 쓰레기가 남지 않아요.
            os.utime(f, (time.time() - 7200,) * 2)
        store.save(folder, OLD)
        assert same(store.load(folder), OLD) and len(files(folder)) == 5
        if done:
            break
    assert done and not results[0] and results == sorted(results) and results.count(False) >= 9


def test_ctrl_c_right_after_the_switch_keeps_the_new_pictures(tmp_path, monkeypatch):
    store.save(tmp_path, OLD)
    real = store.replace_file

    def late(path, data):
        real(path, data)
        raise KeyboardInterrupt
    monkeypatch.setattr(store, "replace_file", late)
    with pytest.raises(KeyboardInterrupt):
        store.save(tmp_path, NEW)
    assert same(store.load(tmp_path), NEW)


def test_full_disk_leaves_nothing_behind(tmp_path, monkeypatch):
    store.save(tmp_path, OLD)
    before, real, count = files(tmp_path), Path.write_bytes, [0]

    def full(path, data):
        count[0] += 1
        if count[0] == 4:
            real(path, data[:10])
            raise OSError(28, "No space left on device")
        return real(path, data)
    monkeypatch.setattr(Path, "write_bytes", full)
    with pytest.raises(StoreError, match="No space"):
        store.save(tmp_path, NEW)
    assert files(tmp_path) == before and same(store.load(tmp_path), OLD)


# ---------------------------------------------------------------- 함께 쓰기
SAVER = """
import sys, numpy as np
from spotcv.recognize import store
from spotcv.recognize.base import View
seed = int(sys.argv[2])
for i in range(25):
    store.save(sys.argv[1], {f"{seed}": [View(np.full((30, 30, 3), seed, np.uint8), np.ones((30, 30), bool))] * 3})
"""


def test_two_savers_and_a_loader(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    store.save(tmp_path, {"0": [View(np.zeros((30, 30, 3), np.uint8), np.ones((30, 30), bool))] * 3})
    savers = [subprocess.Popen([sys.executable, "-c", SAVER, str(tmp_path), str(k)], env=env, stderr=subprocess.PIPE) for k in (1, 2)]
    while any(p.poll() is None for p in savers):
        (label, views), = store.load(tmp_path).items()
        assert len(views) == 3 and all((v.image == int(label)).all() for v in views)
    for p in savers:
        assert p.communicate()[1] == b"" and p.returncode == 0
    for f in tmp_path.iterdir():
        os.utime(f, (time.time() - 7200,) * 2)
    store.save(tmp_path, OLD)
    assert len(files(tmp_path)) == 5


def test_leftovers_of_a_running_saver_are_not_touched(tmp_path):
    new = tmp_path / "abc123_000_00.png"
    spotcv.write(new, view().image)
    store.save(tmp_path, OLD)
    assert new.exists()


# ---------------------------------------------------------------- 남의 파일과 이상한 목록
def test_only_our_own_pictures_are_deleted(tmp_path):
    """예전에는 목록에 적힌 이름이면 무엇이든(spotcv.json 자신도) 지웠어요."""
    store.save(tmp_path / "s", OLD)
    for name in ("s/mine.png", "outside.png"):
        spotcv.write(tmp_path / name, view().image)
    (tmp_path / "s" / "spotcv.json.tmp").write_text("남의 파일", encoding="utf-8")

    def change(data):
        for name in ("mine.png", store.FILE, "../outside.png", str(tmp_path / "outside.png"), ".."):
            data["things"][0]["views"].append({"image": name, "mask": name})
    edit(tmp_path / "s", change)
    store.save(tmp_path / "s", NEW)
    assert same(store.load(tmp_path / "s"), NEW) and (tmp_path / "outside.png").exists()
    assert len(files(tmp_path / "s")) == 7 and (tmp_path / "s" / "spotcv.json.tmp").read_text(encoding="utf-8") == "남의 파일"


@pytest.mark.parametrize("name", ["../outside.png", "{root}/outside.png", "..", "", ".", "a\0b.png", 3, None])
def test_names_never_lead_out_of_the_folder(tmp_path, name):
    spotcv.write(tmp_path / "outside.png", view().image)
    store.save(tmp_path / "s", OLD)
    name = name.format(root=tmp_path) if isinstance(name, str) else name
    edit(tmp_path / "s", lambda d: d["things"][0]["views"][0].update(image=name))
    with pytest.raises(StoreError, match="깨졌"):
        store.load(tmp_path / "s")


@pytest.mark.parametrize("data", [b"", b"{", b"[]", b"3", b"null", b"\xff\xfe\x00", b"[" * 200000, b'{"format": 1}', b'{"format": 1, "things": [3]}',
                                  b'{"format": 1, "things": [{"label": "a", "views": []}]}', b'{"format": 9, "things": []}'], ids=range(11))
def test_broken_list(tmp_path, data):
    (tmp_path / store.FILE).write_bytes(data)
    with pytest.raises(StoreError):
        store.load(tmp_path)


def test_list_edited_by_hand(tmp_path):
    store.save(tmp_path, {"a": [view(1)], "b": [view(2)]})
    edit(tmp_path, lambda d: d["things"][1].update(label="a"))
    path = tmp_path / store.FILE
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())               # 윈도우 메모장이 붙이는 BOM
    assert same(store.load(tmp_path), {"a": [view(1), view(2)]})        # 같은 이름이 둘이면 합쳐요.


def test_any_label(tmp_path):
    things = {t: [view()] for t in ("a\nb", "😀🏽", "긴" * 5000, "../..", 'CON "x"', "a\udcb0", "\0")}
    store.save(tmp_path, things)
    assert same(store.load(tmp_path), things)
    json.loads((tmp_path / store.FILE).read_bytes().decode("utf-8"))    # UTF-8이 아닌 글자가 있어도 파일은 올바른 UTF-8이에요.


def test_folder_that_cannot_be_used(tmp_path):
    with pytest.raises(StoreError, match="먼저 물건을 등록"):
        store.load(tmp_path / "none")
    (tmp_path / "file").write_text("x")
    for call in (lambda p: store.save(p, OLD), store.load):
        with pytest.raises(StoreError):
            call(tmp_path / "file")
    with pytest.raises(StoreError):
        store.save(tmp_path / "file" / "deeper", OLD)


@pytest.mark.skipif(os.name == "nt" or not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root는 막을 수 없어요")
def test_read_only_folder(tmp_path):
    store.save(tmp_path / "s", OLD)
    (tmp_path / "s").chmod(0o500)
    try:
        with pytest.raises(StoreError, match="저장할 수 없습니다"):
            store.save(tmp_path / "s", NEW)
        assert same(store.load(tmp_path / "s"), OLD)
    finally:
        (tmp_path / "s").chmod(0o700)


def test_old_robotarm_folder_with_a_broken_name(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "name.txt").write_bytes("컵".encode("cp949"))
    with pytest.raises(StoreError, match="name.txt"):
        store.load_robotarm(tmp_path)
