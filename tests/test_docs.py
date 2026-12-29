"""문서의 코드와 예제가 정말로 도는지. 한 문서의 코드 칸은 위에서부터 이어서 실행해요."""
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import cv2
import pytest

from spotcv import cli, datasets, write

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", ROOT / "README.en.md", ROOT / "CONTRIBUTING.md", ROOT / "examples" / "README.md", *sorted((ROOT / "docs").glob("*.md")), *sorted((ROOT / "docs" / "guide").glob("*.md"))]
BLOCK = re.compile(r"^```python([^\n]*)\n(.*?)^```", re.S | re.M)


def env():
    return {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}


def code_of(path):
    """```python skip 이라고 적은 칸(카메라가 필요한 것 등)은 문법만 봐요."""
    out = []
    for m in BLOCK.finditer(path.read_text(encoding="utf-8")):
        line = path.read_text(encoding="utf-8")[:m.start()].count("\n") + 2
        compile(m[2], f"{path.name}:{line}", "exec")
        if "skip" not in m[1]:
            out.append(m[2])
    return "\n".join(out)


@pytest.mark.parametrize("path", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_code_in_docs_runs(path, tmp_path):
    code = code_of(path)
    if not code:
        pytest.skip("실행할 코드가 없음")
    (tmp_path / "doc.py").write_text(code, encoding="utf-8")
    r = subprocess.run([sys.executable, "doc.py"], cwd=tmp_path, env=env(), capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]


@pytest.mark.parametrize("path", sorted((ROOT / "examples" / "gallery").glob("*.py")), ids=lambda p: p.name)
def test_gallery_runs(path, tmp_path):
    r = subprocess.run([sys.executable, str(path), str(tmp_path)], cwd=tmp_path, env=env(), capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert list(tmp_path.glob("*.jpg")) or list(tmp_path.glob("*.png")), "결과 그림을 저장해야 해요"


@pytest.mark.parametrize("path", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_links_exist(path):
    for target, place in re.findall(r"\]\(([^)#\s]*)#?([^)\s]*)\)", path.read_text(encoding="utf-8")):
        if not re.match(r"[a-z]+:", target):
            page = path.parent / target if target else path
            assert page.exists(), f"{path.name}: 없는 링크 {target}"
            assert not place or f'<a id="{place}"></a>' in page.read_text(encoding="utf-8"), f"{path.name}: 없는 자리 {target}#{place}"


def test_cli_guide_commands_run(tmp_path, monkeypatch, capsys):
    """cli.md의 명령을 위에서부터 그대로 실행하고, 적어 둔 출력과 견줘요. 카메라와 창이 필요한 것은 빼요."""
    monkeypatch.chdir(tmp_path)
    for name in ("shapes", "desk", "product", "shelf"):
        write(f"{name}.jpg", datasets.load(name).image)
    write("shots/codes.jpg", datasets.load("codes").image)
    write("empty.jpg", datasets.make_scene([]).image)
    desk = datasets.load("desk")
    write("mug.png", next(t for t in desk.truth if t.label == "mug").crop(desk.image))
    video = cv2.VideoWriter("video.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 25, (960, 720))
    for _ in range(3):
        video.write(desk.image)
    video.release()

    ran = 0
    for block in re.findall(r"^```console\n(.*?)^```", (ROOT / "docs" / "guide" / "cli.md").read_text(encoding="utf-8"), re.S | re.M):
        for command in re.split(r"^\$ ", block, flags=re.M)[1:]:
            line, *shown = command.splitlines()
            args = shlex.split(re.split(r" [|>] ", line)[0])
            assert args.pop(0) == "spotcv", line
            if "--show" in args or "0" in args:
                continue
            assert cli.main(args) == 0, f"{line}: {capsys.readouterr().err}"
            out = capsys.readouterr().out
            assert all(s in out for s in shown if s.strip() != "..."), f"{line}\n{out}"
            ran += 1
    assert ran >= 8


@pytest.mark.skipif(sys.version_info[:2] != (3, 13), reason="파이썬 버전마다 docstring과 서명의 모양이 조금 달라요. 3.13으로 만들어요")
def test_api_pages_are_fresh():
    r = subprocess.run([sys.executable, str(ROOT / "docs" / "build_api.py"), "--check"], env=env(), capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-1000:]
