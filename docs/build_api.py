"""docstring에서 docs/api/*.md를 만들어요.

  python docs/build_api.py            새로 써요 (Python 3.13으로. 버전마다 서명의 모양이 조금 달라요)
  python docs/build_api.py --check    코드와 다르면 실패해요 (시험과 CI에서 써요)
"""
from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "api"

# (문서 이름, 제목, 모듈들). 각 모듈의 __all__에 있는 것만 실어요.
PAGES = [
    ("core", "기본: 결과, 그림, 인식기 묶기", ["spotcv.types", "spotcv.results", "spotcv.image", "spotcv.pipeline", "spotcv.registry", "spotcv.errors"]),
    ("recognize", "물건 등록해서 찾기", ["spotcv.recognize"]),
    ("detectors", "등록 없이 찾기", ["spotcv.detectors"]),
    ("features", "두 그림 맞추기", ["spotcv.features"]),
    ("geometry", "카메라와 좌표", ["spotcv.geometry"]),
    ("track", "추적과 분석", ["spotcv.track", "spotcv.analytics"]),
    ("search", "그림 검색", ["spotcv.search"]),
    ("enhance", "보정과 화질", ["spotcv.enhance", "spotcv.quality"]),
    ("metrics", "평가 지표", ["spotcv.metrics"]),
    ("datasets", "예제 그림", ["spotcv.datasets"]),
    ("io", "입력과 그리기", ["spotcv.sources", "spotcv.drawing"]),
]


def signature(name, thing):
    try:
        text = str(inspect.signature(thing))
    except (TypeError, ValueError):
        return name
    text = text.replace("'", "") if "->" in text or ":" in text else text
    return name + text.replace("(self, ", "(").replace("(self)", "()")


def doc(thing):
    """docstring의 들여쓰기 정리. 첫 줄 뒤가 전부 예제일 때도 예제의 들여쓰기를 남겨요."""
    text = thing.__doc__ or ""
    first, _, rest = text.expandtabs().partition("\n")
    lines = rest.splitlines()
    if not lines:
        return first.strip()
    # 닫는 따옴표가 혼자 있는 줄이 있으면 그 들여쓰기가 기준이에요.
    indent = len(lines[-1]) if not lines[-1].strip() else min((len(l) - len(l.lstrip()) for l in lines if l.strip()), default=0)
    if inspect.ismodule(thing):
        indent = 0
    return "\n".join([first.strip(), *(l[indent:].rstrip() for l in lines)]).strip()


def text_of(md):
    """들여쓴 예제를 코드 칸으로 바꿔요."""
    out, code = [], False
    for line in md.splitlines():
        if line.startswith("    ") and not code and (not out or not out[-1].strip()):
            out.append("```python")
            code = True
        elif code and line.strip() and not line.startswith("    "):
            while not out[-1].strip():
                out.pop()
            out += ["```", ""]
            code = False
        out.append(line[4:] if code else line)
    if code:
        out.append("```")
    return "\n".join(out)


def describe(name, thing):
    out = [f"### `{name}`", ""]
    if inspect.isclass(thing) or inspect.isroutine(thing):
        out += ["```python", signature(name, thing), "```", ""]
    out += [text_of(doc(thing)), ""]
    if inspect.isclass(thing):
        init = thing.__dict__.get("__init__")
        if init is not None and init.__doc__:
            out += [text_of(doc(init)), ""]
        for key, member in thing.__dict__.items():
            if key.startswith("_"):
                continue
            raw = member.__func__ if isinstance(member, (classmethod, staticmethod)) else member
            if isinstance(raw, property):
                out += [f"- **`.{key}`** {' '.join(doc(raw).split())}"]
            elif inspect.isfunction(raw):
                shown = signature(key, raw).replace("(cls, ", "(").replace("(cls)", "()")
                out += [f"- **`.{shown}`**", ""] + ["  " + l if l else "" for l in text_of(doc(raw)).splitlines()] + [""]
    return "\n".join(out).rstrip() + "\n"


def page(title, modules):
    out = [f"# {title}", "", "<!-- docs/build_api.py가 만든 파일이에요. 직접 고치지 말고 docstring을 고치세요. -->", ""]
    for m in modules:
        module = importlib.import_module(m)
        out += [f"## `{m}`", "", text_of(doc(module)), ""]
        out += [describe(n, getattr(module, n)) for n in module.__all__]
    return "\n".join(out).rstrip() + "\n"


def main():
    check, stale = "--check" in sys.argv, []
    OUT.mkdir(parents=True, exist_ok=True)
    for name, title, modules in PAGES:
        path, text = OUT / f"{name}.md", page(title, modules)
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(path.name)
        else:
            path.write_text(text, encoding="utf-8")
    if stale:
        sys.exit(f"API 문서가 코드와 달라요: {', '.join(stale)}. python docs/build_api.py를 실행하세요")


if __name__ == "__main__":
    main()
