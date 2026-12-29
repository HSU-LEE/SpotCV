"""터미널에서 쓰는 spotcv.

  spotcv list                                       쓸 수 있는 인식기
  spotcv list color                                 인식기 하나의 설명과 옵션
  spotcv detect 사진.jpg --with color,shape         등록 없이 찾기
  spotcv detect 0 --with marker --show              카메라 0번을 창으로 (q로 끝내기)
  spotcv learn 등록폴더 컵 cup.jpg --box 410,120,180,220
  spotcv find 등록폴더 영상.mp4 --track --json      등록한 물건 찾기
  spotcv forget 등록폴더 컵

SOURCE: 사진, 폴더, "shots/*.jpg", 영상 파일, rtsp:// 주소, 카메라 번호, picamera2
끝낼 때의 값: 0 됨, 1 오류, 2 잘못 쓴 명령, 130 Ctrl-C
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import inspect
import itertools
import json
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

import cv2

from . import __version__
from .drawing import draw
from .errors import LearnError, SpotCVError, StoreError
from .image import read, write
from .pipeline import Pipeline
from .registry import available, create, find_class
from .results import plain
from .sources import PICTURES, Pictures, SourceError, _is_picture, open_source, picture_files
from .types import round_angle

DEFAULT = "color,shape,code,marker"     # 움직임은 화면이 이어져야 해서 뺐어요.
WINDOW = "spotcv"
QUIT = (ord("q"), 27)                   # q, Esc
NO_SCREEN = "창을 열 수 없습니다(화면이 없거나 opencv-python-headless). --show 대신 --save 폴더를 쓰세요"


def main(argv=None) -> int:
    """명령 하나를 실행하고 끝낼 때의 값을 돌려줘요. 오류는 stderr에 한 줄로 써요."""
    parser = _parser()
    _prepare_output(errors="backslashreplace")          # 터미널이 못 쓰는 글자는 오류 대신 \uXXXX로. 도움말도요.
    try:
        args = parser.parse_args(_join_box(sys.argv[1:] if argv is None else argv))
    except SystemExit as e:
        return int(e.code or 0)
    if getattr(args, "json", False):
        _prepare_output(encoding="utf-8", errors="backslashreplace")            # JSON은 터미널의 언어와 상관없이 UTF-8로
    with warnings.catch_warnings():
        warnings.showwarning = lambda message, *_: print(f"주의: {message}", file=sys.stderr, flush=True)
        try:
            args.run(args)
            sys.stdout.flush()
            return 0
        except _Usage as e:
            print(f"잘못 쓴 명령: {e}\n도움말: spotcv {args.command} --help", file=sys.stderr)
            return 2
        except (SpotCVError, OSError) as e:
            if _reader_left(e):         # "| head"처럼 읽는 쪽이 먼저 끝난 것. 오류가 아니에요.
                os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())      # 파이썬이 끝나면서 다시 쓰다 불평하지 않게
                return 0
            print(f"오류: {e}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            return 130


def _reader_left(error):
    """받는 쪽이 닫힌 표준 출력에 쓰다 난 오류인지. 윈도우는 BrokenPipeError 대신 EINVAL을 내요."""
    return isinstance(error, BrokenPipeError) or (os.name == "nt" and isinstance(error, OSError) and error.errno == errno.EINVAL and error.filename is None)


class _Usage(Exception):
    """명령을 잘못 썼음."""


def _parser():
    parser = argparse.ArgumentParser(prog="spotcv", description="사진 한 장으로 등록해서 찾는 범용 인식 도구", epilog=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"spotcv {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="명령")

    add = commands.add_parser("list", help="쓸 수 있는 인식기 이름. 이름을 주면 그 인식기의 설명과 옵션")
    add.add_argument("name", nargs="?", metavar="이름", help="자세히 볼 인식기")
    add.set_defaults(run=_list)

    add = commands.add_parser("detect", help="등록 없이 찾기")
    _add_source(add)
    add.add_argument("--with", dest="names", default=DEFAULT, metavar="이름,...", help=f"쓸 인식기 (기본 {DEFAULT})")
    add.add_argument("--option", action="append", default=[], type=_option, metavar="이름.키=값", help="인식기 옵션. 예: color.min_area=200, 목록은 color.colors=red,blue (여러 번 써도 돼요). 옵션 보기: spotcv list color")
    add.set_defaults(run=_detect)

    add = commands.add_parser("learn", help="물건 등록하기. 이미 있는 이름이면 사진을 더해요")
    add.add_argument("store", metavar="STORE", help="등록 자료 폴더. 없으면 만들어요")
    add.add_argument("label", metavar="LABEL", help="물건 이름")
    add.add_argument("photos", nargs="+", metavar="PHOTO", help="물건 사진이나 폴더")
    add.add_argument("--box", action="append", type=_box, metavar="x,y,w,h", help="사진에서 물건의 자리(px). 사진이 여러 장이면 사진 차례대로 여러 번 써요")
    add.add_argument("--background", metavar="PHOTO", help="물건을 치운 같은 자리의 사진")
    add.set_defaults(run=_learn)

    add = commands.add_parser("find", help="등록한 물건 찾기")
    add.add_argument("store", metavar="STORE", help="등록 자료 폴더")
    _add_source(add)
    add.set_defaults(run=_find)

    add = commands.add_parser("forget", help="등록 지우기")
    add.add_argument("store", metavar="STORE", help="등록 자료 폴더")
    add.add_argument("label", metavar="LABEL", help="물건 이름")
    add.set_defaults(run=_forget)
    return parser


def _add_source(parser):
    parser.add_argument("source", nargs="+", metavar="SOURCE", help="사진, 폴더, 영상, 주소, 카메라 번호. 여러 개도 돼요")
    parser.add_argument("--track", action="store_true", help="화면 사이에서 같은 것을 이어 번호를 붙여요")
    parser.add_argument("--json", action="store_true", help="화면마다 JSON 한 줄로")
    parser.add_argument("--save", metavar="DIR", help="결과를 그린 그림을 저장할 폴더")
    parser.add_argument("--show", action="store_true", help="창으로 보기. q나 Esc로 끝내고, 사진은 아무 키나 누르면 다음으로 가요")


def _option(text):
    """"color.min_area=200" -> ("color", "min_area", 200). 값은 JSON으로 읽고, 쉼표가 있으면 목록, 나머지는 글자예요."""
    key, equals, value = text.partition("=")
    name, _, key = key.strip().rpartition(".")
    if not (equals and name and key.isidentifier()):
        raise argparse.ArgumentTypeError(f"{text!r}: 이름.키=값으로 쓰세요. 예: color.min_area=200")
    return name, key, _value(value.strip())


def _value(text):
    word = {"True": "true", "False": "false", "None": "null", "none": "null"}.get(text, text)
    try:
        return json.loads(word)
    except ValueError:
        return [_value(t.strip()) for t in text.split(",") if t.strip()] if "," in text else text


def _shown(value):
    """_value()로 읽으면 다시 같은 값이 되는 글"""
    if value is None or isinstance(value, str):
        return "none" if value is None else value
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    flat = isinstance(value, (list, tuple)) and len(value) > 1 and not any(isinstance(v, (list, tuple, dict)) for v in value)
    return text[1:-1] if flat else text


def _join_box(argv):
    """--box -5,0,30,30 -> --box=-5,0,30,30. argparse는 빼기 부호로 시작하는 값을 옵션으로 봐요."""
    out = []
    for text in argv:
        if out and out[-1] == "--box" and re.match(r"-[\d.]", text):
            out[-1] = f"--box={text}"
        else:
            out.append(text)
    return out


def _box(text):
    try:
        x, y, w, h = (float(t) for t in text.split(","))
        if not (w > 0 and h > 0 and all(abs(v) < 1e6 for v in (x, y, w, h))):
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: 왼쪽,위,너비,높이를 px로 쓰세요. 예: 410,120,180,220") from None
    return x, y, w, h


def _prepare_output(errors, encoding=None):
    for stream in (sys.stdout, sys.stderr) if encoding is None else (sys.stdout,):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding=encoding, errors=errors)


@contextlib.contextmanager
def _alone(folder):
    """이 등록 폴더를 고치는 다른 spotcv 명령이 끝나기를 기다려요. 함께 읽고 고쳐 쓰면 한쪽의 등록이 사라져요."""
    name = hashlib.sha256(os.fsencode(os.path.realpath(folder))).hexdigest()[:16]
    user = os.getuid() if hasattr(os, "getuid") else 0
    with open(Path(tempfile.gettempdir()) / f"spotcv-{user}-{name}.lock", "ab") as f:       # 파일이 닫히거나 프로그램이 죽으면 풀려요.
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError as e:
                    if e.errno != errno.EDEADLK:        # 10초를 기다려도 안 풀렸다는 뜻. 더 기다려요.
                        raise
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _load_detectors():
    """등록 없이 쓰는 인식기들은 불러와야 이름이 등록돼요."""
    from . import detectors     # noqa: F401


# ---------------------------------------------------------------- 명령
def _list(args):
    _load_detectors()
    if args.name is None:
        print("\n".join(available()))
        return
    cls = _class(args.name)
    print("\n\n".join(inspect.cleandoc(doc) for doc in (cls.__doc__, getattr(vars(cls).get("__init__"), "__doc__", None)) if doc))
    options = [p for p in inspect.signature(cls).parameters.values() if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    print(f"\n옵션과 기본값 (--option {args.name}.키=값)" if options else "\n옵션이 없어요")
    for p in options:
        print(f"  {p.name}  (꼭 필요)" if p.default is p.empty else f"  {p.name}={_shown(p.default)}")


def _class(name):
    try:
        return find_class(name)
    except ValueError as e:
        raise _Usage(str(e)) from e


def _detect(args):
    _load_detectors()
    names = list(dict.fromkeys(n.strip() for n in args.names.split(",") if n.strip()))
    if not names:
        raise _Usage(f"--with에 인식기 이름을 주세요. 쓸 수 있는 것: {', '.join(available())}")
    options = {name: {} for name in names}
    for name, key, value in args.option:
        if name not in options:
            raise _Usage(f"--option {name}.{key}: {name!r}은(는) --with에 없어요")
        options[name][key] = value
    detectors = []
    for name, more in options.items():
        _class(name)
        try:
            detectors.append(create(name, **more))
        except (TypeError, ValueError) as e:        # 없는 옵션, 빠진 옵션, 맞지 않는 값
            raise _Usage(f"{name}: {e}\n옵션 보기: spotcv list {name}") from e
    _run(args, detectors)


def _find(args):
    from .recognize import Recognizer
    _run(args, [Recognizer.load(args.store)])


def _learn(args):
    from .recognize import Recognizer
    from .recognize.store import FILE
    photos = [f for p in args.photos for f in picture_files(p)]
    if args.box and len(args.box) != len(photos):
        raise _Usage(f"사진은 {len(photos)}장인데 --box는 {len(args.box)}개예요. 사진마다 하나씩 주세요")
    images = [read(f) for f in photos]
    background = None if args.background is None else read(args.background)
    with _alone(args.store):
        recognizer = Recognizer.load(args.store) if (Path(args.store) / FILE).exists() else Recognizer()
        try:
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                views = recognizer.learn(args.label, images, box=args.box, background=background)
        except LearnError as e:
            raise LearnError(_for_command(str(e), photos)) from e
        recognizer.save(args.store)
    for w in said:
        warnings.warn_explicit(_for_command(str(w.message), photos), w.category, w.filename, w.lineno)
    print(f"{args.label}: 사진 {views}장으로 등록했어요 ({args.store})")


def _for_command(text, photos):
    """learn()의 말을 명령줄의 말로: 사진의 차례는 파일 이름으로, 파이썬의 인자는 명령의 옵션으로"""
    names = {f"{i}번째 사진": str(f) for i, f in enumerate(photos, 1)}
    text = re.sub(r"\d+번째 사진", lambda m: names.get(m[0], m[0]), text)
    return text.replace("box=(x, y, w, h)", "--box x,y,w,h").replace("(polygon)", "(파이썬의 polygon)")


def _forget(args):
    from .recognize import Recognizer
    label = args.label.strip()          # 등록할 때도 앞뒤의 빈칸을 떼요.
    with _alone(args.store):
        recognizer = Recognizer.load(args.store)
        if label not in recognizer.labels:
            raise StoreError(f"{label!r}은(는) 등록되어 있지 않습니다. 등록된 것: {', '.join(recognizer.labels) or '없음'}")
        recognizer.forget(label)
        recognizer.save(args.store)
    print(f"{label}: 지웠어요 ({args.store})")


# ---------------------------------------------------------------- 화면마다 찾고, 쓰고, 보여 주기
def _run(args, detectors):
    if args.show and sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise SourceError(NO_SCREEN)            # 이때 cv2.imshow를 부르면 프로세스가 통째로 죽기도 해요.
    if args.save:
        _check_save(args.source, Path(args.save))
    from .recognize import Recognizer
    if any(isinstance(d, Recognizer) and not d.labels for d in detectors):
        warnings.warn("등록된 물건이 없어서 찾을 수 없어요. 'spotcv learn'으로 등록하고 'spotcv find'로 찾으세요", RuntimeWarning, stacklevel=2)
    pictures = len(args.source) > 1 and all(Path(s).suffix.lower() in PICTURES for s in args.source)
    names = _Names()
    try:
        for what in [args.source] if pictures else args.source:     # 셸이 풀어 놓은 *.jpg는 한 묶음
            with open_source(what) as source:
                if not _watch(source, detectors, args, names):
                    break
    finally:
        if args.show:
            _close_window()


def _watch(source, detectors, args, names) -> bool:
    """source 하나를 끝까지. 사용자가 창에서 그만두면 False"""
    tracker = None
    if args.track:
        if isinstance(source, Pictures) and len(source.files) == 1:
            warnings.warn("사진 한 장은 이어서 볼 것이 없어 --track 없이 찾아요", RuntimeWarning, stacklevel=2)
        else:
            from .track import Tracker
            tracker = Tracker()
    pipe = Pipeline(*detectors, tracker=tracker)
    pipe.reset()
    for frame in pipe.run(source):
        found = frame.found if tracker is None else [t for t in frame.tracks if t.visible]
        rows = [_row(x) for x in found]
        if args.json:
            when = {} if tracker is None else {"time": round(frame.time, 6)}
            print(json.dumps({"source": frame.name, **when, "detections": rows}, ensure_ascii=False, default=plain), flush=True)
        else:
            _print_rows(frame.name, rows)
        if args.save or args.show:
            picture = draw(frame.image, found)
            if args.save:
                write(Path(args.save) / names.new(source), picture)
            if args.show and not _show(picture, wait=isinstance(source, Pictures)):
                return False
    return True


def _row(x):
    """Detection은 그대로, Track은 추적 번호, 속도(1초에 px), 멈춰 있는지(steady)를 더해서"""
    if not hasattr(x, "detection"):
        return x.to_dict()
    return {**x.detection.to_dict(), "label": x.label, "id": x.id, "velocity": [round(float(v), 2) for v in x.velocity], "steady": bool(x.steady)}


def _print_rows(name, rows):
    print(f"{_one_line(name)}: " + (f"{len(rows)}개" if rows else "없음"), flush=not rows)
    for r in rows:
        x, y, w, h = r["box"]
        parts = ["" if r["id"] is None else f"#{r['id']}", _one_line(r["label"]), f"{r['score']:.2f}", f"중심 ({r['center'][0]:.0f}, {r['center'][1]:.0f})",
                 f"크기 {w:.0f}x{h:.0f}", "" if r["angle"] is None else f"각도 {round_angle(r['angle']):.0f}", _one_line(str(r["data"].get("text") or "")),
                 "멈춤" if r.get("steady") else ""]
        print("  " + "  ".join(p for p in parts if p), flush=True)


def _one_line(text):
    """줄바꿈과 제어 문자를 \\n처럼 풀어 써요. QR에 든 글이 터미널을 조종하거나 줄을 속이지 못하게요."""
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode() for c in text)


def _check_save(where, folder):
    """원래 사진을 덮어쓰지 않게, 하나라도 쓰기 전에 살펴요."""
    for what in where:
        try:
            files = picture_files(what)
        except SourceError:         # 카메라, 주소, 없는 파일. 없는 파일은 열 때 알려요.
            continue
        if any(f.resolve().parent == folder.resolve() and _is_picture(f) for f in files):
            raise SourceError(f"원래 사진이 있는 폴더에는 저장하지 않습니다: {folder}. --save에 다른 폴더를 주세요")


class _Names:
    """--save로 저장할 이름. 사진은 원래 이름으로(겹치면 _2), 영상과 카메라는 번호로"""

    def __init__(self):
        self._used, self._numbers = set(), itertools.count(1)

    def new(self, source) -> str:
        if isinstance(source, Pictures):
            stem = Path(source.name).stem
            names = itertools.chain([stem], (f"{stem}_{n}" for n in itertools.count(2)))
        else:
            names = (f"{n:06d}" for n in self._numbers)
        name = next(n for n in names if n.casefold() not in self._used)     # 윈도우와 맥에서는 A.jpg와 a.jpg가 같은 파일이에요.
        self._used.add(name.casefold())
        return name + ".jpg"


def _show(picture, wait) -> bool:
    """창에 보여 줘요. 그만 보겠다고 하면 False. wait: 키를 누를 때까지 기다릴지"""
    try:
        cv2.imshow(WINDOW, picture)
        while True:
            key = cv2.waitKey(50 if wait else 1)
            if key & 0xFF in QUIT or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:       # 창의 X를 눌러도 끝나요.
                return False
            if key != -1 or not wait:
                return True
    except cv2.error as e:
        raise SourceError(NO_SCREEN) from e


def _close_window():
    try:
        cv2.destroyAllWindows()
    except cv2.error:           # 창 기능이 없는 opencv-python-headless
        pass
