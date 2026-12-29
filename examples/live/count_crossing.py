"""움직이는 것(사람, 차, 상자)이 선을 건너면 방향별로 세요. 무엇인지 등록하지 않아도 돼요.

    python examples/live/count_crossing.py                                      카메라 0번, 화면 가운데 세로선
    python examples/live/count_crossing.py --source 문앞.mp4 --line 0,400,1280,400
    python examples/live/count_crossing.py --source 문앞.mp4 --no-window --csv 기록.csv

카메라를 고정해 두세요. 움직임은 배경과 견주어 찾기 때문에 카메라가 흔들리면 틀려요. q나 Esc로 끝내요.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

import spotcv

WINDOW = "spotcv"


def line(text):
    try:
        x1, y1, x2, y2 = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: x1,y1,x2,y2를 px로 쓰세요. 예: 0,400,1280,400") from None
    return (x1, y1), (x2, y2)


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0", help="카메라 번호, 영상 파일, 이어서 찍은 사진 폴더, rtsp:// 주소 (기본 0)")
    p.add_argument("--line", type=line, metavar="x1,y1,x2,y2", help="세는 선. 화살표 쪽으로 건너면 in이에요 (기본: 가운데 세로선)")
    p.add_argument("--min-area", type=float, default=0.002, help="화면 넓이의 이 비율보다 작은 움직임은 빼요 (기본 0.002)")
    p.add_argument("--csv", type=Path, help="건널 때마다 한 줄씩 적을 파일")
    p.add_argument("--save", type=Path, help="결과 그림을 저장할 폴더")
    p.add_argument("--no-window", action="store_true", help="창 없이 글자로만")
    return p.parse_args()


def main():
    args = options()
    pipe = spotcv.Pipeline(spotcv.MotionDetector(min_area=args.min_area), tracker=spotcv.Tracker())
    counter, rows = None, [("time", "id", "direction")]
    for frame in pipe.run(args.source):
        if counter is None:
            h, w = frame.image.shape[:2]
            counter = spotcv.LineCounter(*(args.line or ((w / 2, h - 1), (w / 2, 0))))
            start = frame.time          # 카메라의 시각은 0부터가 아니에요.
        for event in counter.update(frame.tracks):
            rows.append((f"{frame.time - start:.2f}", event.id, event.kind))
            print(f"{frame.time - start:7.2f}초  #{event.id} {event.kind:3}  지금까지 in {counter.count_in}, out {counter.count_out}")
        picture = counter.draw(frame.draw())
        if args.save:
            spotcv.write(args.save / f"{frame.index:05}.jpg", picture)
        if not args.no_window:
            cv2.imshow(WINDOW, picture)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
    if counter is not None:
        print(f"끝: in {counter.count_in}, out {counter.count_out}")


if __name__ == "__main__":
    try:
        main()
    except spotcv.SpotCVError as e:
        sys.exit(f"오류: {e}")
    except cv2.error as e:
        sys.exit(f"오류: 창을 열 수 없는 컴퓨터면 --no-window를 붙이세요\n{e}")
    except KeyboardInterrupt:
        pass
