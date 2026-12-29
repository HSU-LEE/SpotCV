"""QR 코드와 바코드를 비추면 담긴 글을 읽어요. 같은 코드는 치웠다가 다시 비출 때만 또 알려 줘요.

    python examples/live/scan_codes.py                              카메라 0번
    python examples/live/scan_codes.py --once                       코드가 읽히면 끝내기
    python examples/live/scan_codes.py --source 사진폴더 --no-window

담긴 글이 주소여도 저절로 열지 않아요. q나 Esc로 끝내요.
"""
import argparse
import sys

import cv2

import spotcv

WINDOW = "spotcv"


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0", help="카메라 번호, 영상 파일, 사진 폴더, rtsp:// 주소 (기본 0)")
    p.add_argument("--again", type=float, default=2.0, metavar="초", help="이만큼 안 보이다 다시 보이면 또 알려 줘요 (기본 2)")
    p.add_argument("--once", action="store_true", help="코드가 읽힌 화면에서 끝내요")
    p.add_argument("--no-window", action="store_true", help="창 없이 글자로만")
    return p.parse_args()


def main():
    args = options()
    last = {}                           # 담긴 글 -> 마지막으로 본 시각
    count = 0
    for frame in spotcv.Pipeline(spotcv.CodeDetector()).run(args.source):
        for d in frame.found:
            text = d.data.get("text")
            if not text:                # 자리는 찾았지만 읽지는 못한 코드
                continue
            if frame.time - last.get(text, float("-inf")) > args.again:
                count += 1
                print(f"{d.label}: {text}", flush=True)
            last[text] = frame.time
            d.label = text              # 그림에는 종류 대신 담긴 글을 써요.
        if args.once and count:
            break
        if not args.no_window:
            cv2.imshow(WINDOW, frame.draw())
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    print(f"모두 {count}번 읽었어요")


if __name__ == "__main__":
    try:
        main()
    except spotcv.SpotCVError as e:
        sys.exit(f"오류: {e}")
    except cv2.error as e:
        sys.exit(f"오류: 창을 열 수 없는 컴퓨터면 --no-window를 붙이세요\n{e}")
    except KeyboardInterrupt:
        pass
