"""카메라 앞의 물건을 그 자리에서 등록하고, 바로 찾고 따라가요.

    python examples/live/camera_recognize.py                                    카메라 0번. l을 누르면 등록
    python examples/live/camera_recognize.py --learn 컵=cup.jpg 책=book.jpg     사진으로 미리 등록
    python examples/live/camera_recognize.py --source 영상.mp4 --learn 컵=cup.jpg --no-window --save 결과

키: l 지금 화면에서 상자를 그려 등록, q나 Esc 끝내기
"""
import argparse
import sys
from pathlib import Path

import cv2

import spotcv

WINDOW = "spotcv"


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0", help="카메라 번호, 영상 파일, 이어서 찍은 사진 폴더, rtsp:// 주소 (기본 0)")
    p.add_argument("--learn", nargs="+", default=[], metavar="이름=사진", help="단순한 배경에 물건 하나만 놓고 찍은 사진")
    p.add_argument("--store", type=Path, help="등록을 저장할 폴더. 있으면 불러와서 이어 써요")
    p.add_argument("--save", type=Path, help="결과 그림을 저장할 폴더")
    p.add_argument("--no-window", action="store_true", help="창 없이 글자로만")
    args = p.parse_args()
    args.learn = [item.partition("=") for item in args.learn]
    if any(not (name and photo) for name, _, photo in args.learn):
        p.error("--learn은 이름=사진으로 쓰세요. 예: --learn 컵=cup.jpg")
    if args.no_window and not args.learn and not args.store:
        p.error("창이 없으면 --learn이나 --store로 찾을 물건을 알려 주세요")
    return args


def learn_from(frame, rec, name):
    """창에서 상자를 그려 등록해요. Enter로 정하고 c로 취소해요."""
    box = cv2.selectROI(WINDOW, frame, showCrosshair=False)
    if min(box[2:]) == 0:
        return
    try:
        rec.learn(name, frame, box=box)
        print(f"등록했어요: {name}")
    except spotcv.LearnError as e:      # 무늬도 윤곽도 없어 알아볼 수 없는 물건
        print(f"등록하지 못했어요: {e}")


def main():
    args = options()
    rec = spotcv.Recognizer(args.store) if args.store and args.store.exists() else spotcv.Recognizer()
    for name, _, photo in args.learn:
        rec.learn(name, photo)

    seen = set()
    for frame in spotcv.Pipeline(rec, tracker=spotcv.Tracker()).run(args.source):
        for t in frame.tracks:
            if t.id not in seen:
                seen.add(t.id)
                print(f"화면 {frame.index}: #{t.id} {t.label} ({t.center[0]:.0f}, {t.center[1]:.0f})")
        picture = frame.draw()
        if args.save:
            spotcv.write(args.save / f"{frame.index:05}.jpg", picture)
        if not args.no_window:
            cv2.imshow(WINDOW, picture)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("l"):
                learn_from(frame.image, rec, f"thing{len(rec) + 1}")
    if args.store:
        rec.save(args.store)
    print(f"모두 {len(seen)}개를 봤어요")


if __name__ == "__main__":
    try:
        main()
    except spotcv.SpotCVError as e:
        sys.exit(f"오류: {e}")
    except cv2.error as e:
        sys.exit(f"오류: 창을 열 수 없는 컴퓨터면 --no-window를 붙이세요\n{e}")
    except KeyboardInterrupt:
        pass
