# 예제

모두 저장소 폴더에서 그대로 실행할 수 있어요. 먼저 `pip install -e .`으로 spotcv를 설치하세요.

## 그림으로 보는 예제 (gallery)

카메라도 사진도 필요 없어요. 예제 그림을 그 자리에서 만들어 쓰고, 결과 그림 한 장을 저장해요.

```bash
python examples/gallery/recognize.py            # docs/images/recognize.jpg
python examples/gallery/recognize.py 결과폴더    # 결과폴더/recognize.jpg
```

| 예제 | 하는 일 | 쓰는 것 | 결과 |
|---|---|---|---|
| [recognize.py](gallery/recognize.py) | 사진 한 장씩으로 물건을 등록하고 선반에서 찾기 | `Recognizer` | [<img src="../docs/images/recognize.jpg" width="320" alt="recognize 결과">](../docs/images/recognize.jpg) |
| [shapes_colors.py](gallery/shapes_colors.py) | 인식기 두 개를 합쳐 "빨간 원"처럼 부르기 | `detect`, `Results` | [<img src="../docs/images/shapes_colors.jpg" width="320" alt="shapes_colors 결과">](../docs/images/shapes_colors.jpg) |
| [codes_markers.py](gallery/codes_markers.py) | QR 코드의 글과 ArUco 마커의 번호 읽기 | `CodeDetector`, `MarkerDetector` | [<img src="../docs/images/codes_markers.jpg" width="320" alt="codes_markers 결과">](../docs/images/codes_markers.jpg) |
| [tracking.py](gallery/tracking.py) | 움직이는 것에 번호를 붙이고 지나온 길 그리기 | `MotionDetector`, `Tracker` | [<img src="../docs/images/tracking.jpg" width="320" alt="tracking 결과">](../docs/images/tracking.jpg) |
| [counting.py](gallery/counting.py) | 컨베이어의 상자를 이름별로 세고 구역에 머문 시간 재기 | `LineCounter`, `Zone`, `ZoneCounter` | [<img src="../docs/images/counting.jpg" width="320" alt="counting 결과">](../docs/images/counting.jpg) |
| [document_scan.py](gallery/document_scan.py) | 비스듬히, 그늘지게 찍은 종이를 반듯하고 하얗게 펴기 | `find_document`, `scan` | [<img src="../docs/images/document_scan.jpg" width="320" alt="document_scan 결과">](../docs/images/document_scan.jpg) |
| [difference.py](gallery/difference.py) | 정상 사진과 견주어 없어지거나 새로 생긴 것 찾기 | `difference` | [<img src="../docs/images/difference.jpg" width="320" alt="difference 결과">](../docs/images/difference.jpg) |
| [panorama.py](gallery/panorama.py) | 돌려 가며 찍은 사진을 한 장으로 잇기 | `stitch` | [<img src="../docs/images/panorama.jpg" width="320" alt="panorama 결과">](../docs/images/panorama.jpg) |
| [top_view.py](gallery/top_view.py) | 책상을 위에서 내려다보고 실제 거리(mm) 재기 | `PlaneMap` | [<img src="../docs/images/top_view.jpg" width="320" alt="top_view 결과">](../docs/images/top_view.jpg) |
| [image_search.py](gallery/image_search.py) | 사진첩에서 같은 장면이나 물건이 있는 사진 찾기 | `ImageIndex` | [<img src="../docs/images/image_search.jpg" width="320" alt="image_search 결과">](../docs/images/image_search.jpg) |
| [line_detection.py](gallery/line_detection.py) | 곧은 선을 찾아 가로와 세로로 나누기 | `LineDetector` | [<img src="../docs/images/line_detection.jpg" width="320" alt="line_detection 결과">](../docs/images/line_detection.jpg) |
| [enhance.py](gallery/enhance.py) | 어둡고 누런 사진과 안개 낀 사진 살리기 | `enhance` | [<img src="../docs/images/enhance.jpg" width="320" alt="enhance 결과">](../docs/images/enhance.jpg) |

## 카메라로 해 보기 (live)

카메라 번호 대신 영상 파일, 사진 폴더, rtsp:// 주소도 `--source`에 줄 수 있어요. 창에서 q나 Esc를 누르면 끝나요.
화면이 없는 컴퓨터에서는 `--no-window`를 붙이세요. 모든 옵션은 `--help`에 있어요.

| 예제 | 하는 일 | 해 보기 |
|---|---|---|
| [camera_recognize.py](live/camera_recognize.py) | 카메라 앞의 물건을 상자로 그려 등록하고 바로 찾기 | `python examples/live/camera_recognize.py` 실행하고 l |
| [count_crossing.py](live/count_crossing.py) | 선을 건넌 사람, 차, 상자를 방향별로 세기 | `python examples/live/count_crossing.py --source 문앞.mp4` |
| [scan_codes.py](live/scan_codes.py) | QR 코드와 바코드를 비추면 글 읽기 | `python examples/live/scan_codes.py --once` |
