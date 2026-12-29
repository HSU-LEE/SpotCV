# SpotCV

사진 한 장으로 물건을 등록하고, 어디서든 찾아요. numpy와 OpenCV만 쓰고, 신경망도 GPU도 학습 시간도 필요 없어요.

![등록한 물건을 찾은 모습](images/recognize.jpg)

```python
import spotcv
from spotcv import datasets

product = datasets.load("product").image        # 흰 배경에 놓인 차 상자
desk = datasets.load("desk").image              # 여러 물건이 놓인 책상

rec = spotcv.Recognizer()
rec.learn("차 상자", product)
for d in rec.detect(desk):
    print(d.label, d.score, d.center)
```

배열 대신 `"cup.jpg"` 같은 파일 경로를 줘도 돼요.

## 설치

Python 3.9 이상이 필요해요.

```bash
pip install git+https://github.com/HSU-LEE/SpotCV
```

결과 그림에 한글 이름을 쓰려면 `pip install pillow`도 해 주세요. 없으면 이름 대신 번호로 그려요. 화면이 없는 서버라면 [서버에 설치하기](faq.md#headless)를 봐 주세요.

## 무엇을 할 수 있나요

| 하고 싶은 일 | 쓰는 것 | 안내 |
|---|---|---|
| 내 물건을 사진으로 등록해서 찾기 | `Recognizer` | [물건 등록해서 찾기](guide/recognize.md) |
| 색, 도형, 곧은 선 찾기 | `ColorDetector`, `ShapeDetector`, `LineDetector` | [색, 도형, 선](guide/colors-shapes-lines.md) |
| QR, 바코드, ArUco 마커 읽기 | `CodeDetector`, `MarkerDetector` | [코드와 마커](guide/codes-markers.md) |
| 움직인 것, 새로 놓인 것 찾기 | `MotionDetector` | [움직임](guide/motion.md) |
| 화면 속 단추나 로고 찾기 | `TemplateDetector` | [본 그림 찾기](guide/template.md) |
| 영상에서 같은 것을 이어 따라가기 | `Pipeline`, `Tracker` | [영상과 추적](guide/video-tracking.md) |
| 지나간 수, 머문 시간, 속도 재기 | `LineCounter`, `ZoneCounter`, `SpeedMeter`, `Heatmap` | [세고 재기](guide/analytics.md) |
| 두 사진 맞추기, 달라진 곳, 파노라마 | `match`, `align`, `difference`, `stitch` | [두 그림 맞추기](guide/matching.md) |
| 문서 펴기, px를 mm로 바꾸기 | `scan`, `PlaneMap`, `Camera` | [카메라와 좌표](guide/geometry.md) |
| 비슷한 그림, 중복 사진 찾기 | `ImageIndex` | [그림 검색](guide/search.md) |
| 어둡거나 흐린 사진 고치고 검사하기 | `enhance`, `quality` | [보정과 화질](guide/enhance-quality.md) |
| 얼마나 잘 찾는지 재기 | `evaluate` | [성적 매기기](guide/evaluate.md) |

모든 인식기는 같은 [결과](guide/results.md)를 돌려줘요. 그리기, 고르기, 저장, 추적을 어느 것에나 똑같이 쓸 수 있어요.

## 안 되는 것

- "컵이면 아무 컵이나"처럼 **종류로 알아보지는 못해요.** 등록한 바로 그 물건, 또는 똑같이 생긴 물건을 찾아요.
- 글자 읽기(OCR), 얼굴 알아보기, 사람 자세는 없어요.
- 사람이나 동물처럼 모양이 계속 바뀌는 것은 등록해서 찾기 어려워요. 움직이는 것 자체는 [움직임](guide/motion.md)으로 찾을 수 있어요.

이런 일에는 신경망 라이브러리가 맞아요. 그 결과를 `Detection`에 담으면 추적, 세기, 그리기는 SpotCV로 이어서 할 수 있어요([직접 만든 인식기 더하기](plugins.md)).

## 다음으로

- [빠른 시작](quickstart.md): 5분 동안 등록, 찾기, 저장, 영상까지
- [자주 묻는 것](faq.md): 못 찾을 때, 느릴 때
- [측정 결과](benchmarks.md): 어떤 조건에서 얼마나 찾는지
- API 문서: [기본](api/core.md) · [등록해서 찾기](api/recognize.md) · [등록 없이 찾기](api/detectors.md) · [추적과 분석](api/track.md) · [예제 그림](api/datasets.md)
