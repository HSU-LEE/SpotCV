# SpotCV

**한국어** | [English](README.en.md)

**사진 한 장으로 물건을 등록하고, 어디서든 찾습니다.** 학습도, GPU도, 모델 파일도 필요 없는 범용 인식 라이브러리예요.

[![test](https://github.com/HSU-LEE/SpotCV/actions/workflows/test.yml/badge.svg)](https://github.com/HSU-LEE/SpotCV/actions/workflows/test.yml)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)
![OpenCV 4.7+ / 5.x](https://img.shields.io/badge/OpenCV-4.7%2B%20%2F%205.x-green)
[![License](https://img.shields.io/badge/license-Apache--2.0-lightgrey)](LICENSE)

![등록한 물건을 다른 배경, 크기, 각도에서 찾은 모습](docs/images/recognize.jpg)

[빠른 시작](docs/quickstart.md) · [기능별 안내](docs/index.md) · [API](docs/api/core.md) · [예제](examples/README.md) · [측정 결과](docs/benchmarks.md) · [자주 묻는 것](docs/faq.md)

## 설치

```bash
pip install git+https://github.com/HSU-LEE/SpotCV
```

Python 3.9 이상, numpy와 OpenCV만 있으면 돼요. 그림 위에 한글 이름을 쓰려면 `pip install pillow`도 해 주세요. 화면이 없는 서버라면 [서버에 설치하기](docs/faq.md#headless)를 봐 주세요.

## 30초 만에 해 보기

파일이 없어도 돼요. 예제 그림이 들어 있어요.

```python
import spotcv
from spotcv import datasets

rec = spotcv.Recognizer()
rec.learn("홍차", datasets.load("product").image)      # 사진 한 장이면 등록 끝

image = datasets.load("shelf").image                   # 다른 배경, 여러 크기와 각도
found = rec.detect(image)
print(found)                                           # Results(홍차 4개)

spotcv.write("found.jpg", found.draw(image))
```

내 사진으로 할 때는 이렇게 해요.

```python skip
rec.learn("컵", "cup.jpg", box=(410, 120, 180, 220))   # 물건을 둘러싼 상자 x, y, w, h
for d in rec.detect("desk.jpg"):
    print(d.label, d.score, d.center, d.angle)
rec.save("my_things")                                  # 다음에는 Recognizer.load("my_things")
```

카메라에서 찾고, 번호를 붙여 따라가요.

```python skip
pipe = spotcv.Pipeline(rec, tracker=spotcv.Tracker())
for frame in pipe.run(0):                              # 0번 카메라. 영상 파일이나 폴더도 돼요
    for t in frame.tracks:
        print(t.id, t.label, t.center, "멈춤" if t.steady else "움직임")
```

## 할 수 있는 것

| | 기능 | 한 줄 |
|---|---|---|
| 🔎 | [등록한 물건 찾기](docs/guide/recognize.md) | `Recognizer().learn("컵", 사진)` → `.detect(사진)` |
| 🎨 | [색·도형·직선](docs/guide/colors-shapes-lines.md) | `detect(사진, "color", "shape", "line")` |
| 🔳 | [QR·바코드·마커](docs/guide/codes-markers.md) | `detect(사진, "code", "marker")`, 마커의 실제 거리와 방향까지 |
| 🏃 | [움직임](docs/guide/motion.md) | `MotionDetector()` |
| 🧩 | [본 그림 찾기](docs/guide/template.md) | `TemplateDetector(아이콘)` |
| 🎯 | [영상에서 따라가기](docs/guide/video-tracking.md) | `Pipeline("color", tracker=Tracker())` |
| 📊 | [세기와 분석](docs/guide/analytics.md) | `LineCounter`, `ZoneCounter`, `Heatmap`, `SpeedMeter` |
| 🖼️ | [두 그림 맞추기](docs/guide/matching.md) | `match`, `align`, `difference`(다른 곳 찾기), `stitch`(파노라마) |
| 📐 | [카메라와 좌표](docs/guide/geometry.md) | `Camera.calibrate`, `PlaneMap`(px → mm), `scan`(문서 펴기) |
| 🗂️ | [그림 검색](docs/guide/search.md) | `ImageIndex().query(사진)`, 중복 찾기 |
| ✨ | [보정과 화질](docs/guide/enhance-quality.md) | `enhance.enhance`, `quality.measure` |
| ✅ | [성적 매기기](docs/guide/evaluate.md) | `evaluate(예측, 정답)` → 정밀도, 재현율, AP |

무엇을 찾든 결과는 모두 같은 [`Detection`과 `Results`](docs/guide/results.md)예요. 그리기, 추적, JSON 저장이 전부 같은 방식으로 돼요. 터미널에서는 [`spotcv` 명령](docs/guide/cli.md)으로 쓸 수 있어요.

## 얼마나 잘 찾나

등록한 적 없는 장면의 **실제 사진**에서, 등록한 면이 보이는 물건을 찾은 비율이에요. 물건마다 상자만 그려 사진 5장까지 등록했어요.

| 실제 사진 | SpotCV | OpenCV만으로 (SIFT + 호모그래피) |
|---|---|---|
| 글자·그림 있는 물건 (YCB-Video, 400장) | **79%** | 53% |
| 무늬 없는 물건 (YCB-Video, 400장) | **39%** | 0% |
| 처음 보는 자료 (HOPE, 28가지) | **65%** | 15% |
| 답한 이름이 맞은 비율 (YCB-Video / HOPE) | **99.9% / 98.9%** | 36% / 49% |

- 무늬 없는 물건은 아직 약해요. 글자만 다른 형제 제품은 헷갈릴 때가 있어요.
- `Recognizer`는 한 장에 0.4~1.3초(CPU 코어 하나)예요. 색, 코드, 마커, 움직임은 영상에 쓸 만큼 빨라요.

재는 방법, 조건별 결과, 틀리는 경우는 [측정 결과](docs/benchmarks.md)에 모두 적었어요.

## 안 되는 것

- **등록하지 않은 것의 이름은 몰라요.** "사람", "고양이" 같은 것을 저절로 알아보려면 신경망 모델이 필요해요. SpotCV는 일부러 넣지 않았어요.
- **등록하지 않은 면은 못 찾아요.** 상자의 앞면만 등록했다면 뒷면은 다른 물건이에요. 여러 면을 찍어 함께 등록하세요.
- 투명하거나 번쩍이는 물건, 모양이 변하는 물건(옷, 봉지)은 어려워요.
- 놓치는 것보다 잘못 알아보는 것을 더 나쁘게 봐요. 그래서 확실하지 않으면 답하지 않아요.

## 함께 만들기

[CONTRIBUTING.md](CONTRIBUTING.md)를 봐 주세요. 내 인식기를 더하는 방법은 [플러그인 안내](docs/plugins.md)에 있어요.

## 라이선스

[Apache-2.0](LICENSE)
